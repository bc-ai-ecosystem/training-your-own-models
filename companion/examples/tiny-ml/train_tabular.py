"""Four sensor readings in, a fault probability or a number of hours out. Fictional machines, CPU only.

    python examples/tiny-ml/train_tabular.py --out runs/classification
    python examples/tiny-ml/train_tabular.py --task regression --out runs/regression

Training compares three candidates on validation machines and saves the winner. It never scores
the test machines. When you have finished choosing, do that once, as a separate command:

    python examples/tiny-ml/train_tabular.py --final-test runs/classification
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

FEATURES = ["temperature_c", "vibration_mm_s", "load_fraction", "age_months"]


def make_machines(rng, machines, readings=5):
    """Fictional readings. Rows from one machine share its wear, so they are not independent."""
    group = np.repeat(np.arange(machines), readings)
    wear = rng.normal(size=machines)[group]
    temperature = 50 + 9 * rng.normal(size=len(group)) + 2 * wear
    vibration = np.exp(.6 + .45 * rng.normal(size=len(group)) + .25 * wear)
    load = rng.uniform(.1, 1., len(group))
    age = np.clip(24 + 14 * wear + rng.normal(0, 4, len(group)), 0, 80)
    X = np.column_stack([temperature, vibration, load, age])
    risk = -2.3 + .055 * (temperature - 50) + .85 * (vibration - 2) + 1.6 * (load > .8) + .025 * age
    chance = 1 / (1 + np.exp(-risk))  # the true probability; no real dataset comes with this column
    fault = rng.binomial(1, chance)
    hours = np.maximum(0, 300 - 2.5 * age - 20 * vibration - 30 * load + rng.normal(0, 20, len(group)))
    X[rng.random(X.shape) < .03] = np.nan  # 3% of readings went missing
    return X, fault, hours, group, chance


def split_machines(rng, group, machines):
    """Whole machines go to one set each: 60% train, 15% calibration, 10% validation, 15% test."""
    order = rng.permutation(machines)
    cuts = [int(.60 * machines), int(.75 * machines), int(.85 * machines)]
    sets = dict(zip(["train", "calibration", "validation", "test"], np.split(order, cuts)))
    return {name: np.flatnonzero(np.isin(group, ids)) for name, ids in sets.items()}


def candidates(task, seed):
    # Imputation and scaling sit inside the pipeline, so they are fitted on training rows only.
    prepared = lambda estimator: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), estimator)
    # Early stopping is off: it would split rows at random inside the estimator and mix machines.
    trees = dict(learning_rate=.06, max_iter=120, max_leaf_nodes=7, min_samples_leaf=25, l2_regularization=1.,
                 early_stopping=False, random_state=seed)
    if task == "classification":
        return {"constant": DummyClassifier(strategy="prior"), "logistic": prepared(LogisticRegression(max_iter=1000)),
                "boosting": HistGradientBoostingClassifier(**trees)}
    return {"constant": DummyRegressor(strategy="mean"), "ridge": prepared(Ridge(alpha=1.)),
            "boosting": HistGradientBoostingRegressor(**trees)}


def predict(model, X, task):
    return model.predict_proba(X)[:, 1] if task == "classification" else model.predict(X)


def load_data(config):
    rng = np.random.default_rng(config["seed"])
    X, fault, hours, group, _ = make_machines(rng, config["machines"])
    return X, fault if config["task"] == "classification" else hours, group, split_machines(rng, group, config["machines"])


def train(args):
    if args.machines < 100:
        sys.exit("use at least 100 machines, or the held-out sets are too small to say anything")
    if args.out.exists():
        sys.exit(f"{args.out} exists; choose a new output directory")
    config = {"task": args.task, "seed": args.seed, "machines": args.machines, "features": FEATURES}
    run = Run(seeds=[args.seed])
    X, y, group, split = load_data(config)
    fit, validation, calibration = split["train"], split["validation"], split["calibration"]
    classify = args.task == "classification"
    judge = average_precision_score if classify else mean_absolute_error
    name = "average precision" if classify else "mean absolute error, hours"

    models, scores = candidates(args.task, args.seed), {}
    print(f"{len(fit)} training rows from {len(set(group[fit]))} machines; "
          f"{len(validation)} validation rows from {len(set(group[validation]))} machines")
    for key, model in models.items():
        model.fit(X[fit], y[fit])
        scores[key] = float(judge(y[validation], predict(model, X[validation], args.task)))
        print(f"  {key:<10} validation {name} {scores[key]:.3f}")
    winner = (max if classify else min)(scores, key=scores.get)
    model, threshold = models[winner], None
    if classify:
        model = CalibratedClassifierCV(FrozenEstimator(model), method="sigmoid").fit(X[calibration], y[calibration])
        p = predict(model, X[validation], args.task)
        threshold = float(max(np.linspace(.05, .95, 91), key=lambda t: f1_score(y[validation], p >= t, zero_division=0)))
    print(f"chosen on validation: {winner}" + (f", alert when the calibrated probability is at least {threshold:.2f}" if classify else ""))

    args.out.mkdir(parents=True)
    joblib.dump({"model": model, "threshold": threshold, "winner": winner, **config}, args.out / "model.joblib")
    reloaded = joblib.load(args.out / "model.joblib")["model"]  # our own file, written one line ago
    np.testing.assert_allclose(predict(reloaded, X[validation], args.task), predict(model, X[validation], args.task))
    (args.out / "config.json").write_text(json.dumps({**config, "winner": winner, "threshold": threshold, "validation": scores}, indent=1) + "\n")
    (args.out / "split_machine_ids.json").write_text(json.dumps({k: sorted(set(group[v].tolist())) for k, v in split.items()}) + "\n")
    run.save(args.out / "receipt.json", [metric(f"val_{k}", f"{k.capitalize()}: {name}", v, "validation") for k, v in scores.items()]
             + ([metric("threshold", "Alert threshold", threshold, "validation", digits=2)] if classify else []))


def final_test(folder):
    if (folder / "final_test.json").exists():
        sys.exit(f"already tested; the answer is in {folder / 'final_test.json'}")
    bundle = joblib.load(folder / "model.joblib")
    task, threshold = bundle["task"], bundle["threshold"]
    X, y, group, split = load_data(bundle)
    rows = split["test"]
    p, truth = predict(bundle["model"], X[rows], task), y[rows]
    if task == "classification":
        alert = p >= threshold
        observed, predicted = calibration_curve(truth, p, n_bins=5, strategy="quantile")
        result = {"average_precision": average_precision_score(truth, p), "roc_auc": roc_auc_score(truth, p),
                  "precision": precision_score(truth, alert), "recall": recall_score(truth, alert),
                  "brier": brier_score_loss(truth, p), "log_loss": log_loss(truth, p), "fault_rate": truth.mean(),
                  "confusion_rows_true_columns_alert": confusion_matrix(truth, alert).tolist(),
                  "calibration": [{"predicted": float(a), "observed": float(b)} for a, b in zip(predicted, observed)]}
    else:
        result = {"mae_hours": mean_absolute_error(truth, p), "rmse_hours": mean_squared_error(truth, p) ** .5, "r2": r2_score(truth, p)}
    result = {k: v if isinstance(v, list) else float(v) for k, v in result.items()}
    (folder / "final_test.json").write_text(json.dumps(result, indent=1) + "\n")
    with (folder / "test_predictions.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["machine_id", *FEATURES, "target", "prediction"])
        out.writerows([int(group[i]), *X[i].tolist(), float(y[i]), float(q)] for i, q in zip(rows, p))
    print(json.dumps(result, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["classification", "regression"], default="classification")
    p.add_argument("--out", type=Path, default=Path("runs/tabular"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--machines", type=int, default=400)
    p.add_argument("--final-test", type=Path, metavar="RUN", help="score a finished run on its test machines, once")
    args = p.parse_args()
    final_test(args.final_test) if args.final_test else train(args)


if __name__ == "__main__":
    main()
