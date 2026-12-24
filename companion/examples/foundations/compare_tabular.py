"""Is boosting really better than logistic regression on the sensor project? Ask three ways.

    python examples/foundations/compare_tabular.py --out runs/compare

1. Resample the 40 validation machines of the first run and watch the gap move.
2. Repeat the whole project with 20 different seeds.
3. Train on more and more machines and score on 2,000 machines nobody trained on.
CPU only, about a minute.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXAMPLES / "shared"), str(EXAMPLES / "tiny-ml")]
from receipt import Run, metric  # noqa: E402
from train_tabular import candidates, load_data, make_machines, predict  # noqa: E402

PAIR = ("logistic", "boosting")


def fit_pair(X, y, seed):
    models = candidates("classification", seed)
    return {k: models[k].fit(X, y) for k in PAIR}


def grouped_bootstrap(y, scores, machine, draws, rng):
    """Draw whole machines with replacement. Drawing rows would pretend there is more evidence than there is."""
    ids = np.unique(machine)
    rows = {i: np.flatnonzero(machine == i) for i in ids}
    gaps = []
    for _ in range(draws):
        pick = np.concatenate([rows[i] for i in rng.choice(ids, len(ids))])
        if 0 < y[pick].sum() < len(pick):
            gaps.append(ap(y[pick], scores["boosting"][pick]) - ap(y[pick], scores["logistic"][pick]))
    return np.array(gaps)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/compare"))
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("--machines", type=int, nargs="+", default=[60, 120, 240, 480, 960, 1920, 3840])
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    run = Run(seeds=range(args.seeds))
    args.out.mkdir(parents=True)
    fresh_X, fresh_y, _, _, fresh_chance = make_machines(np.random.default_rng(999_999), 2000)

    config = {"task": "classification", "seed": 42, "machines": 400}
    X, y, machine, split = load_data(config)
    models, v = fit_pair(X[split["train"]], y[split["train"]], 42), split["validation"]
    gaps = grouped_bootstrap(y[v], {k: predict(m, X[v], "classification") for k, m in models.items()}, machine[v],
                             args.draws, np.random.default_rng(0))
    low, high = np.quantile(gaps, [.025, .975])
    truth = {k: ap(fresh_y, predict(m, fresh_X, "classification")) for k, m in models.items()}
    first = ap(y[v], predict(models["boosting"], X[v], "classification")) - ap(y[v], predict(models["logistic"], X[v], "classification"))
    print(f"first run: boosting minus logistic {first:+.3f} on 40 machines, 95% interval {low:+.3f} to {high:+.3f}")
    print(f"           the same two models on 2,000 fresh machines: {truth['boosting'] - truth['logistic']:+.3f}")

    repeats = []
    for seed in range(args.seeds):
        X, y, machine, split = load_data({**config, "seed": seed})
        models, v = fit_pair(X[split["train"]], y[split["train"]], seed), split["validation"]
        repeats.append({"seed": seed, "validation_gap": float(np.subtract(*[ap(y[v], predict(models[k], X[v], "classification")) for k in reversed(PAIR)])),
                        "fresh_gap": float(np.subtract(*[ap(fresh_y, predict(models[k], fresh_X, "classification")) for k in reversed(PAIR)]))})
    small, large = (np.array([r[k] for r in repeats]) for k in ("validation_gap", "fresh_gap"))
    print(f"{args.seeds} repeats: on 40 validation machines boosting won {int((small > 0).sum())}, gap {small.min():+.3f} to {small.max():+.3f}")
    print(f"            on 2,000 fresh machines boosting won {int((large > 0).sum())}, mean gap {large.mean():+.3f}")

    ceiling = ap(fresh_y, fresh_chance)
    curve = {k: [] for k in PAIR}
    for machines in args.machines:
        results = {k: [] for k in PAIR}
        for seed in range(min(10, args.seeds)):
            X, y, *_ = make_machines(np.random.default_rng([seed, machines]), machines)
            for k, m in fit_pair(X, y, seed).items():
                results[k].append(ap(fresh_y, predict(m, fresh_X, "classification")))
        for k in PAIR:
            curve[k].append([machines, float(np.mean(results[k]))])
        print(f"{machines:>5} training machines   logistic {curve['logistic'][-1][1]:.3f}   boosting {curve['boosting'][-1][1]:.3f}", flush=True)
    print(f"scoring with the true fault probability itself: {ceiling:.3f}")

    (args.out / "results.json").write_text(json.dumps({"repeats": repeats, "learning_curve": curve, "ceiling": float(ceiling)}, indent=1) + "\n")
    (args.out / "curve.json").write_text(json.dumps({
        "title": "Average precision on 2,000 fresh machines", "x_label": "training machines", "y_label": "average precision", "x_log": True,
        "series": [{"name": k.capitalize(), "points": v} for k, v in curve.items()]
        + [{"name": "True probabilities (ceiling)", "points": [[args.machines[0], float(ceiling)], [args.machines[-1], float(ceiling)]]}]}) + "\n")
    metrics = [metric("first_gap", "First run: boosting minus logistic, 40 machines", float(first), "validation"),
               metric("first_low", "First run: 95% interval, low end", float(low), "validation"),
               metric("first_high", "First run: 95% interval, high end", float(high), "validation"),
               metric("first_fresh_gap", "First run: the same gap on 2,000 fresh machines", float(truth["boosting"] - truth["logistic"]), "fresh"),
               metric("val_wins", "Repeats boosting won on 40 machines", int((small > 0).sum()), "validation", unit=f"of {args.seeds}"),
               metric("val_min", "Smallest gap across repeats", float(small.min()), "validation"),
               metric("val_max", "Largest gap across repeats", float(small.max()), "validation"),
               metric("fresh_wins", "Repeats boosting won on 2,000 machines", int((large > 0).sum()), "fresh", unit=f"of {args.seeds}"),
               metric("fresh_mean", "Mean gap on 2,000 machines", float(large.mean()), "fresh"),
               metric("fresh_min", "Smallest gap on 2,000 machines", float(large.min()), "fresh", detail=True),
               metric("fresh_max", "Largest gap on 2,000 machines", float(large.max()), "fresh", detail=True),
               metric("ceiling", "Scoring with the true probabilities", float(ceiling), "fresh")]
    metrics += [metric(f"{k}_{m}", f"{k.capitalize()} trained on {m} machines", v, "fresh", detail=True) for k in PAIR for m, v in curve[k]]
    run.save(args.out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
