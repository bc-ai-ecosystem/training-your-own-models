"""Train the same small network at many learning rates and look at what each one does.

    python examples/foundations/learning_rate_sweep.py --out runs/lr-sweep
    python examples/foundations/learning_rate_sweep.py --out runs/lr-sweep-sgd --optimizer sgd

Everything except the rate and the random start is held fixed. Rates are compared on
validation data. There is no test set here because nothing is being shipped. CPU only.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402
from spirals import fit, make_spirals, network, score  # noqa: E402

RATES = [1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/lr-sweep"))
    p.add_argument("--rates", type=float, nargs="+", default=RATES)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--optimizer", choices=["adamw", "sgd"], default="adamw")
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    torch.set_num_threads(1)
    run = Run(seeds=range(args.seeds))
    x, y = make_spirals(600, seed=1)
    vx, vy = make_spirals(600, seed=2)
    args.out.mkdir(parents=True)

    metrics, table, curves = [], [], []
    print(f"{'rate':>8}  {'schedule':<9} {'val loss':>9} {'val acc':>8} {'worst':>7}")
    for schedule in ("constant", "cosine"):
        for lr in args.rates:
            results = []
            for seed in range(args.seeds):
                model = network(seed)
                curve = fit(model, x, y, lr, args.steps, args.batch, schedule, args.optimizer, seed=seed)
                results.append(score(model, vx, vy))
                if seed == 0:
                    curves.append({"name": f"{lr:g} {schedule}", "points": [q for q in curve if math.isfinite(q[1])]})
            losses, accuracies = [r["loss"] for r in results], [r["accuracy"] for r in results]
            row = {"rate": lr, "schedule": schedule, "loss": mean(losses), "accuracy": mean(accuracies),
                   "worst_accuracy": min(accuracies), "each_accuracy": accuracies}
            table.append(row)
            print(f"{lr:>8g}  {schedule:<9} {row['loss']:>9.3f} {row['accuracy']:>8.3f} {row['worst_accuracy']:>7.3f}", flush=True)
            metrics.append(metric(f"{schedule}_{lr:g}", f"Rate {lr:g}, {schedule}: mean accuracy", row["accuracy"], "validation"))
    (args.out / "results.json").write_text(json.dumps(table, indent=1) + "\n")
    (args.out / "curve.json").write_text(json.dumps({"title": f"Batch loss at each learning rate ({args.optimizer})", "x_label": "update",
                                                     "y_label": "training loss", "y_log": True, "series": curves}) + "\n")
    run.save(args.out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
