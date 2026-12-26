"""One dataset, two models, two ways to split it. Only one split tells the truth.

    python examples/evidence/leaky_split.py --out runs/leaky-split

Eighty machines, eight readings each. A machine's readings look alike, because they come from the
same machine. The task is to flag machines that will fail, including machines we have never seen.
Both splits are then checked against a thousand new machines. CPU, a few seconds.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

READINGS, SENSORS = 8, 5


def make_machines(count, rng):
    """Each machine has its own typical readings. Only the first sensor says anything about failure."""
    typical = rng.normal(size=(count, SENSORS))
    fails = rng.random(count) < 1 / (1 + np.exp(-1.2 * typical[:, 0]))
    group = np.repeat(np.arange(count), READINGS)
    x = typical[group] + 0.3 * rng.normal(size=(len(group), SENSORS))
    return x, fails[group].astype(int), group


def nearest(train_x, train_y, x):
    """Copy the answer of the most similar training reading."""
    distance = (x**2).sum(1)[:, None] - 2 * x @ train_x.T + (train_x**2).sum(1)
    return train_y[distance.argmin(1)]


def line(train_x, train_y, x):
    """A weighted sum of the sensors, fitted by least squares, cut at one half."""
    add_one = lambda a: np.column_stack([np.ones(len(a)), a])
    weights, *_ = np.linalg.lstsq(add_one(train_x), train_y, rcond=None)
    return (add_one(x) @ weights > 0.5).astype(int)


MODELS = {"nearest": nearest, "line": line}


def random_row_split(group, rng, share=0.2):
    test = np.zeros(len(group), bool)
    test[rng.permutation(len(group))[: int(share * len(group))]] = True
    return test


def group_split(group, rng, share=0.2):
    """Choose whole machines, then take all their rows."""
    names = rng.permutation(np.unique(group))
    return np.isin(group, names[: int(share * len(names))])


SPLITS = {"random rows": random_row_split, "whole machines": group_split}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/leaky-split"))
    p.add_argument("--machines", type=int, default=80)
    p.add_argument("--seeds", type=int, default=50, help="how many times to redraw the data and the split")
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    run = Run(seeds=range(args.seeds))

    scores = {(s, m, where): [] for s in SPLITS for m in MODELS for where in ("held out", "new machines")}
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        x, y, group = make_machines(args.machines, rng)
        new_x, new_y, _ = make_machines(1000, rng)
        for split, choose in SPLITS.items():
            test = choose(group, rng)
            for name, model in MODELS.items():
                scores[split, name, "held out"].append((model(x[~test], y[~test], x[test]) == y[test]).mean())
                scores[split, name, "new machines"].append((model(x[~test], y[~test], new_x) == new_y).mean())
            if seed == 0 and split == "whole machines":
                first = {"case": np.flatnonzero(test), "machine": group[test], "truth": y[test],
                         **{m: f(x[~test], y[~test], x[test]) for m, f in MODELS.items()}}

    mean = {k: float(np.mean(v)) for k, v in scores.items()}
    print(f"mean accuracy over {args.seeds} datasets")
    print(f"{'split':<15} {'model':<8} {'held-out score':>14} {'new machines':>13}")
    for split in SPLITS:
        for name in MODELS:
            print(f"{split:<15} {name:<8} {mean[split, name, 'held out']:>14.3f} {mean[split, name, 'new machines']:>13.3f}")
    mistakes = {}
    wins = {}
    for split in SPLITS:
        def margin(sample):
            return np.subtract(scores[split, "nearest", sample], scores[split, "line", sample])

        held, fresh = margin("held out"), margin("new machines")
        # Break held-out ties in favor of the line. Neither choice loses a fresh tie.
        mistakes[split] = int(np.sum(((held > 0) != (fresh > 0)) & (fresh != 0)))
        wins[split] = int(np.sum(fresh > 0))
        print(f"{split}: {mistakes[split]} choices lost on fresh machines out of {args.seeds}")

    # Everything a later check needs: one row per case, and a summary that can be recomputed from them.
    args.out.mkdir(parents=True)
    with (args.out / "predictions.csv").open("w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(first)
        table.writerows(zip(*(v.tolist() for v in first.values())))
    ids = "\n".join(sorted(map(str, first["case"].tolist())))
    summary = {"metric": "accuracy", "split": "whole machines, seed 0", "cases": len(first["case"]),
               "case_ids_sha256": hashlib.sha256(ids.encode()).hexdigest(),
               "models": {m: float((first[m] == first["truth"]).mean()) for m in MODELS}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    label = {"nearest": "Nearest neighbour", "line": "Straight line"}
    rows = [metric(f"{s.split()[0]}_{m}", f"{label[m]}, split by {s}", mean[s, m, "held out"], "held out") for s in SPLITS for m in MODELS]
    for split, prefix in zip(("random rows", "whole machines"), ("random_", "")):
        rows += [metric(f"{prefix}new_{m}", f"{label[m]} trained by {split}, on fresh machines",
                        mean[split, m, "new machines"], "1,000 new machines") for m in MODELS]
        rows.append(metric(prefix + "nearest_better", f"Fresh wins for nearest neighbor trained by {split}",
                           wins[split], "1,000 new machines"))
    rows += [metric("fooled", "Random-row choices that lost on fresh machines", mistakes["random rows"], "paired"),
             metric("fooled_group", "Whole-machine choices that lost on fresh machines", mistakes["whole machines"], "paired"),
             metric("datasets", "Datasets drawn", args.seeds, detail=True),
             metric("saved_gain", "Gain of the line over nearest neighbour for the saved pair of models",
                    float(scores["whole machines", "line", "new machines"][0] - scores["whole machines", "nearest", "new machines"][0]),
                    "1,000 new machines", detail=True)]
    run.save(args.out / "receipt.json", rows)


if __name__ == "__main__":
    main()
