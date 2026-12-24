"""Did the candidate beat the baseline, or did these test cases happen to suit it?

    python examples/evidence/bootstrap_compare.py compare runs/leaky-split/predictions.csv \
        --baseline nearest --candidate line --group machine --margin 0.05 --out runs/bootstrap
    python examples/evidence/bootstrap_compare.py coverage --out runs/bootstrap-coverage

compare   reads one row per test case (columns: truth, a group, and one prediction per model),
          pairs the two models case by case and gives a 95% interval for the difference.
coverage  checks the method itself: draws many test sets where the true difference is known
          and counts how often the interval contains it. CPU, seconds.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402


def interval(difference, group, draws=10_000, seed=0):
    """Resample whole groups with replacement; return the middle 95% of the resampled means.

    difference: one number per case, candidate score minus baseline score.
    To see what goes wrong when related rows are treated as independent, pass a different group for every row.
    """
    difference, group = np.asarray(difference, float), np.asarray(group)
    names, index = np.unique(group, return_inverse=True)
    total, count = np.bincount(index, difference), np.bincount(index)
    pick = np.random.default_rng(seed).integers(len(names), size=(draws, len(names)))
    means = total[pick].sum(1) / count[pick].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(difference.mean()), float(low), float(high)


def decide(mean, low, high, margin):
    """Three outcomes, fixed before anyone looks. margin is the smallest gain worth having."""
    if low > 0 and mean >= margin:
        return "adopt the candidate"
    if high < margin:
        return "keep the baseline"
    return "inconclusive"


def compare(args):
    rows = list(csv.DictReader(args.predictions.open()))
    right = lambda model: np.array([r[model] == r["truth"] for r in rows], float)
    baseline, candidate = right(args.baseline), right(args.candidate)
    group = np.array([r[args.group] for r in rows])
    difference = candidate - baseline
    by_group, by_row = interval(difference, group), interval(difference, np.arange(len(rows)))
    verdict, careless = decide(*by_group, args.margin), decide(*by_row, args.margin)
    print(f"{len(rows)} cases in {len(set(group))} groups")
    print(f"{args.baseline} {baseline.mean():.3f}   {args.candidate} {candidate.mean():.3f}"
          f"   candidate alone right {int((difference > 0).sum())}, baseline alone right {int((difference < 0).sum())}")
    print(f"difference {by_group[0]:+.3f}")
    print(f"  95% interval, resampling {args.group}s: {by_group[1]:+.3f} to {by_group[2]:+.3f}   -> {verdict}")
    print(f"  95% interval, resampling rows:     {by_row[1]:+.3f} to {by_row[2]:+.3f}   -> {careless}  (rows are not independent)")
    return [metric("cases", "Test cases", len(rows), "test"), metric("groups", "Independent groups", len(set(group)), "test"),
            metric("baseline", f"Accuracy, {args.baseline}", float(baseline.mean()), "test"),
            metric("candidate", f"Accuracy, {args.candidate}", float(candidate.mean()), "test"),
            metric("candidate_only", "Only the candidate right", int((difference > 0).sum()), "test"),
            metric("baseline_only", "Only the baseline right", int((difference < 0).sum()), "test"),
            metric("difference", "Paired difference", by_group[0], "test"),
            metric("low", "95% interval by group, low end", by_group[1], "test"), metric("high", "95% interval by group, high end", by_group[2], "test"),
            metric("row_low", "Interval if rows were independent, low end", by_row[1], "test"),
            metric("row_high", "Interval if rows were independent, high end", by_row[2], "test"),
            metric("verdict", "Decision", verdict, "test"), metric("margin", "Smallest gain worth having", args.margin, detail=True)]


def coverage(args):
    """Cases in a group win or lose together, because the group itself favours one model."""
    truth, results = 0.05, []
    for groups in args.groups:
        hits = {"group": 0, "row": 0}
        for trial in range(args.trials):
            rng = np.random.default_rng([groups, trial])
            tilt = np.repeat(rng.normal(truth, 0.25, groups), args.cases)  # what this group prefers
            difference = tilt + rng.normal(0, 0.4, groups * args.cases)    # and what each case adds
            names = np.repeat(np.arange(groups), args.cases)
            for how, unit in (("group", names), ("row", np.arange(len(names)))):
                _, low, high = interval(difference, unit, draws=1000, seed=trial)
                hits[how] += low <= truth <= high
        results.append((groups, hits["group"] / args.trials, hits["row"] / args.trials))
        print(f"{groups:>4} groups of {args.cases}: interval contains the truth {results[-1][1]:.1%} resampling groups,"
              f" {results[-1][2]:.1%} resampling rows   (should be 95%)", flush=True)
    return [metric(f"{how}_{g}", f"{g} groups of {args.cases}, resampling {how}s", 100 * share, "simulated", "%", 1)
            for g, by_group, by_row in results for how, share in (("group", by_group), ("row", by_row))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    c = sub.add_parser("compare")
    c.add_argument("predictions", type=Path)
    c.add_argument("--baseline", required=True)
    c.add_argument("--candidate", required=True)
    c.add_argument("--group", required=True, help="the column naming the independent unit")
    c.add_argument("--margin", type=float, required=True, help="smallest gain worth having; choose it before you look")
    c.add_argument("--out", type=Path, default=Path("runs/bootstrap"))
    v = sub.add_parser("coverage")
    v.add_argument("--groups", type=int, nargs="+", default=[5, 16, 50])
    v.add_argument("--cases", type=int, default=8, help="cases in each group")
    v.add_argument("--trials", type=int, default=2000)
    v.add_argument("--out", type=Path, default=Path("runs/bootstrap-coverage"))
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    run = Run(seeds=[0] if args.what == "compare" else range(args.trials) if args.trials <= 50 else [0, args.trials - 1])
    run.save(args.out / "receipt.json", {"compare": compare, "coverage": coverage}[args.what](args))


if __name__ == "__main__":
    main()
