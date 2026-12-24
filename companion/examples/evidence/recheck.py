"""Recompute a reported score from the saved predictions. Do not trust the headline.

    python examples/evidence/recheck.py runs/leaky-split
    python examples/evidence/recheck.py runs/leaky-split --same-cases-as runs/another

Reads summary.json (the claim) and predictions.csv (one row per case, with its true answer).
Exits with an error if they disagree. Standard library only.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def load(folder):
    summary = json.loads((folder / "summary.json").read_text())
    with (folder / "predictions.csv").open(newline="") as f:
        return summary, list(csv.DictReader(f))


def fingerprint(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def problems(folder):
    """Everything in the summary that the rows do not support."""
    summary, rows = load(folder)
    ids, found = [r["case"] for r in rows], []
    if len(set(ids)) != len(ids):
        found.append(f"{len(ids) - len(set(ids))} case ids appear more than once")
    if summary["cases"] != len(rows):
        found.append(f"summary says {summary['cases']} cases, the file has {len(rows)}")
    if summary["case_ids_sha256"] != fingerprint(ids):
        found.append("these are not the cases the summary was made from")
    for model, claimed in summary["models"].items():
        correct = sum(r[model] == r["truth"] for r in rows)
        actual = correct / len(rows)
        print(f"{model:<10} claimed {claimed:.4f}   recomputed {actual:.4f}  ({correct}/{len(rows)})")
        if abs(actual - claimed) > 1e-9:
            found.append(f"{model}: claimed {claimed:.4f}, the predictions give {actual:.4f}")
    return found


def case_difference(one, other):
    """Two scores can be compared only if they come from the same cases. Equal counts do not show that."""
    a, b = ({r["case"]: r["truth"] for r in load(f)[1]} for f in (one, other))
    found = []
    if a.keys() != b.keys():
        found.append(f"{len(a)} and {len(b)} cases, but only {len(a.keys() & b.keys())} in common")
    changed = sum(a[k] != b[k] for k in a.keys() & b.keys())
    if changed:
        found.append(f"{changed} shared cases have different true answers")
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--same-cases-as", type=Path, metavar="RUN")
    args = p.parse_args()
    found = problems(args.run)
    if args.same_cases_as:
        found += case_difference(args.run, args.same_cases_as)
    for line in found:
        print("PROBLEM:", line)
    print("the claim does not hold" if found else "the claim holds")
    sys.exit(bool(found))


if __name__ == "__main__":
    main()
