#!/usr/bin/env python3
"""Join your blind scores to the model names, after the scoring is finished.

    python examples/diffusion/tally_scores.py runs/cards-val

Fill in the two empty columns of blind.csv with 0 or 1 first, while looking only at blind.jpg.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

QUESTIONS = ("object_right_0_or_1", "paper_card_style_0_or_1")


def tally(folder):
    """{(model, kind): [pictures, object right, card style]}"""
    key = json.loads((folder / "blind_key.json").read_text())
    cases = {c["file"]: c for c in csv.DictReader((folder / "cases.csv").open(newline=""))}
    counts = defaultdict(lambda: [0, 0, 0])
    for row in csv.DictReader((folder / "blind.csv").open(newline="")):
        if any(row[q] not in ("0", "1") for q in QUESTIONS):
            raise ValueError(f"picture {row['number']} has no score of 0 or 1 in every column")
        case = cases[key[int(row["number"])]]
        count = counts[case["model"], case["kind"]]
        count[0] += 1
        for i, question in enumerate(QUESTIONS, 1):
            count[i] += int(row[question])
    return dict(counts)


def main():
    folder = Path(sys.argv[1])
    counts = tally(folder)
    print(f"{'model':24} {'prompts':9} {'pictures':>8} {'object':>7} {'style':>6}")
    for (model, kind), (n, right, style) in sorted(counts.items()):
        print(f"{model:24} {kind:9} {n:8} {right:7} {style:6}")
    (folder / "blind_counts.json").write_text(json.dumps(
        [{"model": m, "kind": k, "pictures": n, "object_right": r, "card_style": s}
         for (m, k), (n, r, s) in sorted(counts.items())], indent=1) + "\n")


if __name__ == "__main__":
    main()
