"""Recalculate the routing comparison from saved predictions. Standard library only."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

METHODS = ("majority", "tfidf", "modernbert", "qwen", "lfm")
LABELS = ("access", "delivery", "invoice", "refund")


def summarize(rows):
    customers = defaultdict(list)
    cases = set()
    for row in rows:
        if row["case"] in cases:
            raise ValueError("duplicate case")
        cases.add(row["case"])
        if any(row[key] not in LABELS for key in ("truth", *METHODS)):
            raise ValueError("unknown or missing label")
        customers[row["customer"]].append(row)
    if any(len(group) != 2 or len({r["truth"] for r in group}) != 1 for group in customers.values()):
        raise ValueError("incomplete or inconsistent customer pair")
    actual = Counter(r["truth"] for r in rows)
    if set(actual) != set(LABELS):
        raise ValueError("missing destination")
    scores = {}
    for method in METHODS:
        predicted = Counter(r[method] for r in rows)
        correct = Counter(r["truth"] for r in rows if r["truth"] == r[method])
        f1 = [2 * correct[label] / (actual[label] + predicted[label]) for label in LABELS]
        perfect = sum(all(r[method] == r["truth"] for r in group) for group in customers.values())
        scores[method] = (sum(f1) / len(f1), sum(correct.values()), perfect)
    return scores


if __name__ == "__main__":
    with Path(__file__).with_name("predictions.csv").open(newline="", encoding="utf-8") as stream:
        messages = list(csv.DictReader(stream))
    if len(messages) != 32:
        raise ValueError("expected 32 held-out messages")
    for method, (f1, hits, pairs) in summarize(messages).items():
        print(f"{method:12} macro F1 {f1:.3f}   messages {hits}/32   complete pairs {pairs}/16")
