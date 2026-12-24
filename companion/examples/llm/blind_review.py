"""Compare two sets of answers without knowing which is which.

  python blind_review.py make --a base.jsonl --b tuned.jsonl --input data/updates_test.jsonl --out review --count 30
  python blind_review.py score review

make   writes review/sheet.csv to fill in, and review/key.json. Do not open the key.
score  reads the filled sheet. Facts come first: an answer that changed the facts cannot win on style.
"""
import argparse
import csv
import json
import random
from pathlib import Path

COLUMNS = ["item", "input", "answer_1", "answer_2", "facts_ok_1 (y/n)", "facts_ok_2 (y/n)", "prefer (1/2/tie)"]


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def make(rows, a, b, count, seed):
    """Two answers per input, each pair in a random order. The key records which side A is on."""
    if not len(rows) == len(a) == len(b):
        raise SystemExit("The three files must have the same rows in the same order")
    rng = random.Random(seed)
    sheet, key = [], {}
    for item, i in enumerate(rng.sample(range(len(rows)), min(count, len(rows))), 1):
        a_first = rng.random() < 0.5
        pair = (a[i]["text"], b[i]["text"]) if a_first else (b[i]["text"], a[i]["text"])
        source = next(m["content"] for m in reversed(rows[i]["messages"]) if m["role"] == "user")
        sheet.append([item, source, *pair, "", "", ""])
        key[str(item)] = {"a_side": 1 if a_first else 2}
    return sheet, key


def score(sheet, key):
    result = {"items": 0, "facts_ok_a": 0, "facts_ok_b": 0, "a_wins": 0, "b_wins": 0, "ties": 0}
    for row in sheet:
        side = key[row["item"]]["a_side"]
        ok = {1: row[COLUMNS[4]].strip().lower() == "y", 2: row[COLUMNS[5]].strip().lower() == "y"}
        choice = row[COLUMNS[6]].strip().lower()
        if choice not in ("1", "2", "tie"):
            raise SystemExit(f"item {row['item']}: write 1, 2 or tie")
        result["items"] += 1
        result["facts_ok_a"] += ok[side]
        result["facts_ok_b"] += ok[3 - side]
        if ok[1] != ok[2]:  # facts decide before taste does
            choice = "1" if ok[1] else "2"
        elif not ok[1]:
            choice = "tie"
        result["ties" if choice == "tie" else "a_wins" if int(choice) == side else "b_wins"] += 1
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    m = sub.add_parser("make")
    for name in ("a", "b", "input", "out"):
        m.add_argument(f"--{name}", required=True)
    m.add_argument("--count", type=int, default=30)
    m.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("folder")
    a = p.parse_args()
    if a.action == "score":
        folder = Path(a.folder)
        with open(folder / "sheet.csv", newline="", encoding="utf-8") as f:
            print(json.dumps(score(list(csv.DictReader(f)), json.loads((folder / "key.json").read_text())), indent=1))
        return
    out = Path(a.out)
    if out.exists():
        p.error("--out exists; a sheet you already filled in is never overwritten")
    sheet, key = make(read(a.input), read(a.a), read(a.b), a.count, a.seed)
    out.mkdir(parents=True)
    with open(out / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([COLUMNS, *sheet])
    (out / "key.json").write_text(json.dumps(key))
    print(f"Fill in {out}/sheet.csv, then: python blind_review.py score {out}")


if __name__ == "__main__":
    main()
