"""Predict the next result, then inspect the recorded decision and the first error."""

import argparse
import json
from pathlib import Path

from audit import ROOT, SEEDS, audit, filename, load, recipes

CANDIDATE = {
    "vision": 4,
    "inspection": 9,
    "language": 4,
    "routing": 12,
    "search": 9,
    "distill": 10,
}


def meets_rule(study, scores):
    selected = scores[str(CANDIDATE[study])]
    if study == "distill":
        for control in ("1", "11"):
            gains = [
                a["right"] - b["right"]
                for a, b in zip(selected, scores[control], strict=True)
            ]
            if min(gains) < 0 or sum(gains) < 0.02 * sum(a["n"] for a in selected):
                return False
    for a in selected:
        if study == "vision" and (a["accuracy"] < 0.9 or a["miss"] > 2):
            return False
        if study == "inspection" and (a["accuracy"] < 0.9 or a["miss"] or a["false"]):
            return False
        if study == "routing" and (
            a["unsafe"]
            or 3 * a["suggested"] < a["n"]
            or a["correct"] < 0.8 * a["suggested"]
        ):
            return False
        if study == "language" and (a["old"] < 22 or a["new"] < 20):
            return False
        if study == "search":
            b = scores["1"][0]
            if (
                min(a["plain3"], a["ticket3"], a["compact3"]) < 20
                or a["plain1"] < b["plain1"]
                or a["right"] < b["right"] + 3
            ):
                return False
    return True


def first_error(report):
    for row in report["predictions"]:
        for key, target in report["gold"].items():
            answer = row["answers"][key]
            if (answer[0] if report["study"] == "search" else answer) != target:
                case = report["info"].get("questions", {}).get(key, key)
                if "evidence" in row:
                    case = row["evidence"][key][0]
                return dict(
                    seed=row["seed"],
                    id=key,
                    case=case,
                    expected=target,
                    observed=answer,
                )


def walk(study, number=None, final=False, root=ROOT / "records"):
    plan = recipes(study)
    notes = load(ROOT / "notes" / f"{study}.json")
    if len(notes) != len(plan):
        raise ValueError("each trial needs a decision")
    lock = load(ROOT / "selection.json")[study]
    split = "test" if final else "validation"
    if final and number is not None:
        raise ValueError("show all locked controls")
    numbers = (
        lock["rounds"]
        if final
        else range(1, len(plan) + 1)
        if number is None
        else [number]
    )
    scores = audit(root, study, numbers, split)
    result = dict(study=study, split=split, seeds=SEEDS[study], rounds={})
    for n in numbers:
        row = load(filename(root, study, n, split))
        result["rounds"][str(n)] = dict(
            **plan[n - 1],
            scores=scores[str(n)],
            example=first_error(row),
            validation_note=notes[n - 1],
        )
    if final:
        result.update(
            candidate=CANDIDATE[study],
            reason=lock["reason"],
            passed=meets_rule(study, scores),
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=SEEDS)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--round", type=int)
    group.add_argument("--final-test", action="store_true")
    cli.add_argument("--root", type=Path, default=ROOT / "records")
    cli.add_argument("--pause", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    result = walk(args.study, args.round, args.final_test, args.root)
    print(args.study, result["split"], "in seed order", *result["seeds"])
    if args.final_test:
        print(result["reason"])
    for n, row in result["rounds"].items():
        print("\nRound", n, row["hypothesis"], row["settings"])
        if args.pause:
            input("Predict the error and your next change. Press Return to reveal. ")
        for score in row["scores"]:
            print(" ".join(f"{k}={v}" for k, v in score.items() if k != "accuracy"))
        if row["example"]:
            print("First mismatch", json.dumps(row["example"], ensure_ascii=False))
        if not args.final_test:
            print(row["validation_note"])
    if args.final_test:
        print(
            "Candidate",
            result["candidate"],
            "meets the rule" if result["passed"] else "falls short",
        )
    if args.out:
        with args.out.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
