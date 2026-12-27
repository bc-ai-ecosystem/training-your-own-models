"""Recompute workshop outcomes from named cases. Only standard Python is needed."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = {
    "vision": [3, 11],
    "inspection": [7, 19],
    "routing": [0],
    "search": [0],
    "language": [7, 19],
    "distill": [7, 19, 31],
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def score(study, gold, answers):
    if not gold or answers.keys() != gold.keys():
        raise ValueError("missing or unexpected cases")
    domains = {
        "vision": {"intact", "chipped", "scratched"},
        "inspection": {"intact", "chipped", "scratched", "review"},
        "routing": {"access", "delivery", "refund", "invoice", "review"},
    }
    for k, y in gold.items():
        a = answers[k]
        if study in domains and (a not in domains[study] or y not in domains[study]):
            raise ValueError("unknown class")
        if study == "distill" and any(
            type(v) is not int or v not in range(3) for v in (a, y)
        ):
            raise ValueError("unknown sensor output")
        if study == "language" and not isinstance(a, str):
            raise ValueError("expected text")
        if study == "search" and (
            not isinstance(a, list) or not all(isinstance(i, str) for i in a)
        ):
            raise ValueError("expected ranked IDs")
    pairs = [(v, answers[k]) for k, v in gold.items()]
    stats = dict(n=len(gold), right=sum(a == b for a, b in pairs))
    if study in ("vision", "inspection"):
        stats.update(
            false=sum(
                a == "intact" and b not in ("intact", "review") for a, b in pairs
            ),
            miss=sum(a != "intact" and b == "intact" for a, b in pairs),
            review=sum(b == "review" for _, b in pairs),
        )
    if study == "language":
        for tag in ("old", "new"):
            stats[tag] = sum(
                answers[k] == y for k, y in gold.items() if k.startswith(tag + "-")
            )
    if study == "routing":
        accepted = [(a, b) for a, b in pairs if b != "review"]
        stats.update(
            unsafe=sum(a == "review" for a, _ in accepted),
            suggested=len(accepted),
            correct=sum(a == b for a, b in accepted),
        )
    if study == "search":
        if any(len(v) != 3 or len(set(v)) != 3 for v in answers.values()):
            raise ValueError("three distinct ranks required")
        for group in ("plain", "ticket", "compact"):
            ids = [i for i in gold if i.startswith(group + "-")]
            for depth in (1, 3):
                stats[group + str(depth)] = sum(
                    gold[i] in answers[i][:depth] for i in ids
                )
        stats["right"] = sum(gold[i] == answers[i][0] for i in gold)
    stats["accuracy"] = stats["right"] / stats["n"]
    return stats


def validate(run, study, number, split, recipe, gold):
    if (run["study"], run["number"], run["split"], run["recipe"]) != (
        study,
        number,
        split,
        recipe,
    ):
        raise ValueError("wrong study, round, split or recipe")
    if run["cases"] != digest(run["gold"]) or run["gold"] != gold:
        raise ValueError("case manifest changed")
    if [r["seed"] for r in run["predictions"]] != SEEDS[study]:
        raise ValueError("unpaired seeds")
    return [score(study, gold, r["answers"]) for r in run["predictions"]]


def load(path):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate field or case ID")
        return dict(items)

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def recipes(study):
    return load(ROOT / "recipes" / f"{study}.json")


def filename(root, study, number, split):
    return root / study / f"{number:02}-{split}.json"


def compare_fits(previous, current):
    if previous["gold"].keys() & current["gold"].keys():
        raise ValueError("validation cases repeated")
    for a, b in zip(previous["predictions"], current["predictions"], strict=True):
        if (
            a["seed"] != b["seed"]
            or not a.get("weights")
            or a["weights"] != b.get("weights")
        ):
            raise ValueError("different fitted states")


def audit(root, study, numbers, split):
    plan = recipes(study)
    lock = load(ROOT / "selection.json")[study]
    if digest(plan) != lock["recipes"] or (
        split == "test" and list(numbers) != lock["rounds"]
    ):
        raise ValueError("outside the locked plan")
    reference = load(filename(root, study, 1, split))["gold"]
    results = {}
    for n in numbers:
        if n < 1 or n > len(plan):
            raise ValueError("unknown trial")
        record = load(filename(root, study, n, split))
        if study == "inspection":
            from inspection import replay

            cfg = plan[n - 1]["settings"]
            obs = load(root / study / f"observations-{split}.json")
            tiny = (
                load(root / study / f"reduced-{split}.json")
                if cfg.get("tiny")
                else None
            )
            gold, checks, info = replay(cfg, obs, tiny)
            if record["gold"] != gold or any(
                info[k] != v for k, v in record["info"].items()
            ):
                raise ValueError("wrong camera inputs")
            for check, row in zip(checks, record["predictions"], strict=True):
                if {"rescans": 0, **row} != check:
                    raise ValueError("wrong inspection response")
        if split == "test":
            prior = load(filename(root, study, n, "validation"))
            validate(prior, study, n, "validation", plan[n - 1], prior["gold"])
            compare_fits(prior, record)
        results[str(n)] = validate(record, study, n, split, plan[n - 1], reference)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=SEEDS)
    cli.add_argument("--root", type=Path, default=ROOT / "records")
    cli.add_argument("--round", type=int)
    cli.add_argument("--final-test", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    numbers = (
        [args.round]
        if args.round is not None
        else range(1, len(recipes(args.study)) + 1)
    )
    if args.final_test and args.round is not None:
        cli.error("use the entire locked comparison")
    if args.final_test:
        numbers = load(ROOT / "selection.json")[args.study]["rounds"]
    report = audit(
        args.root, args.study, numbers, "test" if args.final_test else "validation"
    )
    for k, rows in report.items():
        print(k, *rows)
    if args.out:
        with args.out.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
