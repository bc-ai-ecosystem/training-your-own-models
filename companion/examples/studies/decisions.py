"""Audit timing, decisions and optional tool records from the companion."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def profiles(data):
    result = {}
    budgets = set()
    for method in ("full", "lora", "qlora"):
        runs = data[method]
        if [r["fit"]["seed"] for r in runs] != [7, 19]:
            raise ValueError("wrong seeds")
        for row in runs:
            fit = row["fit"]
            budgets.add(tuple(fit[k] for k in ("steps", "batch", "tokens", "graded")))
            if len(row["generation"]["solo_ms"]) != 6:
                raise ValueError("incomplete solo timing")
            result[f"{method}_{fit['seed']}_seconds"] = fit["seconds"]
        result[method + "_train"] = max(r["fit"]["peak_mib"] for r in runs)
        result[method + "_infer"] = max(r["generation"]["peak_mib"] for r in runs)
        result[method + "_ms"] = max(median(r["generation"]["solo_ms"]) for r in runs)
    if len(budgets) != 1:
        raise ValueError("token or update budget changed")
    return result


def students(data):
    result = {}
    for split in ("validation", "test"):
        panel = data[split]
        gold = panel["gold"]
        if set(gold) != {f"{split}-{i:03}" for i in range(384)} or len(panel["records"]) != 12:
            raise ValueError("wrong panel")
        for method in ("teacher", "direct", "hard", "soft"):
            runs = [r for r in panel["records"] if r["method"] == method]
            if [r["seed"] for r in runs] != [7, 19, 31]:
                raise ValueError("wrong seeds")
            if any(r["predictions"].keys() != gold.keys() for r in runs):
                raise ValueError("different cases")
            result[method + "_" + split] = mean(sum(r["predictions"][i] == y for i, y in gold.items())
                                                / len(gold) for r in runs)
            if split == "validation":
                result[method + "_fit"] = mean(r["seconds"] for r in runs)
                if method == "teacher":
                    result["label"] = mean(r["label_seconds"] for r in runs)
                elif method in ("hard", "soft"):
                    result[method + "_total"] = result[method + "_fit"] + result["teacher_fit"] + result["label"]
    for a, b in zip(data["validation"]["records"], data["test"]["records"], strict=True):
        if (a["seed"], a["method"], a["digest"]) != (b["seed"], b["method"], b["digest"]):
            raise ValueError("different weights")
    return result


def managed(data):
    report = data["receipt"]
    result = {name: row["build"] for name, row in report["plans"].items()}
    for name in ("tfidf", "majority"):
        rows = data["predictions"][name]
        if hashlib.sha256(json.dumps(rows).encode()).hexdigest() != report["checks"][name]["sha256"]:
            raise ValueError("archived predictions differ from managed digest")
        result[name + "_cases"] = len(rows)
    return result


def embedding(data):
    cases = data["cases"]
    if [r["id"] for r in cases] != ["code", "question", "unicode"]:
        raise ValueError("different rows")
    differences = []
    for row in cases:
        if len(row["direct"]) != 384:
            raise ValueError("wrong width")
        differences.extend(abs(a-b) for a, b in zip(row["direct"], row["served"], strict=True))
    if not all(math.isfinite(v) and v <= 1e-5 for v in differences):
        raise ValueError("served output mismatch")
    return dict(rows=len(cases), coordinates=len(differences), maximum=max(differences))


def desk(data):
    package, run = data["package"], data["new-desk"]
    if run["sha256"] != package["sha256"] or package["bytes"] > 102400:
        raise ValueError("wrong package")
    cases = run["cases"]
    if {r["id"] for r in cases} != {f"n{i:02}" for i in range(1, 21)} or len(cases) != 20:
        raise ValueError("missing or duplicate message")
    for r in cases:
        scores = r["probabilities"]
        top = max(scores)
        if not math.isclose(sum(scores), 1) or len(scores) != 4:
            raise ValueError("wrong probabilities")
        if r["desk"] != (r["labels"][scores.index(top)] if top >= package["threshold"] else "review"):
            raise ValueError("wrong suggestion")
    accepted = [r for r in cases if r["desk"] != "review"]
    return dict(size=package["bytes"], total=len(cases), suggestions=len(accepted),
                correct=sum(r["desk"] == r["label"] for r in accepted),
                errors=sum(r["label"] == "review" for r in accepted),
                job=max(next(r for r in cases if r["id"] == "n20")["probabilities"]))


CHECKS = dict(profiles=profiles, students=students, managed=managed, embedding=embedding, desk=desk)


def replay(name):
    return CHECKS[name](json.loads((ROOT / (name + ".json")).read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=CHECKS)
    print(json.dumps(replay(cli.parse_args().name), indent=2))
