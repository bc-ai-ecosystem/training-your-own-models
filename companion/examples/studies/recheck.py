"""Recompute decisions from archived case-level predictions with the standard library."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def paired(keys, result):
    if set(keys) != result.keys() or len(keys) != len(result):
        raise ValueError("different case IDs")


def notes(data):
    results = {}
    gold = data["gold"]
    if len(gold) != 48 or len(data["checks"]) != 12:
        raise ValueError("wrong test size")
    for key, run in data["runs"].items():
        paired(gold, run["answers"])
        results[key + "_exact"] = sum(v == run["answers"][k].strip() for k, v in gold.items())
        results[key + "_kept"] = sum(a == b for a, b in zip(data["checks"], run["choices"], strict=True))
    return results


def vision(data):
    results = {}
    for split, panel in data.items():
        labels = panel["gold"]
        if len(labels) != {"test": 72, "validation": 48}[split]:
            raise ValueError("wrong panel size")
        for name, fits in panel["fits"].items():
            paired(["3", "11"], fits)
            scores, misses = [], []
            for guesses in fits.values():
                paired(labels, guesses)
                counts = Counter(labels.values()) + Counter(guesses.values())
                hits = Counter(v for k, v in labels.items() if guesses[k] == v)
                scores.append(mean(2 * hits[v] / counts[v] for v in ("intact", "chipped", "scratched")))
                misses.append(sum(v != "intact" and guesses[k] == "intact" for k, v in labels.items()))
            results[name + "_" + split] = mean(scores)
            results[name + "_miss_" + split] = mean(misses)
    return results


def reports(data):
    result = {}
    labels = data["gold"]
    if len(labels) != 72:
        raise ValueError("expected 72 views")
    for name, panel in data["runs"].items():
        for mode in ("paired", "missing", "swapped"):
            rows = panel[mode]
            paired(labels, rows)
            exact = follows = alarms = valid = 0
            for key, row in rows.items():
                photo, text = row["image"], row["text"]
                if ((mode == "missing" and photo is not None) or (mode == "paired" and photo != key)
                        or (mode == "swapped" and labels[photo] == labels[key])):
                    raise ValueError("wrong control")
                try:
                    obj = json.loads(text)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                defect = obj.get("condition")
                alarms += labels[key] == "intact" and defect in ("chipped", "scratched")
                valid += (set(obj) == {"condition", "action"} and obj["action"] in ("pass", "hold")
                          and defect in ("intact", "chipped", "scratched"))
                if obj == {"condition": defect, "action": "pass" if defect == "intact" else "hold"}:
                    exact += defect == labels[key]
                    follows += photo is not None and defect == labels[photo]
            result.update({f"{name}_{mode}_{k}": v for k, v in
                           dict(exact=exact, valid=valid, follows=follows, alarms=alarms).items()})
    return result


def search(data):
    results = {}
    for name, record in data.items():
        results[name + "_bytes"] = record["index_bytes"]
        results[name + "_ms"] = median(record["times"])
        if len(record["times"]) != 72:
            raise ValueError("wrong query count")
        for kind in ("code", "named", "plain"):
            ranks = record["ranks"][kind]
            paired([f"A{i:02}" for i in range(1, 25)], ranks)
            if not all(1 <= r <= 24 for r in ranks.values()):
                raise ValueError("invalid rank")
            results[name + "_" + kind] = sum(r <= 5 for r in ranks.values())
            results[name + "_" + kind + "_first"] = list(ranks.values()).count(1)
    return results


def cutouts(data):
    results = {}
    if [r["id"] for r in data["rows"]] != [str(i) for i in range(1, 25)]:
        raise ValueError("wrong sheet order")
    for name in ("sd", "z"):
        panel = [r for r in data["rows"] if r["model"] == name]
        expected = [f"{p}-{s}.png" for p in ("boot", "pears", "pair", "star") for s in (17, 29, 41)]
        if sorted(r["file"] for r in panel) != sorted(expected):
            raise ValueError("wrong sample grid")
        for axis in ("content", "presentation"):
            if any(r[axis] not in ("0", "1") for r in panel):
                raise ValueError("invalid mark")
            results[name + "_" + axis] = sum(int(r[axis]) for r in panel)
        results[name + "_both"] = sum(r["content"] == r["presentation"] == "1" for r in panel)
        results[name + "_seconds"] = median(r["seconds"] for r in panel)
        results[name + "_gap"] = min(r["distance"] for r in panel)
        results[name + "_variation"] = mean(data["pairs"][name])
    return results


STUDIES = {"cutouts": cutouts, "notes": notes, "vision": vision, "reports": reports, "search": search}


def replay(study):
    return STUDIES[study](json.loads((ROOT / (study + ".json")).read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=STUDIES)
    print(json.dumps(replay(cli.parse_args().study), indent=2))
