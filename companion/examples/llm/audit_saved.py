"""Recheck the archived methods-test or tools-test outputs on CPU, in their original order."""
import argparse
import json
import sys
from pathlib import Path

import catalog
import updates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402


def notes(data):
    rows = updates.make_rows("test", 200, 0)
    for method in ("lora", "full"):
        checks = [updates.check_note(row["facts"], text) for seed in range(3)
                  for row, text in zip(rows, data[f"{method} seed {seed}"]["notes"], strict=True)]
        for key in ("correct", "exact", "exact_job", "exact_status", "exact_result", "exact_plan"):
            yield metric(method + "_" + key, method + " " + ("five checks" if key == "correct" else key.replace("_", " ")),
                         sum(c[key] for c in checks), "600 notes", detail=key.startswith("exact_"))


def tools(data):
    episodes = catalog.make_episodes("test", 150, 0, True)
    for method, label in (("clean", "clean transcripts"), ("faults", "with timeouts")):
        pairs = [(r, e) for seed in range(3)
                 for r, e in zip(data[f"{label} {seed}"]["live"], episodes, strict=True)]
        if any(r["faults"] != e["faults"] for r, e in pairs):
            raise ValueError("episode order changed")
        cases = [(r, e) for r, e in pairs if e["faults"] == 99]
        for key, count in [
            ("cases", len(cases)),
            ("accepted", sum(r["end"] == "right" for r, e in cases)),
            ("one_call_pass", sum(r["end"] == "right" and r["calls"] == 1 for r, e in cases)),
            ("exact", sum(r["last"] == e["messages"][-1]["content"] and
                          r["calls"] == sum(bool(m.get("tool_calls")) for m in e["messages"]) for r, e in cases)),
        ]:
            yield metric(method + "_" + key, label + " " + key.replace("_", " "), count, "permanent timeout")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["notes", "tools"])
    parser.add_argument("saved", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run = Run(range(3))
    measure = notes if args.study == "notes" else tools
    metrics = list(measure(json.loads(args.saved.read_text())))
    args.out.mkdir(parents=True)
    run.save(args.out / "receipt.json", metrics)
    for row in metrics:
        print(row["key"], row["value"])
