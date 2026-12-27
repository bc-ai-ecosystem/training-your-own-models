"""Recompute the workshop metrics and figures from the offline reader files."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

BOOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BOOK / "companion/examples/workshops"))
from audit import ROOT, SEEDS, filename, load
from walk import walk
from replicate import compare


def results(name, visible):
    metrics, lines = [], {}

    def metric(key, label, value, split):
        item = dict(
            key=key, label=label, value=value, split=split, detail=key not in visible
        )
        if isinstance(value, float):
            item.update(digits=2, unit="%")
        metrics.append(item)

    for final in [False, True]:
        panel = walk(name, final=final)
        split = panel["split"]
        for number, row in panel["rounds"].items():
            n = int(number)
            data = load(filename(ROOT / "records", name, n, split))
            prefix = ("t" if final else "v") + number
            for prediction, score in zip(
                data["predictions"], row["scores"], strict=True
            ):
                seed = prediction["seed"]
                fields = {
                    "language": ["old", "new"],
                    "vision": ["right", "false", "miss"],
                    "inspection": ["right", "false", "miss", "review"],
                    "routing": ["correct", "suggested", "unsafe"],
                    "distill": ["right"],
                    "search": [
                        "right",
                        "plain1",
                        "plain3",
                        "compact1",
                        "compact3",
                        "ticket1",
                        "ticket3",
                    ],
                }[name]
                if name == "language":
                    score["probes"] = prediction["probes"]["correct"]
                    fields.append("probes")
                if name == "inspection" and n == 9:
                    score["rescans"] = prediction["rescans"]
                    fields.append("rescans")
                label = f"Round {n}" + (f", seed {seed}" if seed else "")
                for field in fields:
                    key = f"{prefix}_{field}" + (f"_{seed}" if seed else "")
                    metric(key, f"{label}, {field}", score[field], split)
                if not final:
                    plot = {
                        "routing": ["correct", "unsafe"],
                        "search": ["plain1", "ticket1", "compact1"],
                        "language": ["old", "new"],
                    }.get(name, ["right"])
                    for field in plot:
                        key = field + (f", seed {seed}" if seed else "")
                        lines.setdefault(key, []).append([n, score[field]])
            if name == "distill":
                metric(
                    prefix + "_mean",
                    f"Round {n}, mean accuracy",
                    100 * mean(x["accuracy"] for x in row["scores"]),
                    split,
                )
    if name == "inspection":
        repeated = ROOT / "repeat"
        changed = compare(name, repeated)
        for key in ("decisions", "changed"):
            metric("repeat_" + key, "Repeat " + key, changed[key], "validation")
        for number, row in walk(name, final=True, root=repeated)["rounds"].items():
            for seed, stats in zip(SEEDS[name], row["scores"], strict=True):
                for field in ("right", "miss", "false"):
                    metric(
                        f"repeat{number}_{field}_{seed}",
                        f"Repeat {number}, seed {seed}, {field}",
                        stats[field],
                        "test",
                    )
    if visible - {x["key"] for x in metrics}:
        raise ValueError("unknown visible metric")
    curve = dict(
        title="Validation decisions in trial order",
        x_label="Round",
        y_label="Cases",
        series=[dict(name=k, points=v) for k, v in lines.items()],
    )
    return metrics, curve


def check(write):
    for name, seeds in SEEDS.items():
        slug = "workshop-" + name
        path = BOOK / "evidence/receipts" / (slug + ".json")
        receipt = load(path)
        visible = {m["key"] for m in receipt["metrics"] if not m.get("detail")}
        first = load(filename(ROOT / "records", name, 1, "validation"))
        metrics, curve = results(name, visible)
        receipt.update(
            metrics=metrics,
            seeds=seeds,
            curve=slug,
            hardware=dict(device=first["info"]["device"], platform="Linux"),
            software=dict(python=first["python"], **first["packages"]),
        )
        for file, value in [
            (path, receipt),
            (BOOK / "evidence/curves" / (slug + ".json"), curve),
        ]:
            if write:
                file.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n")
            elif load(file) != value:
                raise ValueError(f"{file.name} does not match recorded trials")
        print(name, len(metrics), "metrics")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    check(cli.parse_args().write)
