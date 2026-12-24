"""Run one trainer with several seeds, and optionally several settings. Report mean and spread.

    python examples/tiny-ml/repeat.py --out runs/grids --final-data data/one-object \\
        --variant grid-1 "--grid 1" --variant grid-4 "--grid 4" \\
        -- train_detector.py --data data/one-object

Runs land in OUT/VARIANT/seed-N. --final-data also scores every finished run on the test
split: use it at the end, when the settings are chosen.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from vision_common import Run, metric

HERE = Path(__file__).resolve().parent


def one_run(script, options, folder, seed, final_data):
    """Train, perhaps test, and return the metrics by key and the trainer's own receipt."""
    subprocess.run([sys.executable, HERE / script, *options, "--out", folder, "--seed", str(seed)], check=True)
    receipt = json.loads((folder / "receipt.json").read_text())
    metrics = receipt["metrics"]
    for i, data in enumerate(final_data):
        subprocess.run([sys.executable, HERE / "final_test.py", folder, "--data", data], check=True)
        for m in json.loads((folder / f"final-{data.name}-test.json").read_text())["metrics"]:
            metrics.append(m if i == 0 else m | {"key": f"{m['key']}_on_{data.name}".replace("-", "_"),
                                                 "label": f"{m['label']}, on {data.name}"})
    return {m["key"]: m for m in metrics}, receipt


def summarise(name, rows):
    """The mean over seeds, with the lowest and highest kept beside it."""
    found, prefix = [], f"{name.replace('-', '_')}_" if name else ""
    for key, m in rows[0].items():
        values = [r[key]["value"] for r in rows]
        if None in values:
            continue
        label = f"{name}: {m['label']}" if name else m["label"]
        mean, split = sum(values) / len(values), m.get("split", "")
        found.append(metric(prefix + key, label, mean if min(values) < max(values) else values[0], split))
        found += [metric(f"{prefix}{key}_min", f"{label}, lowest seed", min(values), split, detail=True),
                  metric(f"{prefix}{key}_max", f"{label}, highest seed", max(values), split, detail=True)]
        print(f"{label:60s} {split:5s} mean {mean:10.3f}  from {min(values):.3f} to {max(values):.3f}")
    return found


def main():
    if "--" not in sys.argv:
        raise SystemExit(__doc__)
    cut = sys.argv.index("--")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--final-data", type=Path, nargs="+", default=[], help="one or more data folders to test on")
    p.add_argument("--variant", nargs=2, action="append", metavar=("NAME", "OPTIONS"))
    a = p.parse_args(sys.argv[1:cut])
    script, *shared = sys.argv[cut + 1:]
    if a.out.exists() and any(a.out.iterdir()):
        p.error(f"{a.out} is not empty; choose a new --out")
    run, metrics, receipts = Run(a.seeds), [], []
    for name, extra in a.variant or [("", "")]:
        rows = []
        for seed in a.seeds:
            print(f"== {name} seed {seed}", flush=True)
            row, receipt = one_run(script, shared + extra.split(), a.out / name / f"seed-{seed}", seed, a.final_data)
            rows.append(row)
            receipts.append(receipt)
        metrics += summarise(name, rows)
    path = run.save(a.out / "receipt.json", metrics)
    facts = json.loads(path.read_text())  # this process never touched the GPU; the trainers did
    facts["hardware"], facts["software"] = receipts[0]["hardware"], receipts[0]["software"]
    facts["budget"]["mean_s_per_training"] = round(sum(r["budget"]["wall_s"] for r in receipts) / len(receipts), 1)
    peaks = [r["budget"]["peak_vram_mib"] for r in receipts if "peak_vram_mib" in r["budget"]]
    if peaks:
        facts["budget"]["peak_vram_mib"] = max(peaks)
    path.write_text(json.dumps(facts, indent=1) + "\n")


if __name__ == "__main__":
    main()
