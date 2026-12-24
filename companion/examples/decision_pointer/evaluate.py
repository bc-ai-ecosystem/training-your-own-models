"""Turn saved logits into decisions: temperature, threshold, abstention, and sensitivity to option order.

    python evaluate.py --systems words=runs/words full=runs/full-0 full=runs/full-1 --out runs/compare
    python evaluate.py ... --out runs/final --final-test

Repeat a name to give several seeds of one system. Each folder holds calibration.json, and
test.json for --final-test. The temperature and the threshold are fitted on calibration only.
Files called test-order-*.json hold the same records with the options shuffled.
"""
import argparse
import json
import sys
from pathlib import Path

from decisions import choose_threshold, fit_temperature, group_interval, score, selective, softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402


def order_effect(folder, original):
    """Compare each decision with the ones made on the same record in other orders."""
    changed, moved, compared = 0, 0.0, 0
    for path in sorted(folder.glob("test-order-*.json")):
        for a, b in zip(original, json.loads(path.read_text())):
            p = dict(zip(a["option_ids"], softmax(a["logits"])))
            q = dict(zip(b["option_ids"], softmax(b["logits"])))
            changed += max(p, key=p.get) != max(q, key=q.get)
            moved += max(abs(p[o] - q[o]) for o in p)
            compared += 1
    return {"order_changes_answer": changed / compared, "order_moves_probability": moved / compared} if compared else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--systems", nargs="+", required=True, metavar="NAME=FOLDER")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allowed-error", type=float, default=0.02, help="error we accept among the decisions we act on")
    ap.add_argument("--final-test", action="store_true")
    a = ap.parse_args()
    out, run = Path(a.out), Run([])
    out.mkdir(parents=True)
    split = "test" if a.final_test else "calibration"
    results = {}
    for item in a.systems:
        name, folder = item.split("=", 1)
        folder = Path(folder)
        calibration = json.loads((folder / "calibration.json").read_text())
        scored = json.loads((folder / f"{split}.json").read_text())
        temperature = fit_temperature(calibration)
        threshold = choose_threshold(calibration, temperature, a.allowed_error)
        before, after = score(scored), score(scored, temperature)
        kinds = {k: score([p for p in scored if p["kind"] == k])["accuracy"] for k in dict.fromkeys(p["kind"] for p in scored)}
        results.setdefault(name, []).append({
            "accuracy": before["accuracy"], **{f"accuracy_{k}": v for k, v in kinds.items()}, "temperature": temperature,
            "threshold": threshold, **{f"{m}_{when}": s[m] for m in ("nll", "brier", "calibration_error") for when, s in (("before", before), ("after", after))},
            **selective(scored, temperature, threshold), **(order_effect(folder, scored) if a.final_test else {}),
            "interval": group_interval(scored), "reliability_before": before["reliability"], "reliability_after": after["reliability"]})
    metrics = []
    for name, rows in results.items():
        print(name, f"({len(rows)} run{'s' * (len(rows) > 1)})")
        for key, value in rows[0].items():
            if isinstance(value, (int, float)) and all(r[key] is not None for r in rows):
                mean = sum(r[key] for r in rows) / len(rows)
                print(f"   {key:28s} {mean:.3f}   " + " ".join(f"{r[key]:.3f}" for r in rows))
                metrics.append(metric(f"{name}-{key}", f"{name}: {key.replace('_', ' ')}", mean, split))
    run.save(out / "receipt.json", metrics, per_run=results)


if __name__ == "__main__":
    main()
