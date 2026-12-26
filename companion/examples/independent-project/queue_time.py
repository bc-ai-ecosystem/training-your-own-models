"""Can a straight line replace the print shop's rule?"""
import argparse
import json
import random
import sys
import time
import tracemalloc
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric


def jobs(seed):
    rng = random.Random(seed)
    return [(pages, 2 + pages + 10 * (pages > 15) + rng.choice([-1, 0, 1]))
            for pages in (rng.randint(1, 20) for _ in range(200))]


def fit(rows):
    x, y = zip(*rows)
    mx, my = mean(x), mean(y)
    slope = sum((p-mx)*(t-my) for p, t in rows) / sum((p-mx)**2 for p in x)
    return [my-slope*mx, slope]


def estimate(weights, pages):
    return weights[0] + weights[1]*pages


def main(out):
    out.mkdir(parents=True)
    run = Run([7, 8])
    tracemalloc.start()
    train, val = jobs(7), jobs(8)
    if any(not (1 <= p <= 20 and t > 0) for p, t in train+val):
        raise ValueError("bad job")
    if fit([(1, 3), (2, 4)]) != [2, 1]:
        raise ValueError("line check failed")
    start = time.perf_counter()
    weights = fit(train)
    elapsed = time.perf_counter()-start
    path = out / "line.json"
    path.write_text(json.dumps(weights))
    saved = json.loads(path.read_text())
    if any(estimate(weights, p) != estimate(saved, p) for p, _ in val):
        raise ValueError("reload changed predictions")
    scores = []
    for name, params in [("rule", [2, 1]), ("line", saved)]:
        for group, limit in [("all", 20), ("short", 5)]:
            error = mean(abs(estimate(params, p)-t) for p, t in val if p <= limit)
            scores.append(metric(name+group, name+" on "+group, error, "validation", "min", 2))
    passed = accept(*(m["value"] for m in scores))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    scores.extend([metric("peak", "Peak traced allocations", peak, unit="bytes"),
                   metric("file", "Saved line", path.stat().st_size, unit="bytes"),
                   metric("fit", "Fit time", elapsed*1000, unit="ms", digits=3)])
    run.save(out / "receipt.json", scores, accepted=passed)
    print("Replace rule?", passed, scores)


def accept(rule, short_rule, line, short_line):
    return line <= rule-0.2 and short_line <= short_rule+0.25


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/jobs"))
    main(parser.parse_args().out)
