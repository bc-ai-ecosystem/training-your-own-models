"""Spend the same number of trials as a grid and at random, then check the winner on fresh data.

    python examples/foundations/search_budget.py --out runs/search

Two settings are searched: the learning rate, which matters a great deal here, and weight decay,
which hardly does. We never know in advance where the good rates are, so each repeat places its
five-decade range somewhere else. Every trial counts, including the bad ones. CPU only, a few minutes.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402
from spirals import fit, make_spirals, network, score  # noqa: E402

DECADES = 5.0       # width of the learning-rate range, in powers of ten
DECAY = (-5.0, -1.0)  # weight decay from 0.00001 to 0.1


def grid(side, low):
    at = lambda low, width, i: 10 ** (low + width * (i + 0.5) / side)  # the middle of each cell
    return [(at(low, DECADES, i), at(DECAY[0], DECAY[1] - DECAY[0], j)) for i in range(side) for j in range(side)]


def at_random(trials, low, g):
    draw = lambda low, width: 10 ** (low + width * torch.rand(1, generator=g).item())
    return [(draw(low, DECADES), draw(DECAY[0], DECAY[1] - DECAY[0])) for _ in range(trials)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/search"))
    p.add_argument("--side", type=int, default=4, help="the grid has side x side trials, and random search gets as many")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--noise", type=float, default=0.5, help="blurs the arms so that no model can be perfect")
    p.add_argument("--validation", type=int, default=100, help="validation examples; few, on purpose")
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    torch.set_num_threads(1)
    run = Run(seeds=range(args.repeats))
    x, y = make_spirals(600, seed=1, noise=args.noise)
    fx, fy = make_spirals(5000, seed=3, noise=args.noise)  # stands in for the future: never used to choose
    args.out.mkdir(parents=True)

    trials = args.side ** 2
    log, chosen = [], {"grid": [], "random": []}
    for repeat in range(args.repeats):
        vx, vy = make_spirals(args.validation, seed=100 + repeat, noise=args.noise)
        g = torch.Generator().manual_seed(repeat)
        low = -6 + 2 * torch.rand(1, generator=g).item()  # the range starts between 0.000001 and 0.0001
        for method, settings in (("grid", grid(args.side, low)), ("random", at_random(trials, low, g))):
            results = []
            for i, (lr, decay) in enumerate(settings):
                model = network(seed=1000 * repeat + i)
                fit(model, x, y, lr, args.steps, weight_decay=decay, seed=i)
                results.append({"method": method, "repeat": repeat, "rate": lr, "decay": decay,
                                "validation": score(model, vx, vy)["accuracy"], "fresh": score(model, fx, fy)["accuracy"]})
            best = max(results, key=lambda r: r["validation"])
            chosen[method].append(best)
            log += results
            print(f"repeat {repeat}  {method:<6} {trials} trials  best rate {best['rate']:.2g}"
                  f"  validation {best['validation']:.3f}  fresh {best['fresh']:.3f}", flush=True)
    metrics = [metric("trials", "Trials given to each method, each repeat", trials)]
    for method, best in chosen.items():
        metrics += [metric(f"{method}_validation", f"{method.capitalize()}: winner's accuracy where it was chosen", mean(b["validation"] for b in best), "validation"),
                    metric(f"{method}_fresh", f"{method.capitalize()}: the same winner on 5,000 fresh examples", mean(b["fresh"] for b in best), "fresh"),
                    metric(f"{method}_worst", f"{method.capitalize()}: least lucky repeat", min(b["fresh"] for b in best), "fresh")]
    wins = sum(r["fresh"] > g["fresh"] for r, g in zip(chosen["random"], chosen["grid"]))
    metrics.append(metric("random_wins", "Repeats where random search found the better model", wins, "fresh", unit=f"of {args.repeats}"))
    (args.out / "trials.json").write_text(json.dumps(log, indent=1) + "\n")
    run.save(args.out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
