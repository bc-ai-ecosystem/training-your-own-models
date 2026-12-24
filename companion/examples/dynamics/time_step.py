"""Many small predictions or a few large ones? Cover the same 400 steps in jumps of 1, 5, 20 and 80.

    python examples/dynamics/time_step.py --output runs/time-step
"""
import argparse

import torch

import waves as w
from one_step import NAMES, SPEED, compare, last
from receipt import Run, metric


def growth(five):
    """How much the five numbers multiply each possible ripple per use. Above 1, that ripple explodes."""
    humps = torch.arange(1, w.CELLS // 2 + 1)
    angle = 2 * torch.pi * humps[:, None] / w.CELLS * torch.tensor([2.0, 1, 0, -1, -2])
    size = torch.complex((five * torch.cos(angle)).sum(1), -(five * torch.sin(angle)).sum(1)).abs()
    return size.max().item(), humps[size.argmax()].item()


def text(error):
    return f"{100 * error:.1f}%" if error < 100 else "exploded"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--jumps", type=int, nargs="+", default=[1, 5, 20, 80])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    folder = w.new_folder(args.output)
    torch.set_num_threads(args.threads)
    run, metrics = Run(args.seeds), []
    split, truth_seed = ("test", 2000) if args.final_test else ("validation", 1000)
    for jump in args.jumps:
        results, five = compare(jump, args.seeds, args.updates, args.steps, truth_seed)
        calls = args.steps // jump
        print(f"\n{calls} predictions of {jump} steps; the wave moves {jump * SPEED:g} cells in each ({split})")
        for key in ("five", "state", "change"):
            one, error = last(results[key], "state_error"), last(results[key], "error")
            print(f"  {NAMES[key]:37}one prediction {100 * one:6.2f}%   whole run {text(error)}")
            metrics += [metric(f"{key}_{jump}_one", f"{NAMES[key]}: one prediction", 100 * one, f"jumps of {jump}", "%", 2, detail=True),
                        metric(f"{key}_{jump}", f"{NAMES[key]}: whole run", text(error), f"{calls} jumps of {jump}")]
        most, humps = growth(five)
        print(f"  the five numbers multiply a ripple of {humps} humps by {most:.3f} each time")
        metrics.append(metric(f"growth_{jump}", f"Five numbers: strongest growth of any ripple per use ({humps} humps)", most, f"jumps of {jump}", digits=3, detail=True))
    print("\nWrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
