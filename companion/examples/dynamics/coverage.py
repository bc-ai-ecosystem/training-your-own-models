"""What does more varied data buy? Same budget, two training sets, three kinds of test wave.

    python examples/dynamics/coverage.py --output runs/coverage
"""
import argparse
import statistics

import torch

import waves as w
from receipt import Run, metric
from rollout_training import fit, free_run

TESTS = {"right": ("moving right at 0.5 to 1.5 cells a step", 0.5, 1.5), "left": ("moving left at 0.5 to 1.5 cells a step", -1.5, -0.5),
         "fast": ("moving right at 1.5 to 2 cells a step", 1.5, 2.0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    folder = w.new_folder(args.output)
    torch.set_num_threads(args.threads)
    run, metrics = Run(args.seeds), []
    split, seed = ("test", 2000) if args.final_test else ("validation", 1000)
    print(f"Error after {args.steps} steps alone on {split} waves (a flat line scores 1)\n")
    for key, name, both in (("narrow", "Trained on right-moving waves only", False), ("varied", "Trained on both directions", True)):
        models = [fit(s, args.updates, told=True, own=False, both_ways=both) for s in args.seeds]
        for test, (label, low, high) in TESTS.items():
            errors = [free_run(m, args.steps, seed, low, high)["error"][-1] for m in models]
            print(f"  {name:36}{label:42}{statistics.mean(errors):.2f}   seeds " + " ".join(f"{e:.2f}" for e in errors))
            metrics += [metric(f"{key}_{test}", name, statistics.mean(errors), label, digits=2),
                        metric(f"{key}_{test}_range", f"{name}, smallest to largest seed", f"{min(errors):.2f} to {max(errors):.2f}", label, detail=True)]
    print("\nWrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
