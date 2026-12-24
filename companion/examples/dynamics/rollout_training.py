"""Does training on long runs fix long runs? Hide the wave's speed from the network and see.

    python examples/dynamics/rollout_training.py --output runs/rollout-training

Every wave has its own speed. Four networks get the same number of updates, model calls, waves and
targets. They differ in what they are fed while training (the truth, or their own predictions) and
in whether they are told the speed.
"""
import argparse
import json
import statistics

import torch

import waves as w
from receipt import Run, metric

PASSES = 16  # model calls in one training example


def speeds(count, rng, low=0.5, high=1.5):
    return low + (high - low) * torch.rand(count, generator=rng)


def fit(seed, updates, told, own, low=0.5, high=1.5, both_ways=False):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)

    def make_batch():
        speed = speeds(32, rng, low, high)
        if both_ways:
            speed = speed * torch.where(torch.rand(32, generator=rng) < 0.5, -1.0, 1.0)
        return w.waves(32, PASSES, speed, rng), speed

    model = w.Net("change", told, scale=0.4)
    w.train(model, make_batch, own, updates)
    return model


def free_run(model, steps, seed, low=0.5, high=1.5):
    rng = torch.Generator().manual_seed(seed)
    speed = speeds(200, rng, low, high)
    truth = w.waves(200, steps, speed, rng)
    with torch.no_grad():
        guess = w.roll(lambda wave: model(wave, speed), truth[:, 0], steps)
    return {k: v.tolist() for k, v in w.scores(guess, truth[:, 1:]).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    folder = w.new_folder(args.output)
    torch.set_num_threads(args.threads)
    run = Run(args.seeds)
    split, seed = ("test", 2000) if args.final_test else ("validation", 1000)

    arms = {"truth": ("Trained on true inputs, speed hidden", False, False), "own": ("Trained on its own predictions, speed hidden", False, True),
            "truth_told": ("Trained on true inputs, told the speed", True, False), "own_told": ("Trained on its own predictions, told the speed", True, True)}
    print(f"{split} waves, {len(args.seeds)} seeds, {args.updates} updates of {PASSES} model calls each\n")
    print(f"{'after ' + str(args.steps) + ' steps on its own output':58}error  energy  direction   (a flat line scores 1, 0, 0)")
    metrics, curve = [metric("flat_error", "A flat line: error", 1.0, split, digits=2, detail=True)], {}
    for key, (name, told, own) in arms.items():
        results = [free_run(fit(s, args.updates, told, own), args.steps, seed) for s in args.seeds]
        for r, s in zip(results, args.seeds):
            print(f"  seed {s}: {name:48}{r['error'][-1]:.3f}  {r['energy'][-1]:.3f}   {r['direction'][-1]:.3f}")
        for part, digits in (("error", 2), ("energy", 2), ("direction", 2)):
            metrics.append(metric(f"{key}_{part}", f"{name}: {part}", statistics.mean(r[part][-1] for r in results), split, digits=digits))
            values = [r[part][-1] for r in results]
            metrics.append(metric(f"{key}_{part}_range", f"{name}: {part}, smallest to largest seed", f"{min(values):.2f} to {max(values):.2f}", split, detail=True))
        curve[name] = [[i + 1, statistics.mean(r["energy"][i] for r in results)] for i in range(args.steps)]
    (folder / "curve.json").write_text(json.dumps(curve))
    print("\nWrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
