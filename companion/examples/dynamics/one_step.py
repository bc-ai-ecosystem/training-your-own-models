"""Train two networks to predict one step. Score one step. Then let them run on their own output.

    python examples/dynamics/one_step.py --output runs/one-step
"""
import argparse
import json
from statistics import mean

import torch

import waves as w
from receipt import Run, metric

SPEED = 0.1  # cells per step: like a simulator, the state barely changes from one step to the next
SHIFTS = (2, 1, 0, -1, -2)
NAMES = {"stay": "Persistence (nothing changes)", "five": "Five numbers by least squares",
         "state": "Network that predicts the next wave", "change": "Network that predicts the change"}


def five_numbers(truth):
    """The classical rival: next cell = five fixed numbers times the five nearest cells, by least squares."""
    near = torch.stack([truth[:, 0].roll(s, 1) for s in SHIFTS], -1).double()
    return torch.linalg.lstsq(near.reshape(-1, 5), truth[:, 1].double().reshape(-1, 1)).solution[:, 0]


def score(step, truth):
    """One step from the true start, then a free run as long as `truth`."""
    start, new = truth[:, 0], truth[:, 1]
    with torch.no_grad():
        one, free = step(start), w.roll(step, start, truth.shape[1] - 1)
    return {"state_error": w.scores(one, new)["error"].item(),
            "change_error": ((one - new).norm(dim=1) / (new - start).norm(dim=1)).mean().item(),
            **{k: v.tolist() for k, v in w.scores(free, truth[:, 1:]).items()}}


def compare(jump, seeds, updates, steps, truth_seed):
    """Score four ways to move the wave `jump` steps per prediction. Returns {name: [scores per seed]}."""
    def sample(count, rng):
        return w.waves(count, jump, SPEED, rng)[:, ::jump]

    truth = w.waves(200, steps, SPEED, torch.Generator().manual_seed(truth_seed))[:, ::jump]
    five = five_numbers(sample(64, torch.Generator().manual_seed(500)))
    results = {"stay": [score(lambda wave: wave, truth)],
               "five": [score(lambda wave: sum(c * wave.double().roll(s, 1) for c, s in zip(five, SHIFTS)), truth)],
               "state": [], "change": []}
    for predict in ("state", "change"):
        for seed in seeds:
            torch.manual_seed(seed)
            rng = torch.Generator().manual_seed(seed)
            peek = sample(500, rng)
            scale = (peek[:, 1] - peek[:, 0]).square().mean().sqrt().item() if predict == "change" else 1.0
            model = w.Net(predict, scale=scale)
            w.train(model, lambda: (sample(64, rng), None), own=False, updates=updates)
            results[predict].append(score(model, truth))
    return results, five


def last(rows, key):
    """Average over seeds, at the end of the free run."""
    return mean(r[key][-1] if isinstance(r[key], list) else r[key] for r in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--steps", type=int, default=400, help="length of the free run")
    parser.add_argument("--final-test", action="store_true", help="score the reserved test waves instead of the validation waves")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    folder = w.new_folder(args.output)
    torch.set_num_threads(args.threads)
    run = Run(args.seeds)
    split, truth_seed = ("test", 2000) if args.final_test else ("validation", 1000)
    print(f"Training {2 * len(args.seeds)} small networks")
    results, _ = compare(1, args.seeds, args.updates, args.steps, truth_seed)

    print(f"\n{split:37}one step from the truth       after {args.steps} steps on its own output")
    print(f"{'':37}state error  change error     error   energy  direction")
    metrics = []
    for key, name in NAMES.items():
        state, change, error, energy, direction = (last(results[key], k) for k in ("state_error", "change_error", "error", "energy", "direction"))
        print(f"{name:37}{100 * state:6.2f}%      {100 * change:6.1f}%      {100 * error:7.1f}%  {energy:5.2f}  {direction:6.2f}")
        quiet = key in ("stay", "five")
        metrics += [metric(f"{key}_state", f"{name}: state error, one step", 100 * state, split, "%", 2),
                    metric(f"{key}_change", f"{name}: error of the change, one step", 100 * change, split, "%", 2 if key == "five" else 0),
                    metric(f"{key}_free", f"{name}: error after {args.steps} steps alone", 100 * error, split, "%", 1 if key == "five" else 0),
                    metric(f"{key}_energy", f"{name}: energy after {args.steps} steps, share of the truth", energy, split, digits=1, detail=quiet),
                    metric(f"{key}_direction", f"{name}: direction after {args.steps} steps", direction, split, digits=2, detail=quiet)]
        if len(results[key]) > 1:
            ends = ", ".join(f"{100 * r['error'][-1]:.0f}%" for r in results[key])
            metrics.append(metric(f"{key}_seeds", f"{name}: error after {args.steps} steps, each seed", ends, split, detail=True))
    curve = {NAMES[k]: [[i + 1, mean(r["error"][i] for r in results[k])] for i in range(args.steps)] for k in NAMES}
    (folder / "curve.json").write_text(json.dumps(curve))
    print("\nWrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
