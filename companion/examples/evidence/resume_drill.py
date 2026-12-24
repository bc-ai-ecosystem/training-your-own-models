"""Interrupt a run, resume it, and ask two questions: does it carry on, and is it the same run?

    python examples/evidence/resume_drill.py --out runs/resume-drill

One run goes straight through. The others stop half way, and a new Python process picks each up from
a checkpoint file that leaves something out. All of them "resume successfully". CPU, about 20 seconds.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

LEFT_OUT = {"nothing": (), "random state": ("random", "order"), "optimizer": ("optimizer",),
            "everything but the weights": ("optimizer", "random", "order", "step")}


def data(n, seed):
    x = torch.randn(n, 8, generator=torch.Generator().manual_seed(seed))
    return x, (x[:, 0] * x[:, 1] + x[:, 2] > 0).long()


def build(steps):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(32, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    return {"model": model, "optimizer": opt, "step": 0, "steps": steps, "order": torch.Generator().manual_seed(1)}


def save(run, path, leave_out=()):
    """Write beside the target and rename, so a crash while saving cannot destroy the last good file."""
    state = {"model": run["model"].state_dict(), "optimizer": run["optimizer"].state_dict(), "step": run["step"],
             "order": run["order"].get_state(), "random": torch.get_rng_state()}
    partial = path.with_suffix(".partial")
    torch.save({k: v for k, v in state.items() if k not in leave_out}, partial)
    partial.replace(path)


def load(run, path):
    state = torch.load(path, weights_only=True)
    run["model"].load_state_dict(state["model"])
    if "optimizer" in state:
        run["optimizer"].load_state_dict(state["optimizer"])
    if "order" in state:
        run["order"].set_state(state["order"])
        torch.set_rng_state(state["random"])
    run["step"] = state.get("step", 0)


def advance(run, until):
    x, y = data(512, 2)
    run["model"].train()
    while run["step"] < until:
        for group in run["optimizer"].param_groups:  # the schedule needs to know which update this is
            group["lr"] = 3e-3 * (1 - run["step"] / run["steps"])
        pick = torch.randint(len(x), (32,), generator=run["order"])
        loss = F.cross_entropy(run["model"](x[pick]), y[pick])
        run["optimizer"].zero_grad()
        loss.backward()
        run["optimizer"].step()
        run["step"] += 1


@torch.no_grad()
def validate(run):
    x, y = data(2000, 3)
    run["model"].eval()
    return float(F.cross_entropy(run["model"](x), y))


def distance(path_a, path_b):
    """Largest difference between any two matching weights."""
    a, b = (torch.load(p, weights_only=True)["model"] for p in (path_a, path_b))
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/resume-drill"))
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--resume", type=Path, help="continue this checkpoint to the end, write it to --out, and exit")
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output")
    torch.set_num_threads(1)
    run = build(args.steps)
    if args.resume:
        load(run, args.resume)
        advance(run, args.steps)
        save(run, args.out)
        print(validate(run))
        return

    key = lambda name: name.split()[0]
    record = Run(seeds=[0])
    args.out.mkdir(parents=True)
    advance(run, args.steps // 2)
    for name, leave_out in LEFT_OUT.items():
        save(run, args.out / f"half-without-{key(name)}.pt", leave_out)
    advance(run, args.steps)
    straight = args.out / "straight.pt"
    save(run, straight)
    losses, gaps = {"straight": validate(run)}, {}
    print(f"{'straight through':<54} validation loss {losses['straight']:.6f}")
    for name in LEFT_OUT:
        half, end = args.out / f"half-without-{key(name)}.pt", args.out / f"resumed-without-{key(name)}.pt"
        done = subprocess.run([sys.executable, __file__, "--resume", half, "--steps", str(args.steps), "--out", end],
                              capture_output=True, text=True, check=True)
        losses[name], gaps[name] = float(done.stdout), distance(straight, end)
        same = "same weights, bit for bit" if gaps[name] == 0 else f"largest weight difference {gaps[name]:.4f}"
        print(f"resumed, checkpoint left out {name:<26} validation loss {losses[name]:.6f}   {same}")
    record.save(args.out / "receipt.json", [metric("loss_straight", "Never interrupted: loss", losses["straight"], "validation", digits=4)]
                + [metric(f"loss_{key(n)}", f"Left out {n}: loss", losses[n], "validation", digits=4) for n in LEFT_OUT]
                + [metric(f"gap_{key(n)}", f"Left out {n}: largest weight difference", gaps[n], "against the uninterrupted run", digits=4) for n in LEFT_OUT])


if __name__ == "__main__":
    main()
