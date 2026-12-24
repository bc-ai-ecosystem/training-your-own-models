"""Learn to turn noise into data, in two dimensions, where you can see every step.

    python diffusion_2d.py learn    --out runs/learn       # one model: denoising, steps, guidance
    python diffusion_2d.py contract --out runs/contract    # what happens when the parts disagree

Runs on a CPU. The five parts of the contract are DATA, TARGET, LOSS, SCHEDULE (the path) and SAMPLER.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric
from svg_points import COLORS, panels

T_MAX = 0.98  # start just short of pure noise: at t = 1 nothing of the original is left to divide by
TARGETS = ("noise", "data", "velocity")
NO_LABEL = 2


# ---- DATA: two interleaved half circles. The label says which one a point came from. ----
def arcs(angle, label):
    x = torch.where(label == 0, angle.cos(), 1 - angle.cos())
    y = torch.where(label == 0, angle.sin(), 0.5 - angle.sin())
    return (torch.stack([x, y], 1) - torch.tensor([0.5, 0.25])) / 0.7


def moons(n, seed):
    rng = torch.Generator().manual_seed(seed)
    label = torch.arange(n) % 2
    points = arcs(torch.rand(n, generator=rng) * math.pi, label)
    return points + 0.08 * torch.randn(n, 2, generator=rng), label


# ---- SCHEDULE: how much of the original (a) and of the noise (s) is in the mix at time t. ----
def path(kind, t):
    """Return a, s and their rates of change. t = 0 is clean data, t = 1 is noise."""
    if kind == "line":
        return 1 - t, t, -torch.ones_like(t), torch.ones_like(t)
    if kind == "cosine":
        half = math.pi / 2
        return (half * t).cos(), (half * t).sin(), -half * (half * t).sin(), half * (half * t).cos()
    raise ValueError(kind)


def mix(kind, data, noise, t):
    a, s, _, _ = path(kind, t)
    return a * data + s * noise


# ---- TARGET: three ways to write down the same information. ----
def make_target(name, kind, data, noise, t):
    _, _, da, ds = path(kind, t)
    return {"noise": noise, "data": data, "velocity": da * data + ds * noise}[name]


def read_prediction(name, kind, prediction, x, t):
    """Turn a prediction back into (data, noise). It must be read as what it was trained to be."""
    a, s, da, ds = path(kind, t)
    if name == "noise":
        return (x - s * prediction) / a, prediction
    if name == "data":
        return prediction, (x - a * prediction) / s
    scale = a * ds - s * da
    return (ds * x - s * prediction) / scale, (a * prediction - da * x) / scale


# ---- MODEL and LOSS ----
class Net(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.label = nn.Embedding(3, 16)
        self.body = nn.Sequential(nn.Linear(2 + 16 + 16, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, x, t, label):
        angles = t * 2.0 ** torch.arange(-1, 7) * math.pi / 2
        return self.body(torch.cat([x, angles.sin(), angles.cos(), self.label(label)], 1))


def train(points, labels, kind, target, steps, seed, batch=512):
    torch.manual_seed(seed)
    net, losses = Net(), []
    optimizer = torch.optim.Adam(net.parameters(), lr=2e-3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        pick = torch.randint(len(points), (batch,))
        data, noise, t = points[pick], torch.randn(batch, 2), torch.rand(batch, 1) * T_MAX
        label = torch.where(torch.rand(batch) < 0.1, NO_LABEL, labels[pick])  # sometimes hide the label
        guess = net(mix(kind, data, noise, t), t, label)
        loss = (guess - make_target(target, kind, data, noise, t)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        decay.step()
        losses.append(loss.item())
    return net.eval().requires_grad_(False), losses


def best_guess(points, kind, x, t):
    """The best possible answer: an average of the originals, weighted by how well each explains x."""
    a, s, _, _ = path(kind, t)
    weight = (-(x[:, None] - a[:, None] * points).square().sum(2) / (2 * s ** 2)).softmax(1)
    return weight @ points


# ---- SAMPLER: guess, take a small step toward the guess, guess again. ----
def generate(net, kind, target, n, steps, seed, label=None, guidance=1.0, keep=()):
    """label=None asks for the two moons in turn."""
    rng = torch.Generator().manual_seed(seed)
    x, kept = torch.randn(n, 2, generator=rng), {}
    labels, none = torch.arange(n) % 2 if label is None else torch.full((n,), label), torch.full((n,), NO_LABEL)
    times = torch.linspace(T_MAX, 0, steps + 1)
    for i in range(steps):
        t, t_next = times[i].expand(n, 1), times[i + 1].expand(n, 1)
        if i in keep:
            kept[i] = x
        prediction = net(x, t, labels)
        if guidance != 1:
            plain = net(x, t, none)
            prediction = plain + guidance * (prediction - plain)
        data, noise = read_prediction(target, kind, prediction, x, t)
        x = mix(kind, data, noise, t_next)  # the same recipe as training, at a lower noise level
    return (x, kept) if keep else x


# ---- MEASURING a set of points ----
def distance_to_moons(x):
    angle = torch.linspace(0, math.pi, 400).repeat(2)
    label = torch.arange(2).repeat_interleave(400)
    each = torch.cdist(x, arcs(angle, label))
    return each[:, :400].amin(1), each[:, 400:].amin(1)


def off_moons(x):
    """Percent of points further from both arcs than real points ever stray."""
    return 100 * (torch.minimum(*distance_to_moons(x)).nan_to_num(1e9) > 0.32).float().mean().item()


def energy_distance(x, y):
    """Zero when two sets have the same distribution. It compares distances between and within the sets."""
    return (2 * torch.cdist(x, y).mean() - torch.cdist(x, x).mean() - torch.cdist(y, y).mean()).item()


def dots(x, n=350):
    return x[:n].tolist()


def learn(args, run):
    points, labels = moons(4000, 1)
    held_out, _ = moons(2000, 2)
    kind, target = args.path, args.target
    net, losses = train(points, labels, kind, target, args.steps, args.seed)
    print(f"trained {sum(p.numel() for p in net.parameters()):,} parameters, loss {sum(losses[-200:]) / 200:.4f}")
    rows = []

    print("\nNoise level: error of the network's guess at the original, and of the best possible guess")
    rng = torch.Generator().manual_seed(3)
    for level in (0.1, 0.3, 0.5, 0.7, 0.9):
        t = torch.full((2000, 1), level)
        x = mix(kind, held_out, torch.randn(2000, 2, generator=rng), t)
        guess, _ = read_prediction(target, kind, net(x, t, torch.full((2000,), NO_LABEL)), x, t)
        best = best_guess(points, kind, x, t)
        errors = [(g - held_out).square().sum(1).mean().sqrt().item() for g in (guess, best)]
        print(f"  t={level}  network {errors[0]:.3f}  best {errors[1]:.3f}")
        rows += [metric(f"net_error_{level}", f"Network error at t={level}", errors[0], "held out", digits=3, detail=True),
                 metric(f"best_error_{level}", f"Best possible error at t={level}", errors[1], "held out", digits=3, detail=True)]

    fresh, _ = moons(2000, 4)
    blob = held_out.mean(0) + torch.randn(2000, 2, generator=rng) @ torch.linalg.cholesky(held_out.T.cov()).T
    real = (energy_distance(fresh, held_out), off_moons(fresh))
    print(f"\nreal points            distance {real[0]:.4f}  off the moons {real[1]:.1f}%")
    print(f"one Gaussian blob      distance {energy_distance(blob, held_out):.4f}  off the moons {off_moons(blob):.1f}%")
    rows += [metric("real_distance", "Real points: distance to held-out points", real[0], "fresh", digits=4),
             metric("real_off", "Real points off the moons", real[1], "fresh", "%", 1),
             metric("blob_distance", "Gaussian blob: distance to held-out points", energy_distance(blob, held_out), "generated", digits=4),
             metric("blob_off", "Gaussian blob off the moons", off_moons(blob), "generated", "%", 1)]
    curve = []
    for steps in (1, 2, 4, 8, 16, 32, 64, 128):
        x = generate(net, kind, target, 2000, steps, 5)
        found = energy_distance(x, held_out), off_moons(x), x.std(0).mean().item()
        curve.append([steps, round(found[1], 3)])
        print(f"{steps:4d} sampling steps    distance {found[0]:.4f}  off the moons {found[1]:.1f}%  spread {found[2]:.2f}")
        shown = steps in (1, 8, 64)
        rows += [metric(f"distance_{steps}", f"{steps} sampling steps: distance", found[0], "generated", digits=4, detail=not shown),
                 metric(f"off_{steps}", f"{steps} sampling steps: off the moons", found[1], "generated", "%", 1, detail=not shown),
                 metric(f"spread_{steps}", f"{steps} sampling steps: spread", found[2], "generated", digits=2, detail=True)]

    x = generate(net, kind, target, 2000, 64, 5, label=NO_LABEL)
    print(f"  64 steps, no label  distance {energy_distance(x, held_out):.4f}  off the moons {off_moons(x):.1f}%")
    rows.append(metric("off_no_label", "64 sampling steps, no label given: off the moons", off_moons(x), "generated", "%", 1))

    print("\nGuidance toward the upper moon")
    guided = []
    for g in (1.0, 2.0, 4.0, 8.0):
        x = generate(net, kind, target, 2000, 64, 6, label=0, guidance=g)
        upper, lower = distance_to_moons(x)
        found = 100 * ((upper < lower).float().mean().item()), off_moons(x), x.std(0).mean().item()
        guided.append((f"guidance {g:g}", [(dots(points[labels == 0]), COLORS[2]), (dots(x), COLORS[0])]))
        print(f"  {g:g}: nearer the upper moon {found[0]:.1f}%  off the moons {found[1]:.1f}%  spread {found[2]:.2f}")
        rows += [metric(f"guided_right_{g:g}", f"Guidance {g:g}: nearer the asked-for moon", found[0], "generated", "%", 1, detail=True),
                 metric(f"guided_off_{g:g}", f"Guidance {g:g}: off the moons", found[1], "generated", "%", 1, detail=True),
                 metric(f"guided_spread_{g:g}", f"Guidance {g:g}: spread", found[2], "generated", digits=2, detail=True)]

    # The best guess, used in the same sampler, can only ever give back training points.
    def exact(x, t, label):
        return best_guess(points, kind, x, t)
    copies = torch.cdist(generate(exact, kind, "data", 500, 200, 7), points).amin(1)
    own = torch.cdist(generate(net, kind, target, 500, 200, 7), points).amin(1)
    close = torch.cdist(fresh[:500], points).amin(1)
    print(f"\nmedian distance to the nearest training point: exact averages {copies.median():.4f}, "
          f"network {own.median():.4f}, real points {close.median():.4f}")
    rows += [metric("copy_exact", "Exact averages: distance to nearest training point", copies.median().item(), "generated", digits=4),
             metric("copy_net", "Network: distance to nearest training point", own.median().item(), "generated", digits=4),
             metric("copy_real", "Real points: distance to nearest training point", close.median().item(), "fresh", digits=4)]

    # Figures
    shown = (0, 16, 32, 48, 56)
    final, kept = generate(net, kind, target, 350, 64, 8, keep=shown)
    noise = torch.randn(350, 2, generator=rng)
    forward = [(f"t = {t:.2f}", [(dots(mix(kind, points[:350], noise, torch.tensor(t))), COLORS[2])]) for t in (0, .12, .25, .49, .74, .98)]
    backward = [("start: noise" if i == 0 else f"after {i} steps", [(dots(kept[i]), COLORS[0])]) for i in shown] + [("after 64 steps", [(dots(final), COLORS[0])])]
    panels(args.out / "noise-and-back.svg", [forward, backward], title="Adding noise to two moons, and generating them back")
    single = [(f"{n} step{'s' * (n > 1)}", [(dots(points), COLORS[2]), (dots(generate(net, kind, target, 350, n, 8)), COLORS[1])]) for n in (1, 2, 4, 8, 64)]
    panels(args.out / "sampling-steps.svg", [single], title="Samples from the same model with 1, 2, 4, 8 and 64 steps")
    panels(args.out / "guidance.svg", [guided], limit=3.2, title="Samples with guidance 1, 2, 4 and 8")
    (args.out / "curve.json").write_text(json.dumps({"title": "More steps, fewer stray points", "x_label": "sampling steps",
        "y_label": "samples off the moons (%)", "x_log": True, "series": [{"name": "one model", "points": curve}]}, indent=1))
    return rows


def contract(args, run):
    points, labels = moons(4000, 1)
    held_out, fresh = moons(2000, 2)[0], moons(2000, 4)[0]
    trained_on, other = args.path, "line" if args.path == "cosine" else "cosine"
    rows, grid = [metric("real_distance", "Real points: distance to held-out points", energy_distance(fresh, held_out), "fresh", digits=4)], []
    split = f"mean of {len(run.seeds)} seeds"
    for target in TARGETS:
        nets, losses = zip(*(train(points, labels, trained_on, target, args.steps, seed) for seed in run.seeds))
        loss = sum(sum(l[-200:]) / 200 for l in losses) / len(losses)
        print(f"\ntrained on {target}: loss {loss:.3f}")
        rows.append(metric(f"loss_{target}", f"Final training loss, trained on {target}", loss, "train", digits=3, detail=True))
        pictures = []
        for read_as, kind in [(r, trained_on) for r in TARGETS] + [(target, other)]:
            key, name = (f"{target}_as_{read_as}", f"read as {read_as}") if kind == trained_on else (f"{target}_other_schedule", f"sampled on the {other} schedule")
            samples = [generate(net, kind, read_as, 2000, 64, 5) for net in nets]
            far = [energy_distance(x, held_out) for x in samples]
            off = [off_moons(x) for x in samples]
            print(f"  {name:32s} distance " + " ".join(f"{v:9.4f}" for v in far) + "   off the moons " + " ".join(f"{v:5.1f}%" for v in off))
            right = kind == trained_on and read_as == target
            pictures.append((f"{target}, {'other schedule' if kind == other else 'read as ' + read_as}", [(dots(samples[0].nan_to_num(99)), COLORS[not right])]))
            rows += [metric(key, f"Trained on {target}, {name}: distance", sum(far) / len(far), split, digits=4),
                     metric(key + "_worst", f"Trained on {target}, {name}: distance, worst seed", max(far), "generated", digits=4, detail=True),
                     metric(key + "_best", f"Trained on {target}, {name}: distance, best seed", min(far), "generated", digits=4, detail=True),
                     metric(key + "_off", f"Trained on {target}, {name}: off the moons", sum(off) / len(off), split, "%", 1, detail=True)]
        grid.append(pictures)
    panels(args.out / "contract.svg", grid, title="Three training targets, each sampled three ways and on another schedule")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("learn", "contract"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--path", choices=("line", "cosine"), default="line", help="the noise schedule")
    parser.add_argument("--target", choices=TARGETS, default="velocity", help="what the network predicts (learn only)")
    parser.add_argument("--steps", type=int, default=3000, help="optimizer updates")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists; choose a new folder")
    args.out.mkdir(parents=True)
    torch.set_num_threads(2)  # more threads do not help a network this small
    run = Run(seeds=[args.seed] if args.command == "learn" else [args.seed, args.seed + 1, args.seed + 2])
    rows = {"learn": learn, "contract": contract}[args.command](args, run)
    run.save(args.out / "receipt.json", rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
