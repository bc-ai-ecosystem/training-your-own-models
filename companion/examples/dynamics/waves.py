"""A wave travelling round a ring of cells, a small network that imitates it, and honest scores.

The true motion is known exactly: every hump moves `speed` cells per step and fades a little,
short humps faster than long ones. So every error here belongs to the model.
"""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))

CELLS = 32
FADE = 0.0005  # share of its height that a one-hump wave loses in one step; k humps lose k*k times that


def waves(count, steps, speed, rng, humps=(1, 2, 3)):
    """Exact waves: a tensor [count, steps + 1, CELLS]. `speed` is one number or one per wave."""
    speed = torch.as_tensor(speed, dtype=torch.float32).expand(count)
    k = torch.tensor(humps, dtype=torch.float32)
    height = torch.randn(count, len(humps), generator=rng)
    phase = 2 * torch.pi * torch.rand(count, len(humps), generator=rng)
    height = height / height.square().sum(1, keepdim=True).sqrt() * 2**0.5  # root-mean-square 1 at the start
    t = torch.arange(steps + 1, dtype=torch.float32)
    x = torch.arange(CELLS, dtype=torch.float32)
    angle = 2 * torch.pi * k[None, None, :, None] / CELLS * (x[None, None, None, :] - speed[:, None, None, None] * t[None, :, None, None])
    fade = torch.exp(-FADE * k**2 * t[:, None])
    return (height[:, None, :, None] * fade[None, :, :, None] * torch.cos(angle + phase[:, None, :, None])).sum(2)


class Net(nn.Module):
    """Three small convolutions on the ring: the wave now -> the wave one step later.

    predict="state" outputs the next wave itself. predict="change" outputs only the difference,
    in units of `scale`, and adds it to the wave now. told=True also shows the network the speed.
    """

    def __init__(self, predict="change", told=False, scale=1.0, width=24):
        super().__init__()
        self.predict, self.told, self.scale = predict, told, scale
        ring = dict(kernel_size=5, padding=2, padding_mode="circular")
        self.body = nn.Sequential(nn.Conv1d(1 + told, width, **ring), nn.Tanh(), nn.Conv1d(width, width, **ring),
                                  nn.Tanh(), nn.Conv1d(width, 1, **ring))

    def forward(self, wave, speed=None):
        shown = wave[:, None]
        if self.told:
            shown = torch.cat((shown, speed[:, None, None].expand(-1, 1, CELLS)), 1)
        out = self.body(shown)[:, 0]
        return out if self.predict == "state" else wave + self.scale * out


def roll(step, wave, steps):
    """Free-running: every prediction becomes the next input. Returns [waves, steps, CELLS]."""
    seen = []
    for _ in range(steps):
        wave = step(wave)
        seen.append(wave)
    return torch.stack(seen, 1)


def train(model, make_batch, own, updates, lr=0.003):
    """`make_batch` returns (true waves [count, passes + 1, CELLS], speeds [count]).

    own=False: every input is the true wave. own=True: after the first, inputs are the model's
    own predictions. Both make `passes` model calls per update and are compared with the same targets.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, updates, lr / 30)
    losses = []
    for _ in range(updates):
        truth, speed = make_batch()
        passes = truth.shape[1] - 1
        if own:
            guess = roll(lambda wave: model(wave, speed), truth[:, 0], passes)
        else:
            guess = torch.stack([model(truth[:, i], speed) for i in range(passes)], 1)
        loss = (guess - truth[:, 1:]).square().mean() / model.scale**2
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
    return losses


def scores(guess, truth):
    """Error, energy ratio and direction along the last axis, averaged over the waves (axis 0).

    error 0 is perfect and 1 is what a flat line scores. direction is a cosine: 1 same shape and
    place, 0 unrelated. For one wave, with q = sqrt(energy): error^2 = (q - 1)^2 + 2 q (1 - direction).
    """
    g, t = guess.double(), truth.double()
    size_g, size_t = g.norm(dim=-1), t.norm(dim=-1)
    cosine = (g * t).sum(-1) / (size_g * size_t).clamp_min(1e-30)
    return {"error": ((g - t).norm(dim=-1) / size_t).mean(0), "energy": (size_g / size_t).square().mean(0),
            "direction": cosine.mean(0)}


def new_folder(path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{path} already exists. Choose a new output folder.")
    path.mkdir(parents=True)
    return path
