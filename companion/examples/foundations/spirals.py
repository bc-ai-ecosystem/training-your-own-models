"""A small problem that a real training loop can be tested on in seconds: three spiral arms.

Two input numbers, three classes, a 4,547-parameter network. Imported by learning_rate_sweep.py,
one_batch_check.py and search_budget.py.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

CLASSES = 3


def make_spirals(examples, seed, noise=0.2):
    """x: [examples, 2] float, y: [examples] class number 0, 1 or 2."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(CLASSES, (examples,), generator=g)
    radius = torch.rand(examples, generator=g)
    angle = 4 * radius + y * 2 * math.pi / CLASSES + noise * torch.randn(examples, generator=g)
    return torch.stack([radius * torch.sin(angle), radius * torch.cos(angle)], dim=1), y


def network(seed, width=64):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, CLASSES))


def rate_at(step, steps, peak, schedule, warmup=0.05):
    """The learning rate for one update. "cosine" climbs for the first 5%, then glides to zero."""
    if schedule == "constant":
        return peak
    climb = max(1, int(warmup * steps))
    if step < climb:
        return peak * (step + 1) / climb
    return peak * 0.5 * (1 + math.cos(math.pi * (step - climb) / max(1, steps - climb)))


def fit(model, x, y, lr, steps=500, batch=64, schedule="constant", optimizer="adamw", weight_decay=0.01, seed=0, every=10):
    """The whole training loop. Returns [[update, batch loss], ...]."""
    kind = {"adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}[optimizer]
    opt = kind(model.parameters(), lr=lr, weight_decay=weight_decay)
    order = torch.Generator().manual_seed(seed)
    curve = []
    model.train()
    for step in range(steps):
        rows = torch.randint(len(x), (batch,), generator=order)  # 1. a batch
        logits = model(x[rows])                                  # 2. forward: [batch, 3]
        loss = F.cross_entropy(logits, y[rows])                  # 3. one number, averaged over the batch
        opt.zero_grad()
        loss.backward()                                          # 4. a gradient for every parameter
        opt.param_groups[0]["lr"] = rate_at(step, steps, lr, schedule)
        opt.step()                                               # 5. the update
        if step % every == 0 or step == steps - 1:
            curve.append([step, loss.item()])
    return curve


@torch.no_grad()
def score(model, x, y):
    model.eval()
    logits = model(x)
    return {"loss": F.cross_entropy(logits, y).item(), "accuracy": (logits.argmax(1) == y).float().mean().item()}
