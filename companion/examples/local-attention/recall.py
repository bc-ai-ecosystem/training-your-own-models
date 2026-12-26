"""Can the last position read a marked byte?"""
import argparse
import sys
from pathlib import Path
from statistics import mean

import torch
from torch.nn.functional import cross_entropy

here = Path(__file__).resolve().parents[1]
sys.path.extend([str(here / "tiny-transformer"), str(here / "shared")])
from model import ByteTransformer, Config
from receipt import Run, metric


def mask(window):
    pos = torch.arange(32)
    distance = pos[:, None] - pos
    return ((distance >= 0) & (distance < window))[None, None]


def batch(n, rng, distance=None):
    rows = torch.randint(65, 91, (n, 32), generator=rng)
    labels = torch.arange(n) % 2
    gaps = torch.where(torch.rand(n, generator=rng) < .5, 4, 24) if distance is None else distance
    rows[torch.arange(n), 31-gaps] = labels + 48
    rows[:, -1] = 63
    return rows, labels+48


def trial(seed, window):
    torch.manual_seed(seed)
    model = ByteTransformer(Config(context=32, layers=1, width=32, dropout=0))
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    allowed = mask(window)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(120):
        x, y = batch(32, rng)
        opt.zero_grad()
        cross_entropy(model(x, allowed)[:, -1], y).backward()
        opt.step()
    with torch.no_grad():
        scores = []
        for distance in (4, 24):
            x, y = batch(256, torch.Generator().manual_seed(99), distance)
            logits = model(x, allowed)[:, -1]
            scores.extend([(logits.argmax(1) == y).float().mean().item(),
                           cross_entropy(logits, y).item()])
        return scores


def main(out):
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    run = Run([1, 2, 3])
    metrics = []
    for window in (8, 32):
        results = [trial(seed, window) for seed in run.seeds]
        print(window, results)
        for key, value in zip(("near", "near-loss", "far", "far-loss"), map(mean, zip(*results))):
            metrics.append(metric(key+str(window), f"Window {window} {key}", value,
                                  "validation", digits=3))
    run.save(out / "receipt.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/recall"))
    main(parser.parse_args().out)
