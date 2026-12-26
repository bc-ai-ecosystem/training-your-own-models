"""Predict the next byte of short, noisy strings at equal exposure."""
import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

import torch
from torch.nn.functional import cross_entropy

here = Path(__file__).resolve().parents[1]
sys.path.extend([str(here / "tiny-transformer"), str(here / "shared")])
from model import ByteTransformer, Config
from receipt import Run, metric


def sample(n, seed):
    rng = torch.Generator().manual_seed(seed)
    letters = torch.randint(65, 73, (n, 17), generator=rng)
    letters[:, 1::2] = letters[:, :-1:2]
    return letters


def loss(model, rows):
    return cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten())


def train(width, seed):
    torch.manual_seed(seed)
    model = ByteTransformer(Config(context=16, layers=1, width=width, dropout=0))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rows = sample(16, seed)
    start = time.perf_counter()
    for _ in range(150):
        opt.zero_grad()
        loss(model, rows).backward()
        opt.step()
    speed = 150 * 16 * 16 / (time.perf_counter()-start)
    with torch.no_grad():
        return (loss(model, rows).item(), loss(model, sample(256, 100)).item(),
                speed, sum(p.numel() for p in model.parameters()))


def main(out):
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    run = Run([1, 2, 3])
    metrics = []
    series = [dict(name=name, points=[]) for name in ("Training", "Validation")]
    for width in (16, 32, 64, 128):
        results = [train(width, seed) for seed in run.seeds]
        print(width, results, flush=True)
        train_loss, val_loss, rate, count = map(mean, zip(*results))
        for line, value in zip(series, (train_loss, val_loss)):
            line["points"].append([width, value])
        for key, value in zip(("train", "val", "bytes/s", "parameters"),
                              (train_loss, val_loss, rate, count)):
            metrics.append(metric(key+str(width), f"Width {width} {key}", value,
                                  digits=3 if key in ("train", "val") else 0, detail=key != "val"))
    curve = dict(title="Same strings, wider model", x_label="Width",
                 y_label="Loss in nats per byte", series=series)
    (out / "curve.json").write_text(json.dumps(curve, indent=1)+"\n")
    run.save(out / "receipt.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/widths"))
    main(parser.parse_args().out)
