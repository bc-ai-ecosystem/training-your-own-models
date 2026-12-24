"""Overfit one batch before anything else, then see which bugs that check catches.

    python examples/foundations/one_batch_check.py --out runs/one-batch

Each variant trains twice: on the same 32 examples over and over, then normally on 600.
A healthy loop drives the first loss to almost zero. CPU only, a few seconds.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402
from spirals import CLASSES, make_spirals, network, score  # noqa: E402

VARIANTS = {
    "healthy": "Nothing wrong",
    "double_softmax": "Softmax applied before a loss that applies it again",
    "never_cleared": "Gradients never cleared between updates",
    "last_layer_only": "Optimizer given only the last layer",
    "shuffled_labels": "Labels paired with the wrong inputs",
}


def train(x, y, variant, steps, batch, lr, seed):
    """batch=None means: use every row of x at every update."""
    model = network(seed)
    parameters = model[-1].parameters() if variant == "last_layer_only" else model.parameters()
    opt = torch.optim.AdamW(parameters, lr=lr)
    order = torch.Generator().manual_seed(seed)
    if variant == "shuffled_labels":
        y = y[torch.randperm(len(y), generator=order)]
    curve = []
    for step in range(steps):
        rows = torch.arange(len(x)) if batch is None else torch.randint(len(x), (batch,), generator=order)
        output = model(x[rows])
        if variant == "double_softmax":
            output = output.softmax(dim=1)  # cross_entropy expects raw scores and will do this itself
        loss = F.cross_entropy(output, y[rows])
        if variant != "never_cleared":
            opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 5 == 0 or step == steps - 1:
            curve.append([step, loss.item()])
    return model, curve


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/one-batch"))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--learning-rate", type=float, default=0.01)
    p.add_argument("--seeds", type=int, default=10)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    torch.set_num_threads(1)
    run = Run(seeds=range(args.seeds))
    x, y = make_spirals(600, seed=1)
    vx, vy = make_spirals(600, seed=2)
    args.out.mkdir(parents=True)

    print(f"Uniform guessing over {CLASSES} classes costs ln({CLASSES}) = {math.log(CLASSES):.3f}.")
    print(f"With softmax applied twice the loss cannot go below ln(1 + {CLASSES - 1}/e) = {math.log(1 + (CLASSES - 1) / math.e):.3f}.\n")
    metrics, curves = [], []
    for name, label in VARIANTS.items():
        final, accuracy = [], []
        for seed in range(args.seeds):
            _, curve = train(x[:32], y[:32], name, args.steps, None, args.learning_rate, seed)
            model, _ = train(x, y, name, args.steps, 64, args.learning_rate, seed)
            final.append(curve[-1][1])
            accuracy.append(score(model, vx, vy)["accuracy"])
            if seed == 0:
                curves.append({"name": label, "points": curve})
        loss, acc = sum(final) / len(final), sum(accuracy) / len(accuracy)
        print(f"{label:<52} one-batch loss {loss:.4f}   then, on all data, validation accuracy {acc:.3f}", flush=True)
        metrics += [metric(f"{name}_loss", f"{label}: loss on one repeated batch", loss, "train", digits=4),
                    metric(f"{name}_acc", f"{label}: accuracy after normal training", acc, "validation")]
    metrics.append(metric("floor", "Lowest loss possible with softmax applied twice", math.log(1 + (CLASSES - 1) / math.e), detail=True))
    (args.out / "curve.json").write_text(json.dumps({"title": "Loss on one repeated batch of 32", "x_label": "update",
                                                     "y_label": "training loss", "y_log": True, "series": curves}) + "\n")
    run.save(args.out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
