"""Give the XOR labels that defeated the first model to a small network, many times over.

    python examples/foundations/xor_network.py --out runs/xor
    python examples/foundations/xor_network.py --out runs/xor-quick --seeds 5 --steps 1000

Same 200 training examples and 100 validation examples as examples/first-model. Every setting
is repeated from several random starts, because one lucky start proves little. CPU only.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import median

import torch
from torch import nn

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXAMPLES / "shared"), str(EXAMPLES / "first-model")]
from receipt import Run, metric  # noqa: E402
from train import make_data  # noqa: E402


def tensors(split):
    rows = make_data(split, "xor")
    return torch.tensor([x for x, _ in rows]), torch.tensor([[float(y)] for _, y in rows])


def network(hidden, activation=nn.ReLU):
    """[batch, 2] -> [batch, hidden] -> [batch, 1]. One raw score per example."""
    layers = [nn.Linear(2, hidden)] + ([activation()] if activation else []) + [nn.Linear(hidden, 1)]
    return nn.Sequential(*layers)


def same_start(model, value):
    """Give every weight the same value, so that no two hidden units differ."""
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(value)
    return model


def with_product(x):
    """A hand-made third feature: x1 times x2, which is negative exactly when the signs differ."""
    return torch.cat([x, x[:, :1] * x[:, 1:]], dim=1)


def fit(model, x, y, steps, lr):
    """The first model's loop, with PyTorch doing the backward pass."""
    loss_fn = nn.BCEWithLogitsLoss()  # sigmoid and binary cross-entropy in one stable step
    curve = []
    for step in range(steps):
        loss = loss_fn(model(x), y)
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter -= lr * parameter.grad
        if step % 20 == 0:
            curve.append([step, loss.item()])
    return curve


def accuracy(model, x, y):
    with torch.no_grad():
        return ((model(x) > 0) == (y > 0.5)).float().mean().item()


SETTINGS = {
    "line": ("Straight line, 3 parameters", lambda: nn.Linear(2, 1), None),
    "product": ("Straight line given x1*x2 as a third input", lambda: nn.Linear(3, 1), with_product),
    "no_relu": ("8 hidden units, no nonlinearity", lambda: network(8, None), None),
    "zeros": ("8 hidden units, every weight starts at 0", lambda: same_start(network(8), 0.0), None),
    "same": ("8 hidden units, every weight starts at 0.5", lambda: same_start(network(8), 0.5), None),
    "relu_2": ("2 hidden units, random start", lambda: network(2), None),
    "relu_4": ("4 hidden units, random start", lambda: network(4), None),
    "relu_8": ("8 hidden units, random start", lambda: network(8), None),
    "relu_16": ("16 hidden units, random start", lambda: network(16), None),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/xor"))
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--learning-rate", type=float, default=0.5)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    torch.set_num_threads(1)  # these tensors are too small to share out
    run = Run(seeds=range(args.seeds))
    (x, y), (vx, vy) = tensors("train"), tensors("validation")
    args.out.mkdir(parents=True)

    metrics, results, curves = [], {}, []
    for key, (label, build, transform) in SETTINGS.items():
        scores = []
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model = build()
            change = transform or (lambda t: t)
            curve = fit(model, change(x), y, args.steps, args.learning_rate)
            scores.append(accuracy(model, change(vx), vy))
            if seed == 0:
                curves.append({"name": label, "points": curve})
                torch.save(model.state_dict(), args.out / f"{key}.pt")
        solved = sum(s >= 0.95 for s in scores)
        results[key] = {"label": label, "validation_accuracy": scores, "solved": solved}
        print(f"{label:<44} median accuracy {median(scores):.3f}  worst {min(scores):.3f}  solved {solved}/{args.seeds}", flush=True)
        metrics += [metric(f"{key}_median", f"{label}: median accuracy", median(scores), "validation"),
                    metric(f"{key}_worst", f"{label}: worst start", min(scores), "validation", detail=True),
                    metric(f"{key}_solved", f"{label}: starts reaching 95%", solved, "validation", unit=f"of {args.seeds}")]
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    (args.out / "curve.json").write_text(json.dumps({"title": "XOR training loss, first random start", "x_label": "update",
                                                     "y_label": "training loss", "series": curves}) + "\n")
    run.save(args.out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
