"""Six training runs with one small mistake each, and the test that finds each mistake.

    python examples/evidence/broken_runs.py --out runs/broken-runs
    python examples/evidence/broken_runs.py --only leaked_column --out runs/one-fault

None of them crashes. For each run we print what the trainer would report, what happens on fresh
data afterwards, and the reading of one test aimed at one boundary. CPU, under a minute.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

CLASSES, COLUMNS = 4, 6
FAULTS = {
    "healthy": "nothing wrong",
    "shuffled_labels": "labels joined to the wrong rows",
    "summed_loss": "loss summed over the batch, not averaged",
    "raw_inputs_at_use": "inputs scaled in training, not at prediction",
    "leaked_column": "a column written after the answer was known",
    "layer_not_updated": "layer replaced after the optimizer was built",
    "backward_loss": "loss.backward(loss) instead of loss.backward()",
}


def rule(z):
    """The true answer: do the first two agree in sign, and is the third positive? The other columns do not matter."""
    return (z[:, 0] * z[:, 1] > 0).long() + 2 * (z[:, 2] > 0).long()


def make_rows(n, seed):
    """Six columns in very different units, plus a seventh a clerk fills in once the answer is known."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, COLUMNS, generator=g)
    y = rule(z)
    units = torch.tensor([1.0, 30.0, 0.05, 400.0, 2.0, 10.0])
    clerk = y[:, None] + 0.05 * torch.randn(n, 1, generator=g)
    return z * units + 3 * units, clerk, y


class Net(torch.nn.Module):
    def __init__(self, columns, width=48):
        super().__init__()
        self.hidden = torch.nn.Linear(columns, width)
        self.out = torch.nn.Linear(width, CLASSES)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(x)))


def loss_of(model, x, y, fault):
    return F.cross_entropy(model(x), y, reduction="sum" if fault == "summed_loss" else "mean")


def backward(loss, fault):
    if fault == "backward_loss":
        loss.backward(loss.detach())  # multiplies every gradient by the current loss
    else:
        loss.backward()


def train(fault, seed, steps, batch=64, lr=0.1):
    """Return everything a debugger would want to look at."""
    raw, clerk, y = make_rows(1024, seed)
    columns = COLUMNS + (fault == "leaked_column")
    if fault == "leaked_column":
        raw = torch.cat([raw, clerk], 1)
    if fault == "shuffled_labels":
        y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))]
    middle, spread = raw.mean(0), raw.std(0)
    x = (raw - middle) / spread

    torch.manual_seed(seed)
    model = Net(columns)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    if fault == "layer_not_updated":
        model.hidden = torch.nn.Linear(columns, 48)  # a fresh layer the optimizer has never heard of
    start = {k: v.clone() for k, v in model.state_dict().items()}
    order, curve = torch.Generator().manual_seed(seed), []
    first = None
    for step in range(steps):
        pick = torch.randint(len(x), (batch,), generator=order)
        loss = loss_of(model, x[pick], y[pick], fault)
        opt.zero_grad()
        backward(loss, fault)
        opt.step()
        first = first if first is not None else loss.item()
        curve.append([step + 1, loss.item()])
    return {"model": model, "start": start, "x": x, "y": y, "raw": raw, "middle": middle, "spread": spread,
            "first_loss": first, "curve": curve, "fault": fault}


def prepare_at_use(run, raw):
    """The prediction program's own copy of the preprocessing. This is where copies drift apart."""
    return raw if run["fault"] == "raw_inputs_at_use" else (raw - run["middle"]) / run["spread"]


@torch.no_grad()
def accuracy(model, x, y):
    return float((model(x).argmax(1) == y).float().mean())


def score(run, seed):
    """What the trainer reports, and what a user gets later, when the clerk has written nothing yet."""
    raw, clerk, y = make_rows(2000, 10_000 + seed)
    leaked = run["fault"] == "leaked_column"
    validation = torch.cat([raw, clerk], 1) if leaked else raw
    fresh, _, fresh_y = make_rows(2000, 20_000 + seed)
    in_use = torch.cat([fresh, torch.zeros(len(fresh), 1)], 1) if leaked else fresh
    return {"train_loss": mean(v for _, v in run["curve"][-20:]),
            "reported": accuracy(run["model"], (validation - run["middle"]) / run["spread"], y),
            "in_use": accuracy(run["model"], prepare_at_use(run, in_use), fresh_y)}


# One test per boundary. Each returns a number whose healthy value is known without training anything.

def labels_agree(run):
    """Work out the answer yourself for 40 rows and compare. Healthy: 1."""
    z = run["raw"][:40, :COLUMNS] / torch.tensor([1.0, 30.0, 0.05, 400.0, 2.0, 10.0]) - 3
    return float((rule(z) == run["y"][:40]).float().mean())


def first_loss_ratio(run):
    """First loss divided by ln(classes), the loss of a model that knows nothing. Healthy: close to 1."""
    return run["first_loss"] / math.log(CLASSES)


def input_mismatch(run):
    """Send five training rows down both paths and compare what reaches the model. Healthy: 0."""
    return float((prepare_at_use(run, run["raw"][:5]) - run["x"][:5]).abs().max())


@torch.no_grad()
def unexplained_drop(run):
    """Shuffle one column among the rows and see how much accuracy goes. Do it for every column that is
    not among the six we know to be available at prediction time. Healthy: 0."""
    x, y, worst = run["x"], run["y"], 0.0
    for c in range(COLUMNS, x.shape[1]):
        mixed = x.clone()
        mixed[:, c] = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(c)), c]
        worst = max(worst, accuracy(run["model"], x, y) - accuracy(run["model"], mixed, y))
    return worst


def smallest_change(run):
    """Relative change of each tensor since the start; report the smallest. Healthy: above 0."""
    now = run["model"].state_dict()
    return min(float((now[k] - v).norm() / v.norm()) for k, v in run["start"].items())


def gradient_ratio(run, nudge=1e-3):
    """Gradient the training code produces, divided by a slope measured by nudging one weight. Healthy: 1."""
    model = Net(run["x"].shape[1]).double()
    model.load_state_dict(run["start"])
    x, y, weight = run["x"][:64].double(), run["y"][:64], model.out.weight
    loss = loss_of(model, x, y, run["fault"])
    backward(loss, run["fault"])
    at = divmod(int(weight.grad.abs().argmax()), weight.shape[1])
    with torch.no_grad():
        weight[at] += nudge
        up = loss_of(model, x, y, run["fault"])
        weight[at] -= 2 * nudge
        down = loss_of(model, x, y, run["fault"])
    return float(weight.grad[at] / ((up - down) / (2 * nudge)))


DIGITS = {"labels_agree": 2, "first_loss_ratio": 1, "input_mismatch": 1, "unexplained_drop": 2, "smallest_change": 1, "gradient_ratio": 2}

TESTS = {  # the test, the fault it is aimed at, and what counts as healthy
    "labels_agree": (labels_agree, "shuffled_labels", lambda v: v == 1),
    "first_loss_ratio": (first_loss_ratio, "summed_loss", lambda v: 0.5 < v < 2),
    "input_mismatch": (input_mismatch, "raw_inputs_at_use", lambda v: v < 1e-6),
    "unexplained_drop": (unexplained_drop, "leaked_column", lambda v: v < 0.1),
    "smallest_change": (smallest_change, "layer_not_updated", lambda v: v > 0),
    "gradient_ratio": (gradient_ratio, "backward_loss", lambda v: abs(v - 1) < 1e-3),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/broken-runs"))
    p.add_argument("--only", choices=FAULTS, nargs="+", default=list(FAULTS))
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--seeds", type=int, default=5)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    torch.set_num_threads(1)
    record, metrics, curves, table = Run(seeds=range(args.seeds)), [], [], {}

    for fault in args.only:
        runs = [train(fault, seed, args.steps) for seed in range(args.seeds)]
        scores = [score(r, s) for s, r in enumerate(runs)]
        row = {k: mean(s[k] for s in scores) for k in scores[0]}
        readings = {name: [test(r) for r in runs] for name, (test, _, _) in TESTS.items()}
        row["alarms"] = [n for n, (_, _, ok) in TESTS.items() if not all(ok(v) for v in readings[n])]
        row["readings"] = {n: mean(v) for n, v in readings.items()}
        table[fault] = row
        curves.append({"name": FAULTS[fault], "points": [q for q in runs[0]["curve"][::5] if math.isfinite(q[1])]})
        print(f"{fault:<18} train loss {row['train_loss']:>8.3f}   trainer reports {row['reported']:.3f}   in use {row['in_use']:.3f}   alarms: {', '.join(row['alarms']) or 'none'}", flush=True)
        metrics += [metric(f"{fault}_reported", f"{FAULTS[fault].capitalize()}: accuracy the trainer reports", row["reported"], "validation", detail=True),
                    metric(f"{fault}_train_loss", f"{FAULTS[fault].capitalize()}: training loss at the end", row["train_loss"], "train", detail=True),
                    metric(f"{fault}_in_use", f"{FAULTS[fault].capitalize()}: accuracy in use", row["in_use"], "fresh data")]
        own = [n for n, (_, aimed, _) in TESTS.items() if aimed == fault]
        metrics += [metric(f"{fault}_{n}", f"{n} on this run", row["readings"][n], "test of one boundary", digits=DIGITS[n], detail=True) for n in (own or TESTS)]

    args.out.mkdir(parents=True)
    (args.out / "results.json").write_text(json.dumps(table, indent=1) + "\n")
    (args.out / "curve.json").write_text(json.dumps({"title": "Training loss of six broken runs and one healthy one (seed 0)", "x_label": "update",
                                                     "y_label": "training loss", "y_log": True, "series": curves}) + "\n")
    record.save(args.out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
