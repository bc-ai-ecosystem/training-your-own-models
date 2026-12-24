"""Train a two-feature binary classifier using only Python's standard library.

    python examples/first-model/train.py --output runs/first
    python examples/first-model/train.py --labels xor --output runs/first-xor

The labels come from a rule we wrote, so nothing is downloaded and no label is wrong.
Training never looks at the test set: evaluate.py does that, once, when you have finished.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

DATA = {"train": (101, 200), "validation": (202, 100), "test": (303, 200)}  # seed, examples


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def label(x1, x2, rule):
    """The hidden rule. The model sees only its answers."""
    if rule == "xor":
        return int((x1 > 0) != (x2 > 0))  # 1 when the signs differ
    return int(1.8 * x1 - 1.2 * x2 + 0.15 > 0)  # 1 on one side of a straight line


def make_data(split, rule="line"):
    seed, n = DATA[split]
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        x1 = rng.uniform(-1.0, 1.0)
        x2 = rng.uniform(-1.0, 1.0)
        rows.append(([x1, x2], label(x1, x2, rule)))
    return rows


def score(x, weights, bias):
    return sum(w * v for w, v in zip(weights, x)) + bias


def measure(rows, weights, bias):
    loss, correct = 0.0, 0
    for x, y in rows:
        z = score(x, weights, bias)
        # Binary cross-entropy written in terms of the score, so a large score cannot overflow.
        loss += max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
        correct += int((sigmoid(z) >= 0.5) == bool(y))
    return {"loss": loss / len(rows), "accuracy": correct / len(rows)}


def train(rows, validation_rows, steps, lr):
    weights, bias = [0.0, 0.0], 0.0
    history = []
    for step in range(steps + 1):
        if step % 50 == 0 or step == steps:
            history.append({"step": step, "train": measure(rows, weights, bias),
                            "validation": measure(validation_rows, weights, bias)})
        if step == steps:
            return weights, bias, history
        weight_gradient, bias_gradient = [0.0, 0.0], 0.0
        for x, y in rows:
            error = sigmoid(score(x, weights, bias)) - y
            for j in range(2):
                weight_gradient[j] += error * x[j]
            bias_gradient += error
        for j in range(2):
            weights[j] -= lr * weight_gradient[j] / len(rows)
        bias -= lr * bias_gradient / len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", choices=["line", "xor"], default="line", help="the rule that wrote the labels")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--learning-rate", type=float, default=0.5)
    p.add_argument("--output", type=Path, default=Path("runs/first"))
    args = p.parse_args()
    if args.steps < 1 or args.learning_rate <= 0:
        p.error("steps and learning-rate must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        p.error(f"{args.output} is not empty; choose a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)

    run = Run(seeds=[DATA["train"][0]])
    validation_rows = make_data("validation", args.labels)
    weights, bias, history = train(make_data("train", args.labels), validation_rows, args.steps, args.learning_rate)
    for row in history:
        print(f"step {row['step']:>5}  train loss {row['train']['loss']:.4f}"
              f"  validation loss {row['validation']['loss']:.4f}  validation accuracy {row['validation']['accuracy']:.3f}")

    model = {"features": ["x1", "x2"], "weights": weights, "bias": bias, "threshold": 0.5,
             "labels": args.labels, "steps": args.steps, "learning_rate": args.learning_rate}
    path = args.output / "model.json"
    path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")

    # A saved model that behaves differently from the one in memory is not a saved model.
    restored = json.loads(path.read_text(encoding="utf-8"))
    before, after = history[0], history[-1]
    if measure(validation_rows, restored["weights"], restored["bias"]) != after["validation"]:
        sys.exit("the reloaded model does not match the trained one")
    (args.output / "metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    run.save(args.output / "receipt.json", metrics=[
        metric("val_loss_before", "Loss before training", before["validation"]["loss"], "validation"),
        metric("val_loss", "Loss after training", after["validation"]["loss"], "validation"),
        metric("val_acc", "Accuracy after training", after["validation"]["accuracy"], "validation"),
        metric("train_loss", "Training loss after training", after["train"]["loss"], "train")])

    print(f"weights {weights[0]:.3f} {weights[1]:.3f}  bias {bias:.3f}  saved to {path}")
    if after["validation"]["loss"] >= before["validation"]["loss"]:
        print("Validation loss did not improve. The run finished; the model did not learn this rule.")


if __name__ == "__main__":
    main()
