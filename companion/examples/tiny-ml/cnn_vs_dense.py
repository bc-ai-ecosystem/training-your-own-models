"""What does a convolution assume? Four networks, five questions, one table.

A convolutional network slides one small filter over the whole image, then averages over
positions. A dense network has a separate weight for every pixel. The questions:

  seen        which shape is it? Trained and tested on shapes in the left half
  moved       which shape is it? The same networks, tested in the right half
  everywhere  which shape is it? Trained and tested in both halves
  scrambled   the same as everywhere, after one fixed shuffle of all pixel positions
  side        is the shape on the left or the right?

The fourth network is the convolutional one with the image wrapped into a ring, so that a
filter never meets a border.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from make_classification_data import CLASSES, paint
from train_image_classifier import Scale, TinyCNN, loss_fn, predict
from vision_common import Run, fit, metric, parameters, pick_device

SIZE = 32


def make_images(rng, n, sides):
    """n images with one shape each. Returns pixels, the shape, and the side it is on."""
    images, shapes, side = [], rng.integers(0, 3, n), rng.choice(sides, n)
    for shape, right in zip(shapes, side):
        im = Image.new("RGB", (SIZE, SIZE), tuple(int(v) for v in rng.integers(15, 90, 3)))
        span = int(rng.integers(9, 14))
        x = int(rng.integers(0, SIZE // 2 - span)) + (SIZE // 2 if right else 0)
        y = int(rng.integers(0, SIZE - span))
        paint(ImageDraw.Draw(im), CLASSES["shapes"][shape], x, y, span, tuple(int(v) for v in rng.integers(100, 240, 3)))
        noisy = np.asarray(im, float) + rng.normal(0, 8, (SIZE, SIZE, 3))
        images.append(np.clip(noisy, 0, 255).astype(np.uint8).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(images)), torch.from_numpy(shapes), torch.from_numpy(side)


def dense(hidden, classes):
    return nn.Sequential(Scale([.5] * 3, [.25] * 3), nn.Flatten(), nn.Linear(3 * SIZE * SIZE, hidden),
                         nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, classes))


NETWORKS = {"cnn": lambda k: TinyCNN(k, stages=3), "dense_small": lambda k: dense(8, k), "dense_large": lambda k: dense(512, k),
            "cnn_ring": lambda k: TinyCNN(k, stages=3, padding="circular")}
TESTS = ("seen", "moved", "everywhere", "scrambled", "side")
NAMES = {"cnn_ring": "Convolutional, ring", "cnn": "Convolutional", "dense_small": "Dense, same size", "dense_large": "Dense, large"}


def accuracy(model, x, y):
    return float((predict(model, x, 256).argmax(1) == y).float().mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--train", type=int, default=1500)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error(f"{a.out} is not empty; choose a new --out")
    device = pick_device(p, a.device)
    run, table, size = Run(a.seeds), {}, {}
    for seed in a.seeds:
        rng = np.random.default_rng(seed)

        def data(n, sides):
            return [t.to(device) for t in make_images(rng, n, sides)]

        left, both = data(a.train, [0]), data(a.train, [0, 1])
        left_val, both_val = data(300, [0]), data(300, [0, 1])
        left_test, right_test, both_test = data(600, [0]), data(600, [1]), data(600, [0, 1])
        shuffle = torch.from_numpy(rng.permutation(SIZE * SIZE)).to(device)

        def scramble(x):
            return x.flatten(2)[:, :, shuffle].view_as(x)

        questions = [  # name of the training task, classes, train, validation, {test name: (x, y)}
            ("shape on the left", 3, left[:2], left_val[:2], {"seen": left_test[:2], "moved": right_test[:2]}),
            ("everywhere", 3, both[:2], both_val[:2], {"everywhere": both_test[:2]}),
            ("side", 2, (both[0], both[2]), (both_val[0], both_val[2]), {"side": (both_test[0], both_test[2])}),
            ("scrambled", 3, (scramble(both[0]), both[1]), (scramble(both_val[0]), both_val[1]),
             {"scrambled": (scramble(both_test[0]), both_test[1])})]
        for name, make in NETWORKS.items():
            for task, classes, train, val, tests in questions:
                torch.manual_seed(seed)
                model = make(classes).to(device)
                size[name] = parameters(make(3))
                fit(model, [{"params": list(model.parameters()), "lr": 0.001}], train,
                    lambda m: {"loss": loss_fn(m, *val).item()}, loss_fn, a.epochs, 64, seed, log=None)
                for test, (x, y) in tests.items():
                    table.setdefault((name, test), []).append(accuracy(model, x, y))
            print(f"seed {seed}  {NAMES[name]:20s}" + "".join(
                f"  {t} {table[name, t][-1]:.3f}" for t in TESTS), flush=True)
    metrics = [metric(f"{name}_parameters", f"{NAMES[name]}: parameters", n) for name, n in size.items()]
    for (name, test), values in table.items():
        metrics.append(metric(f"{name}_{test}", f"{NAMES[name]}: {test}", float(np.mean(values)), "test"))
        metrics += [metric(f"{name}_{test}_{k}", f"{NAMES[name]}: {test}, {word} seed", f(values), "test", detail=True)
                    for k, word, f in (("min", "lowest", min), ("max", "highest", max))]
    run.save(a.out / "receipt.json", metrics, config=vars(a) | {"out": str(a.out)})
    (a.out / "table.json").write_text(json.dumps({f"{n}/{t}": v for (n, t), v in table.items()}, indent=1))
    print("\nmean accuracy       " + "".join(f"{t:>12s}" for t in TESTS))
    for name in NETWORKS:
        print(f"{NAMES[name]:20s}" + "".join(f"{np.mean(table[name, t]):12.3f}" for t in TESTS))


if __name__ == "__main__":
    main()
