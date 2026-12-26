"""When do borrowed features help? Four ways to train, with more and more labelled images.

  short      a convolutional network from random weights that sees 18 x 18 pixels at a time
  scratch    the same with two more stages: it sees 78 x 78
  head       MobileNetV3-Small from ImageNet; only a new output layer is trained
  fine-tune  the same, but every layer may move, the old ones at a tenth of the rate

Methods share a budget at each size. Whole epochs and partial batches change the update count across sizes.
Accuracy is on DATA/val until you add --final-test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_image_classifier import build, load_split, loss_fn, predict, scores, trainable
from vision_common import Run, fit, metric, pick_device

METHODS = {"short": {"backbone": "tiny", "tune": "all", "stages": 3},
           "scratch": {"backbone": "tiny", "tune": "all", "stages": 5}, "head": {"backbone": "mobilenet", "tune": "head"}, "fine-tune": {"backbone": "mobilenet", "tune": "all"}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-class", type=int, nargs="+", default=[5, 20, 80, 320])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--updates", type=int, default=800)
    p.add_argument("--size", type=int, default=96, help="scratch: images are resized to SIZE x SIZE")
    p.add_argument("--final-test", action="store_true", help="score DATA/test: once, when the settings are chosen")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error(f"{a.out} is not empty; choose a new --out")
    device = pick_device(p, a.device)
    updates = {}
    run, table, loaded = Run(a.seeds), {}, {}
    split = "test" if a.final_test else "val"
    for name in a.methods:
        config = METHODS[name] | {"size": a.size, "batch_norm": True, "classes": []}
        if config["backbone"] not in loaded:
            loaded[config["backbone"]] = {  # only the pictures of one run at a time go to the GPU
                s: load_split(a.data, s, config, "cpu" if s == "train" else device) for s in {"train", "val", split}}
        data = loaded[config["backbone"]]
        config["classes"] = data["train"][2].classes
        x, y, _ = data["train"]
        for n in a.per_class:
            for seed in a.seeds:
                draw = torch.Generator().manual_seed(seed)  # the same images for every method
                members = [torch.nonzero(y == k)[:, 0] for k in range(len(config["classes"]))]
                index = torch.cat([m[torch.randperm(len(m), generator=draw)[:n]] for m in members])
                torch.manual_seed(seed)
                model = build(config, pretrained=True).to(device)
                groups, hook = trainable(model, config["tune"], 0.001)
                epochs = max(1, round(a.updates * 16 / len(index)))
                updates[name, n] = epochs * ((len(index) + 15) // 16)
                every = max(1, epochs // 40)  # validating after each tiny epoch would dominate the time
                calls = [0]

                def val_score(m):
                    calls[0] += 1
                    if calls[0] % every and calls[0] != epochs:
                        return {"loss": float("inf")}
                    return scores(predict(m, data["val"][0]), data["val"][1], config["classes"])

                fit(model, groups, (x[index].to(device), y[index].to(device)), val_score, loss_fn, epochs, 16, seed, before_batch=hook, log=None)
                result = scores(predict(model, data[split][0]), data[split][1], config["classes"])
                table.setdefault((name, n), []).append(result["accuracy"])
            values = table[name, n]
            print(f"{name:10s} {n:4d} per class  {split} accuracy {np.mean(values):.3f}  "
                  f"from {min(values):.3f} to {max(values):.3f}", flush=True)
    metrics = []
    for (name, n), values in table.items():
        metrics.append(metric(f"{name}_{n}", f"{name}, {n} images per class", float(np.mean(values)), split))
        metrics.append(metric(f"{name}_{n}_updates", f"{name}, {n} images per class, updates per seed",
                              updates[name, n], "train", detail=True))
        metrics += [metric(f"{name}_{n}_{k}", f"{name}, {n} per class, {k}imum", f(values), split, detail=True)
                    for k, f in (("min", min), ("max", max))]
    answers = data[split][1]
    metrics.append(metric("largest_class", "Always answering the largest class", float(answers.bincount().max() / len(answers)), split))
    run.save(a.out / "receipt.json", metrics)
    curve = {"title": "Accuracy against labelled images per class", "x_label": "labelled images per class",
             "y_label": f"{split} accuracy, mean over seeds", "x_log": True,
             "series": [{"name": m, "points": [[n, round(float(np.mean(v)), 4)] for (k, n), v in table.items() if k == m]}
                        for m in a.methods]}
    (a.out / "curve.json").write_text(json.dumps(curve, indent=1))


if __name__ == "__main__":
    main()
