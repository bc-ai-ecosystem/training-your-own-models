"""Find at most one object: is it there, and which rectangle encloses it?

Reads DATA/{train,val}/images and masks made with --max-objects 1. Boxes come from the masks.
--grid 4 keeps a 4 x 4 map of features for the output layer. --grid 1 averages it away.
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from detector_common import box_from_mask, detection_metrics
from vision_common import (Run, add_run_options, digest, fit, load_config, load_state, metric, parameters, pick,
                           save_run, start)

SIZE = 96


class Detector(nn.Module):
    def __init__(self, grid=4):
        super().__init__()

        def stage(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]

        self.features = nn.Sequential(*stage(3, 16), *stage(16, 32), *stage(32, 64), nn.AdaptiveAvgPool2d(grid))
        self.head = nn.Linear(64 * grid * grid, 5)

    def forward(self, x):
        raw = self.head(self.features(x.float() / 255).flatten(1))
        corners = raw[:, 1:].sigmoid()
        low = torch.minimum(corners[:, :2], corners[:, 2:])  # ordered, so width and height
        high = torch.maximum(corners[:, :2], corners[:, 2:])  # can never be negative
        return raw[:, 0], torch.cat([low, high], 1)


def image_tensor(image):
    small = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(small)).permute(2, 0, 1)


def load_split(root, split, device):
    if json.loads((root / "manifest.json").read_text()).get("max_objects") != 1:
        raise ValueError("this detector answers for one object; make the data with --max-objects 1")
    files = sorted((root / split / "images").glob("*.png"))
    if not files:
        raise ValueError(f"no images in {root / split}")
    images, present, boxes = [], [], []
    for path in files:
        mask = np.asarray(Image.open(root / split / "masks" / path.name).convert("L"))
        if not set(np.unique(mask)) <= {0, 255}:
            raise ValueError(f"{path.name}: a mask holds only 0 and 255")
        there, box = box_from_mask(mask)  # from the full-size mask, before any resizing
        images.append(image_tensor(Image.open(path)))
        present.append(there)
        boxes.append(box)
    return torch.stack(images).to(device), torch.tensor(present, device=device), torch.tensor(boxes, device=device), files


def losses(logits, boxes, present, target):
    """Is it there: binary cross-entropy on every image. Where: Smooth L1, only when it is there."""
    objectness = F.binary_cross_entropy_with_logits(logits, present)
    per_image = F.smooth_l1_loss(boxes, target, reduction="none", beta=0.1).mean(1)
    where = (per_image * present).sum() / present.sum().clamp_min(1)
    return objectness, where


def loss_fn(model, x, present, target, weight=5.0):
    objectness, where = losses(*model(x), present, target)
    return objectness + weight * where


def predict(model, x, batch=64):
    with torch.inference_mode():
        parts = [model(part) for part in x.split(batch)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


def scores(model, x, present, target):
    logits, boxes = predict(model, x)
    objectness, where = losses(logits, boxes, present, target)
    rows = [{"present": a, "probability": b, "box": c, "target_box": d} for a, b, c, d in
            zip(present.tolist(), logits.sigmoid().tolist(), boxes.tolist(), target.tolist())]
    return {"loss": (objectness + 5.0 * where).item(), **detection_metrics(rows)}


def final_scores(run, data, split, device):
    config = load_config(run, "detector")
    model = load_state(run, Detector(config["grid"]), device)
    result = scores(model, *load_split(data, split, device)[:3])
    return result, [
        metric("mean_iou", "Mean box IoU, images with an object", result["mean_iou"], split),
        metric("recall", "Recall at IoU 0.5", result["recall_at_iou_50"], split),
        metric("precision", "Precision at IoU 0.5", result["precision_at_iou_50"], split),
        metric("false_alarms", "Empty images with a false alarm", result["false_alarm_rate"], split)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_options(p, epochs=60, batch_size=16)
    p.add_argument("--grid", type=int, default=4, help="cells per side kept for the output layer")
    a = p.parse_args()
    device = start(p, a)
    run = Run(seeds=[a.seed])
    *train, files = load_split(a.data, "train", device)
    if a.overfit:
        train = pick(train, a.overfit)
        val = train
        print(f"fitting {a.overfit} images and scoring the same {a.overfit}: this checks the machinery, not the model")
    else:
        val = load_split(a.data, "val", device)[:3]
    model = Detector(a.grid).to(device)
    print(f"{len(train[0])} training images, {int(train[1].sum())} with an object; {parameters(model):,} parameters")
    history, state = fit(model, [{"params": list(model.parameters()), "lr": a.lr}], train,
                         lambda m: scores(m, *val), loss_fn, a.epochs, a.batch_size, a.seed)
    best = min(history, key=lambda r: r["val"]["loss"])
    config = {"task": "detector", "grid": a.grid, "input_size": SIZE, "classes": ["object"], "max_objects": 1,
              "box_format": "x0 y0 x1 y1, fractions of the image, exclusive maximum edge", "threshold": 0.5,
              "epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr, "seed": a.seed, "overfit": a.overfit,
              "parameters": parameters(model), "best_epoch": best["epoch"], "train_digest": digest(files)}
    save_run(a.out, config, history, state)
    print("best epoch", best["epoch"], json.dumps(best["val"]))
    run.save(a.out / "receipt.json", config=config, metrics=[
        metric("val_mean_iou", "Mean box IoU, images with an object", best["val"]["mean_iou"], "val"),
        metric("val_recall", "Recall at IoU 0.5", best["val"]["recall_at_iou_50"], "val"),
        metric("best_epoch", "Best epoch", best["epoch"]),
        metric("parameters", "Parameters", parameters(model))])


if __name__ == "__main__":
    main()
