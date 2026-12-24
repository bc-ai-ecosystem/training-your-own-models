"""Label every pixel as object or background with a small U-Net.

Reads DATA/{train,val}/images and masks. No resizing: one answer per input pixel.
--skips off removes the paths that carry fine detail around the narrow middle.
--augment image-only is a deliberate bug: it flips the picture and forgets the mask.
"""
import argparse
import json

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from mask_metrics import mask_scores
from vision_common import (Run, add_run_options, digest, fit, flip_and_turn, load_config, load_state, metric,
                           parameters, pick, save_run, start)


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class TinyUNet(nn.Module):
    def __init__(self, width=16, skips=True):
        super().__init__()
        self.skips = skips
        self.enc1, self.enc2 = block(3, width), block(width, width * 2)
        self.middle = block(width * 2, width * 4)
        self.dec2, self.dec1 = block(width * 6, width * 2), block(width * 3, width)
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        a = self.enc1(x.float() / 255)  # full size
        b = self.enc2(F.max_pool2d(a, 2))  # half
        c = self.middle(F.max_pool2d(b, 2))  # quarter
        d = self.dec2(self.join(c, b))
        return self.head(self.dec1(self.join(d, a)))[:, 0]

    def join(self, coarse, fine):
        coarse = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        # Without skips the same layers get zeros, so both networks have equal parameter counts.
        return torch.cat([coarse, fine if self.skips else torch.zeros_like(fine)], 1)


def load_split(root, split, device):
    files = sorted((root / split / "images").glob("*.png"))
    if not files:
        raise ValueError(f"no images in {root / split}")
    images = np.stack([np.array(Image.open(f).convert("RGB")) for f in files]).transpose(0, 3, 1, 2)
    masks = np.stack([np.array(Image.open(root / split / "masks" / f.name).convert("L")) > 127 for f in files])
    return torch.from_numpy(images).to(device), torch.from_numpy(masks).float().to(device), files


def objective(logits, y, kind="bce+dice"):
    loss = F.binary_cross_entropy_with_logits(logits, y)
    if kind == "bce+dice":
        p = logits.sigmoid()
        overlap, total = (p * y).sum((1, 2)), p.sum((1, 2)) + y.sum((1, 2))
        loss = loss + 1 - ((2 * overlap + 1) / (total + 1)).mean()
    return loss


def predict(model, x, batch=16):
    with torch.inference_mode():
        return torch.cat([model(part) for part in x.split(batch)])


def scores(model, x, y, kind="bce+dice", threshold=0.5):
    logits = predict(model, x)
    guess, truth = (logits.sigmoid() >= threshold).cpu().numpy(), y.cpu().numpy() > .5
    full = [i for i in range(len(truth)) if truth[i].any()]  # images with something to find
    empty = [i for i in range(len(truth)) if not truth[i].any()]
    exact = [mask_scores(guess[i], truth[i], 0) for i in full]
    near = [mask_scores(guess[i], truth[i], 2) for i in full]
    return {"loss": objective(logits, y, kind).item(),
            "mean_iou": float(np.mean([s["iou"] for s in exact])),
            "boundary_f1_exact": float(np.mean([s["boundary_f1"] for s in exact])),
            "boundary_f1_2px": float(np.mean([s["boundary_f1"] for s in near])),
            "pixel_accuracy": float((guess == truth).mean()),
            "background_share": float(1 - truth.mean()),
            "false_alarm_rate": float(np.mean([guess[i].any() for i in empty])) if empty else None}


def final_scores(run, data, split, device):
    config = load_config(run, "segmenter")
    model = load_state(run, TinyUNet(config["width"], config["skips"]), device)
    result = scores(model, *load_split(data, split, device)[:2])
    return result, [
        metric("mean_iou", "Mean mask IoU, images with an object", result["mean_iou"], split),
        metric("boundary_f1_exact", "Boundary F1, exact pixel", result["boundary_f1_exact"], split),
        metric("boundary_f1_2px", "Boundary F1, within 2 pixels", result["boundary_f1_2px"], split),
        metric("pixel_accuracy", "Pixel accuracy", result["pixel_accuracy"], split),
        metric("background_share", "Pixel accuracy of answering background everywhere", result["background_share"], split),
        metric("false_alarms", "Empty images with any foreground", result["false_alarm_rate"], split)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_options(p, epochs=30, batch_size=8)
    p.add_argument("--width", type=int, default=16, help="channels in the first stage")
    p.add_argument("--skips", choices=["on", "off"], default="on")
    p.add_argument("--loss", choices=["bce", "bce+dice"], default="bce+dice")
    p.add_argument("--augment", choices=["paired", "none", "image-only"], default="paired")
    a = p.parse_args()
    device = start(p, a)
    run = Run(seeds=[a.seed])
    *train, files = load_split(a.data, "train", device)
    if a.overfit:
        train = pick(train, a.overfit)
        val, a.augment = train, "none"
        print(f"fitting {a.overfit} images and scoring the same {a.overfit}: this checks the machinery, not the model")
    else:
        val = load_split(a.data, "val", device)[:2]
    model = TinyUNet(a.width, a.skips == "on").to(device)
    augment = {"none": None, "paired": flip_and_turn, "image-only": lambda x, y: (*flip_and_turn(x), y)}[a.augment]
    print(f"{len(train[0])} training images; {parameters(model):,} parameters")
    history, state = fit(model, [{"params": list(model.parameters()), "lr": a.lr}], train,
                         lambda m: scores(m, *val, a.loss), lambda m, x, y: objective(m(x), y, a.loss),
                         a.epochs, a.batch_size, a.seed, augment=augment)
    best = min(history, key=lambda r: r["val"]["loss"])
    config = {"task": "segmenter", "width": a.width, "skips": a.skips == "on", "loss": a.loss, "augment": a.augment,
              "epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr, "seed": a.seed, "overfit": a.overfit,
              "parameters": parameters(model), "best_epoch": best["epoch"], "train_digest": digest(files)}
    save_run(a.out, config, history, state)
    print("best epoch", best["epoch"], json.dumps(best["val"]))
    run.save(a.out / "receipt.json", config=config, metrics=[
        metric("val_mean_iou", "Mean mask IoU, images with an object", best["val"]["mean_iou"], "val"),
        metric("val_boundary_f1_exact", "Boundary F1, exact pixel", best["val"]["boundary_f1_exact"], "val"),
        metric("best_epoch", "Best epoch", best["epoch"]),
        metric("parameters", "Parameters", parameters(model))])


if __name__ == "__main__":
    main()
