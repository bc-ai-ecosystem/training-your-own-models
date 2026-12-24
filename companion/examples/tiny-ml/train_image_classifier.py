"""Train an image classifier on DATA/{train,val}/{class}/*. The test folder is never read here.

--backbone tiny       a small convolutional network from random weights; no download
--backbone mobilenet  MobileNetV3-Small with ImageNet weights (a 10 MB download)
"""
import argparse
import json

import numpy as np
import torch
from torch import nn
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from vision_common import (Run, add_run_options, digest, fit, flip_and_turn, load_config, load_state, metric,
                           parameters, pick, save_run, start)

WEIGHTS = MobileNet_V3_Small_Weights.IMAGENET1K_V1


class Scale(nn.Module):
    """Bytes in, scaled floats out. Inside the model, so that no caller can forget it."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x.float() / 255 - self.mean) / self.std


class TinyCNN(nn.Module):
    """Filters of 3 x 3 pixels, five stages, halving the image between stages. One output cell of
    the last stage has looked at a window of 78 x 78 pixels; with three stages, only 18 x 18."""

    def __init__(self, classes, stages=5, batch_norm=True, padding="zeros"):
        super().__init__()
        widths = [3, 16, 32, 64, 64, 64][:stages + 1]
        layers = [Scale([.5] * 3, [.25] * 3)]
        for i, (cin, cout) in enumerate(zip(widths, widths[1:])):
            layers += [nn.MaxPool2d(2)] if i else []
            layers += [nn.Conv2d(cin, cout, 3, padding=1, padding_mode=padding)]
            layers += [nn.BatchNorm2d(cout)] if batch_norm else []
            layers += [nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(widths[-1], classes))

    def forward(self, x):
        return self.net(x)


class MobileNet(nn.Module):
    def __init__(self, classes, pretrained):
        super().__init__()
        preset = WEIGHTS.transforms()
        self.scale = Scale(preset.mean, preset.std)
        self.net = mobilenet_v3_small(weights=WEIGHTS if pretrained else None)
        self.net.classifier[-1] = nn.Linear(self.net.classifier[-1].in_features, classes)

    def forward(self, x):
        return self.net(self.scale(x))


def build(config, pretrained=False):
    """pretrained=True only when training starts. A saved run already holds every weight."""
    if config["backbone"] == "tiny":
        return TinyCNN(len(config["classes"]), config["stages"], config["batch_norm"])
    return MobileNet(len(config["classes"]), pretrained)


def resizer(config):
    if config["backbone"] == "tiny":  # squashes the image: simple, and it distorts wide photos
        steps = [transforms.Resize((config["size"], config["size"]))]
    else:
        preset = WEIGHTS.transforms()
        steps = [transforms.Resize(preset.resize_size), transforms.CenterCrop(preset.crop_size)]
    return transforms.Compose([lambda im: im.convert("RGB"), *steps, transforms.PILToTensor()])


def load_split(root, split, config, device):
    """The whole split as one byte tensor: fine for a few thousand photos."""
    folder = ImageFolder(root / split, transform=resizer(config))
    if config["classes"] and folder.classes != config["classes"]:
        raise ValueError(f"{split} has classes {folder.classes}, expected {config['classes']}")
    images, labels = zip(*(folder[i] for i in range(len(folder))))
    return torch.stack(images).to(device), torch.tensor(labels, device=device), folder


def trainable(model, tune, lr):
    """Which weights may change, and how fast. Returns optimizer groups and a before-batch hook."""
    if tune == "all" and isinstance(model, TinyCNN):
        return [{"params": list(model.parameters()), "lr": lr}], None
    head = list(model.net.classifier[-1].parameters())
    if tune == "all":
        known = {id(p) for p in head}
        body = [p for p in model.parameters() if id(p) not in known]
        return [{"params": head, "lr": lr}, {"params": body, "lr": lr / 10}], None
    model.requires_grad_(False)
    for p in head:
        p.requires_grad_(True)
    # Frozen means frozen: batch normalisation must not keep updating its running averages.
    return [{"params": head, "lr": lr}], lambda m: m.net.features.eval()


def loss_fn(model, x, y):
    return nn.functional.cross_entropy(model(x), y)


def predict(model, x, batch=64):
    with torch.inference_mode():
        return torch.cat([model(part) for part in x.split(batch)]).float()


def scores(logits, y, classes):
    """Accuracy, macro F1 and recall per class, all read off the confusion matrix."""
    n = len(classes)
    table = np.zeros((n, n), dtype=int)  # rows: the truth, columns: the answer
    for truth, answer in zip(y.tolist(), logits.argmax(1).tolist()):
        table[truth, answer] += 1
    right, asked, answered = table.diagonal(), table.sum(1), table.sum(0)
    return {"loss": nn.functional.cross_entropy(logits, y).item(),
            "accuracy": float(right.sum() / table.sum()),
            "macro_f1": float((2 * right / np.maximum(asked + answered, 1)).mean()),
            "recall": {c: float(right[i] / max(asked[i], 1)) for i, c in enumerate(classes)},
            "confusion_matrix": table.tolist()}


def final_scores(run, data, split, device):
    config = load_config(run, "image-classifier")
    x, y, _ = load_split(data, split, config, device)
    result = scores(predict(load_state(run, build(config), device), x), y, config["classes"])
    return result, [metric("accuracy", "Accuracy", result["accuracy"], split),
                    metric("macro_f1", "Macro F1", result["macro_f1"], split),
                    *[metric(f"recall_{c}", f"Recall, {c}", r, split) for c, r in result["recall"].items()]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_options(p, epochs=40, batch_size=16)
    p.add_argument("--backbone", choices=["tiny", "mobilenet"], default="tiny")
    p.add_argument("--tune", choices=["head", "all"], default="head", help="mobilenet: which layers may change")
    p.add_argument("--size", type=int, default=96, help="tiny: images are resized to SIZE x SIZE")
    p.add_argument("--stages", type=int, choices=[1, 2, 3, 4, 5], default=5, help="tiny: how many stages of filters")
    p.add_argument("--no-batch-norm", action="store_true", help="tiny: leave batch normalisation out")
    p.add_argument("--augment", action="store_true", help="random flips and quarter turns; only if they keep the label true")
    a = p.parse_args()
    device = start(p, a)
    run = Run(seeds=[a.seed])
    config = {"task": "image-classifier", "backbone": a.backbone, "size": a.size, "stages": a.stages,
              "batch_norm": not a.no_batch_norm, "tune": "all" if a.backbone == "tiny" else a.tune, "classes": []}
    x, y, folder = load_split(a.data, "train", config, device)
    config["classes"] = folder.classes
    if len(folder.classes) < 2:
        p.error("need at least two class folders")
    if a.overfit:
        x, y = pick((x, y), a.overfit)
        vx, vy = x, y
        print(f"fitting {len(x)} images and scoring the same {len(x)}: this checks the machinery, not the model")
    else:
        vx, vy, _ = load_split(a.data, "val", config, device)
    model = build(config, pretrained=True).to(device)
    groups, hook = trainable(model, config["tune"], a.lr)
    print(f"{len(x)} training images, {len(vx)} validation images, classes {config['classes']}")
    print(f"{parameters(model):,} parameters, {parameters(model, True):,} trainable")
    history, state = fit(model, groups, (x, y), lambda m: scores(predict(m, vx), vy, config["classes"]), loss_fn,
                         a.epochs, a.batch_size, a.seed, before_batch=hook,
                         augment=(lambda x, y: (*flip_and_turn(x), y)) if a.augment else None)
    best = min(history, key=lambda r: r["val"]["loss"])
    config |= {"epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr, "seed": a.seed, "overfit": a.overfit, "augment": a.augment,
               "parameters": parameters(model), "train_images": len(x), "best_epoch": best["epoch"],
               "train_digest": digest([type(a.data)(f) for f, _ in folder.samples])}
    save_run(a.out, config, history, state)
    print("best epoch", best["epoch"], json.dumps(best["val"]))
    run.save(a.out / "receipt.json", config=config, metrics=[
        metric("val_accuracy", "Accuracy", best["val"]["accuracy"], "val"),
        metric("val_macro_f1", "Macro F1", best["val"]["macro_f1"], "val"),
        metric("val_loss", "Loss", best["val"]["loss"], "val"),
        metric("best_epoch", "Best epoch", best["epoch"]),
        metric("parameters", "Parameters", parameters(model))])


if __name__ == "__main__":
    main()
