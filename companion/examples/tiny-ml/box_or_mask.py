"""What does each output contain? A box detector and a segmenter, scored on the same images.

    python examples/tiny-ml/box_or_mask.py --detector runs/box --segmenter runs/one-mask \\
        --data data/one-object --out runs/box-or-mask

A mask can be turned into a box. This measures how good that box is, next to the detector's own.
A box can be turned into a mask by filling it in. This measures how good that is with a perfect box.
Give several runs per option to average over seeds.
"""
import argparse
from pathlib import Path

import numpy as np

import train_detector
import train_segmenter
from detector_common import box_from_mask, iou
from mask_metrics import mask_scores
from vision_common import Run, load_config, load_state, metric, pick_device


def filled(box, shape):
    h, w = shape
    x0, y0, x1, y1 = np.round(np.array(box) * [w, h, w, h]).astype(int)
    mask = np.zeros(shape, bool)
    mask[y0:y1, x0:x1] = True
    return mask


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detector", type=Path, nargs="+", required=True)
    p.add_argument("--segmenter", type=Path, nargs="+", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        p.error(f"{a.out} is not empty; choose a new --out")
    device = pick_device(p, a.device)
    run = Run([load_config(r, "detector")["seed"] for r in a.detector])
    small, present, boxes, _ = train_detector.load_split(a.data, a.split, device)
    images, masks, _ = train_segmenter.load_split(a.data, a.split, device)
    full = [i for i in range(len(boxes)) if present[i]]
    boxes, truth = boxes.tolist(), masks.cpu().numpy() > .5
    direct, from_mask, mask_iou = [], [], []
    for folder in a.detector:
        model = load_state(folder, train_detector.Detector(load_config(folder, "detector")["grid"]), device)
        guess = train_detector.predict(model, small)[1].tolist()
        direct += [iou(guess[i], boxes[i]) for i in full]
    for folder in a.segmenter:
        config = load_config(folder, "segmenter")
        model = load_state(folder, train_segmenter.TinyUNet(config["width"], config["skips"]), device)
        guess = (train_segmenter.predict(model, images).sigmoid() >= .5).cpu().numpy()
        from_mask += [iou(box_from_mask(guess[i])[1], boxes[i]) for i in full]
        mask_iou += [mask_scores(guess[i], truth[i])["iou"] for i in full]
    from_box = [mask_scores(filled(boxes[i], truth[i].shape), truth[i])["iou"] for i in full]
    central = [iou([.25, .25, .75, .75], boxes[i]) for i in full]
    metrics = [metric("box_central", "Box IoU: the same central box for every picture", float(np.mean(central)), a.split),
               metric("box_direct", "Box IoU: the detector's own box", float(np.mean(direct)), a.split),
               metric("box_from_mask", "Box IoU: a box drawn around the segmenter's mask", float(np.mean(from_mask)), a.split),
               metric("mask_direct", "Mask IoU: the segmenter's own mask", float(np.mean(mask_iou)), a.split),
               metric("mask_from_box", "Mask IoU: the perfect box, filled in", float(np.mean(from_box)), a.split)]
    for m in metrics:
        print(f"{m['label']:50s} {m['value']:.3f}")
    run.save(a.out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
