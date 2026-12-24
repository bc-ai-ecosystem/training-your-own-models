"""Draw the book's prediction figures from finished runs. Cases are picked by rule, not by eye.

  parts    the first right and the most confident wrong answer of each class
  outputs  by IoU, the middle and the worst image for the detector and for the segmenter
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import train_detector
import train_image_classifier as classifier
import train_segmenter
from contours import outlines
from detector_common import iou
from mask_metrics import mask_scores
from vision_common import load_config, load_state

TRUTH, GUESS, INK = (255, 255, 255), (255, 140, 0), (30, 35, 40)
CELL = 250


def text(d, xy, s, size=17, fill=INK):
    d.text(xy, s, fill=fill, font=ImageFont.load_default(size))


def sheet(cells, columns, path):
    """cells: (image, caption lines)."""
    rows = -(-len(cells) // columns)
    page = Image.new("RGB", (columns * (CELL + 14) + 14, rows * (CELL + 62) + 10), "white")
    d = ImageDraw.Draw(page)
    for i, (image, lines) in enumerate(cells):
        x, y = 14 + (i % columns) * (CELL + 14), 10 + (i // columns) * (CELL + 62)
        page.paste(image.resize((CELL, CELL), Image.Resampling.NEAREST), (x, y))
        for k, line in enumerate(lines):
            text(d, (x, y + CELL + 5 + 21 * k), line)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.quantize(160, dither=Image.Dither.NONE).save(path, optimize=True)
    print(path, path.stat().st_size // 1024, "KB")


def parts(run, data, out):
    config = load_config(run, "image-classifier")
    x, y, folder = classifier.load_split(data, "test", config, "cpu")
    chance = classifier.predict(load_state(run, classifier.build(config), "cpu"), x).softmax(1)
    answer = chance.argmax(1)
    cells = []
    for wrong in (False, True):
        for k, name in enumerate(config["classes"]):
            pool = [i for i in range(len(y)) if y[i] == k and (answer[i] != k) == wrong]
            if not pool:
                continue
            i = max(pool, key=lambda i: chance[i].max()) if wrong else pool[0]
            image = Image.open(folder.samples[i][0]).convert("RGB")
            cells.append((image, [f"truth: {name}", f"answer: {config['classes'][answer[i]]} ({chance[i].max():.2f})"]))
    sheet(cells, 3, out / "classifier-predictions.png")


def draw_box(image, box, colour, scale):
    ImageDraw.Draw(image).rectangle([v * CELL * scale for v in box], outline=colour, width=4)


def outputs(detector, segmenter, data, out):
    x, present, boxes, files = train_detector.load_split(data, "test", "cpu")
    config = load_config(detector, "detector")
    _, guess = train_detector.predict(load_state(detector, train_detector.Detector(config["grid"]), "cpu"), x)
    config = load_config(segmenter, "segmenter")
    net = load_state(segmenter, train_segmenter.TinyUNet(config["width"], config["skips"]), "cpu")
    images, masks, _ = train_segmenter.load_split(data, "test", "cpu")
    guessed = (train_segmenter.predict(net, images).sigmoid() > .5).numpy()
    full = [i for i in range(len(files)) if present[i]]
    box_score = {i: iou(guess[i].tolist(), boxes[i].tolist()) for i in full}
    mask_score = {i: mask_scores(guessed[i], masks[i].numpy() > .5, 0) for i in full}
    cells = []
    for case in ("middle", "worst"):
        order = sorted(full, key=box_score.get)
        i = order[len(order) // 2 if case == "middle" else 0]
        image = Image.open(files[i]).convert("RGB").resize((CELL, CELL), Image.Resampling.NEAREST)
        draw_box(image, boxes[i].tolist(), TRUTH, 1)
        draw_box(image, guess[i].tolist(), GUESS, 1)
        cells.append((image, [f"box, {case} case", f"IoU {box_score[i]:.2f}"]))
        order = sorted(full, key=lambda i: mask_score[i]["iou"])
        i = order[len(order) // 2 if case == "middle" else 0]
        image = Image.open(files[i]).convert("RGB")
        scale = CELL / image.width
        image = image.resize((CELL, CELL), Image.Resampling.NEAREST)
        for mask, colour in ((masks[i].numpy() > .5, TRUTH), (guessed[i], GUESS)):
            for loop in outlines(mask):
                points = [(a * scale, b * scale) for a, b in loop["xy"]]
                ImageDraw.Draw(image).line(points + points[:1], fill=colour, width=2)
        cells.append((image, [f"mask, {case} case", f"IoU {mask_score[i]['iou']:.2f}, boundary F1 {mask_score[i]['boundary_f1']:.2f}"]))
    sheet(cells, 2, out / "box-and-mask-predictions.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classifier", type=Path)
    p.add_argument("--parts", type=Path)
    p.add_argument("--detector", type=Path)
    p.add_argument("--segmenter", type=Path)
    p.add_argument("--shapes", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.classifier:
        parts(a.classifier, a.parts, a.out)
    if a.detector:
        outputs(a.detector, a.segmenter, a.shapes, a.out)
