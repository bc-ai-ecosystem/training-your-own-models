#!/usr/bin/env python3
"""Draw a small set of paper-card pictures for the image adapter project.

    python examples/diffusion/make_image_cards.py --out data/papercards

Everything is drawn by this file: no artist's work is copied and no people appear.
Each split gets PNG files and a metadata.jsonl with file_name, text and group.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLORS = {"red": (188, 67, 58), "blue": (55, 113, 156), "yellow": (224, 176, 66), "green": (75, 134, 98)}
CREAM, INK, SAND = (244, 235, 216), (49, 43, 39), (230, 214, 183)
SIZE = 512
CAPTION = "a {color} {kind}, rivetpaper style, centered on cream paper"


class Pen:
    """Draws outlined shapes, shifted so the object is not always in the same place."""

    def __init__(self, image, dx, dy):
        self.draw, self.dx, self.dy = ImageDraw.Draw(image), dx, dy

    def poly(self, *points, fill):
        self.draw.polygon([(x + self.dx, y + self.dy) for x, y in points], fill=fill, outline=INK, width=5)

    def oval(self, x0, y0, x1, y1, fill):
        self.draw.ellipse((x0 + self.dx, y0 + self.dy, x1 + self.dx, y1 + self.dy), fill=fill, outline=INK, width=5)

    def line(self, *points, fill=INK, width=5):
        self.draw.line([(x + self.dx, y + self.dy) for x, y in points], fill=fill, width=width)


def house(pen, c):
    pen.poly((150, 240), (360, 240), (360, 395), (150, 395), fill=c)
    pen.poly((128, 241), (255, 117), (382, 241), fill=(157, 82, 54))
    pen.poly((232, 300), (290, 300), (290, 395), (232, 395), fill=SAND)
    pen.poly((177, 270), (217, 270), (217, 314), (177, 314), fill=(219, 230, 222))


def mug(pen, c):
    pen.oval(310, 210, 403, 327, fill=c)
    pen.oval(332, 234, 377, 302, fill=CREAM)
    pen.poly((145, 205), (333, 205), (316, 366), (167, 366), fill=c)
    pen.oval(145, 178, 333, 228, fill=(224, 209, 186))
    pen.oval(159, 189, 319, 220, fill=(95, 69, 49))


def flower(pen, c):
    pen.line((255, 267), (255, 416), fill=(70, 111, 69), width=15)
    pen.poly((252, 361), (193, 314), (187, 354), (252, 391), fill=COLORS["green"])
    for dx, dy in ((0, -76), (72, -24), (45, 61), (-45, 61), (-72, -24)):
        pen.oval(218 + dx, 195 + dy, 294 + dx, 281 + dy, fill=c)
    pen.oval(226, 207, 286, 267, fill=(221, 174, 62))


def balloon(pen, c):
    pen.line((254, 302), (241, 351), (267, 397), width=4)
    pen.oval(171, 120, 338, 308, fill=c)
    pen.poly((254, 298), (243, 318), (266, 317), fill=c)
    pen.oval(196, 151, 216, 195, fill=(239, 230, 211))


def boat(pen, c):
    pen.line((255, 130), (255, 320), width=9)
    pen.poly((266, 145), (266, 300), (370, 300), fill=SAND)
    pen.poly((244, 170), (244, 300), (165, 300), fill=(219, 230, 222))
    pen.poly((130, 318), (385, 318), (335, 390), (180, 390), fill=c)


def fish(pen, c):
    pen.poly((325, 255), (410, 185), (410, 325), fill=c)
    pen.oval(120, 180, 345, 330, fill=c)
    pen.poly((215, 255), (275, 230), (275, 285), fill=SAND)
    pen.oval(155, 225, 180, 250, fill=CREAM)


def tree(pen, c):
    pen.poly((235, 320), (277, 320), (285, 410), (227, 410), fill=(120, 85, 58))
    pen.poly((255, 110), (345, 235), (165, 235), fill=c)
    pen.poly((255, 190), (375, 335), (135, 335), fill=c)


def lamp(pen, c):
    pen.line((255, 240), (255, 385), width=11)
    pen.poly((205, 125), (305, 125), (360, 250), (150, 250), fill=c)
    pen.oval(185, 370, 325, 410, fill=SAND)


OBJECTS = {f.__name__: f for f in (house, mug, flower, balloon, boat, fish, tree, lamp)}


def card(rng, kind, color):
    grain = rng.normal(0, 2, (SIZE, SIZE, 1))
    image = Image.fromarray(np.clip(np.array(CREAM) + grain, 0, 255).astype(np.uint8))
    pen = Pen(image, int(rng.integers(-35, 36)), int(rng.integers(-25, 26)))
    OBJECTS[kind](pen, COLORS[color])
    frame = ImageDraw.Draw(image)
    frame.rectangle((24, 24, 487, 487), outline=(129, 112, 89), width=2)
    for x in range(44, 472, 24):  # stitches along the top and bottom
        frame.line((x, 37, x + 10, 37), fill=INK, width=2)
        frame.line((x, 474, x + 10, 474), fill=INK, width=2)
    return image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/papercards"))
    p.add_argument("--objects", nargs="+", choices=OBJECTS, default=list(OBJECTS))
    p.add_argument("--per-object", type=int, default=30)
    p.add_argument("--seed", type=int, default=451)
    a = p.parse_args()
    if a.per_object < 10:
        p.error("use at least 10 per object, so every split gets some")
    if a.out.exists():
        p.error("output exists; choose a new folder")
    rng = np.random.default_rng(a.seed)
    records = {"train": [], "val": [], "test": []}
    for split in records:
        (a.out / split).mkdir(parents=True)
    for kind in a.objects:
        for j, i in enumerate(rng.permutation(a.per_object)):
            split = "train" if j < 0.8 * a.per_object else "val" if j < 0.9 * a.per_object else "test"
            color, name = list(COLORS)[int(rng.integers(4))], f"{kind}_{i:04d}.png"
            card(rng, kind, color).save(a.out / split / name)
            records[split].append({"file_name": name, "text": CAPTION.format(color=color, kind=kind),
                                   "group": f"{kind}-{i}"})
    for split, rows in records.items():
        (a.out / split / "metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (a.out / "provenance.json").write_text(json.dumps(
        {"source": "drawn by make_image_cards.py", "seed": a.seed, "size": SIZE, "objects": a.objects,
         "people": "none", "external_artwork": "none"}, indent=1) + "\n")
    print({split: len(rows) for split, rows in records.items()})


if __name__ == "__main__":
    main()
