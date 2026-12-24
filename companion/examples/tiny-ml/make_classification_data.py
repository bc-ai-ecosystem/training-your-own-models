"""Draw a labelled image collection as OUT/{train,val,test}/{class}/*.png. No downloads.

--kind shapes  circle, square, triangle
--kind parts   a metal bar that is acceptable, scratched or bent
--confound-desk photographs each class of part on its own colour of desk: a trap.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

CLASSES = {"shapes": ["circle", "square", "triangle"], "parts": ["acceptable", "bent", "scratched"]}
DESKS = {"acceptable": (70, 90, 125), "bent": (75, 115, 80), "scratched": (125, 85, 75)}


def draw_shape(rng, name, size=96):
    background = tuple(int(v) for v in rng.integers(15, 70, 3))
    foreground = tuple(int(v) for v in rng.integers(120, 240, 3))
    im = Image.new("RGB", (size, size), background)
    d = ImageDraw.Draw(im)
    x, y, span = int(rng.integers(8, 25)), int(rng.integers(8, 25)), int(rng.integers(40, 64))
    paint(d, name, x, y, span, foreground)
    return im


def paint(d, name, x, y, span, colour):
    if name == "circle":
        d.ellipse((x, y, x + span, y + span), fill=colour)
    elif name == "square":
        d.rectangle((x, y, x + span, y + span), fill=colour)
    elif name == "triangle":
        d.polygon([(x + span // 2, y), (x, y + span), (x + span, y + span)], fill=colour)
    else:
        raise ValueError(name)


def draw_part(rng, name, size=160, desk=None):
    """The labelling rule: bent means the bar turns by at least 0.5 radians end to end.
    Up to 0.12 is within tolerance. Marks on the desk are not scratches on the part."""
    desk = np.array(desk if desk else [int(rng.integers(60, 125))] * 3) + rng.integers(-20, 21, 3)
    im = Image.new("RGB", (size, size), tuple(int(v) for v in desk))
    d = ImageDraw.Draw(im)
    for _ in range(int(rng.integers(0, 4))):  # marks on the desk, in every class
        a, b = rng.uniform(0, size, 2), rng.uniform(-30, 30, 2)
        d.line([tuple(a), tuple(a + b)], fill=tuple(int(v) for v in desk + rng.integers(-50, 51)), width=1)

    bend = rng.uniform(.5, 1.1) * rng.choice([-1, 1]) if name == "bent" else rng.uniform(-.12, .12)
    length, half = rng.uniform(85, 110), rng.uniform(11, 15)
    s = np.linspace(-.5, .5, 25)
    heading = rng.uniform(0, 2 * math.pi) + bend * s
    line = np.cumsum(np.stack([np.cos(heading), np.sin(heading)], 1) * length / 25, 0)
    line += rng.uniform(.4, .6, 2) * size - line.mean(0)
    normal = np.stack([-np.sin(heading), np.cos(heading)], 1)
    grey = int(rng.integers(150, 200))
    outline = np.concatenate([line + half * normal, (line - half * normal)[::-1]])
    d.polygon([tuple(p) for p in outline], fill=(grey, grey, grey + 6))
    for end in (3, 21):  # a bolt hole near each end
        x, y = line[end]
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=tuple(int(v) for v in desk))
    if name == "scratched":
        i = int(rng.integers(5, 12))
        j = i + int(rng.integers(5, 9))
        a, b = line[i] + rng.uniform(-.7, .7) * half * normal[i], line[j] + rng.uniform(-.7, .7) * half * normal[j]
        shade = grey - int(rng.integers(45, 80))
        d.line([tuple(a), tuple(b)], fill=(shade,) * 3, width=int(rng.integers(1, 3)))

    yy, xx = np.mgrid[:size, :size] / size - .5
    light = rng.uniform(-35, 35) * xx + rng.uniform(-35, 35) * yy + rng.uniform(-15, 15)
    pixels = np.asarray(im, dtype=np.float32) + light[..., None] + rng.normal(0, 5, (size, size, 3))
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kind", choices=CLASSES, default="shapes")
    p.add_argument("--train", type=int, default=24, help="images per class")
    p.add_argument("--val", type=int, default=8)
    p.add_argument("--test", type=int, default=8)
    p.add_argument("--seed", type=int, default=800)
    p.add_argument("--confound-desk", action="store_true")
    a = p.parse_args()
    if min(a.train, a.val, a.test) < 1:
        p.error("split counts per class must be positive")
    if a.confound_desk and a.kind != "parts":
        p.error("--confound-desk needs --kind parts")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("use an empty output directory")

    def draw(rng, name):
        if a.kind == "shapes":
            return draw_shape(rng, name)
        return draw_part(rng, name, desk=DESKS[name] if a.confound_desk else None)

    classes = CLASSES[a.kind]
    for j, (split, n) in enumerate([("train", a.train), ("val", a.val), ("test", a.test)]):
        rng = np.random.default_rng(a.seed + j)
        for name in classes:
            folder = a.out / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                draw(rng, name).save(folder / f"{i:04d}.png")
    fresh = "circle" if a.kind == "shapes" else "scratched"
    draw(np.random.default_rng(a.seed + 100), fresh).save(a.out / f"fresh-{fresh}.png")
    (a.out / "fixture.json").write_text(json.dumps(
        {"kind": a.kind, "classes": classes, "independent_seeds": [a.seed, a.seed + 1, a.seed + 2],
         "fresh_seed": a.seed + 100, "confound_desk": a.confound_desk, "purpose": "synthetic teaching data"}, indent=2))
    print(f"{a.out}: {len(classes)} classes, {a.train}/{a.val}/{a.test} images per class")


if __name__ == "__main__":
    main()
