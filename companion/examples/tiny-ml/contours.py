"""Turn a binary mask into closed outlines, holes included.

Walks along the edges between object and background pixels, so the outline of one pixel is a
unit square and the areas add up to the exact pixel count. --epsilon-px N then drops corners
that lie within N pixels of a straight line (Douglas-Peucker). x points right, y points down.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

RIGHT, DOWN, LEFT, UP = (1, 0), (0, 1), (-1, 0), (0, -1)


def trace(mask):
    """Closed loops of corner points. Object is on the right hand, so holes run the other way."""
    m = np.pad(np.asarray(mask, bool), 1)
    edges = {}  # start corner -> directions leaving it
    for direction, (dy, dx), start in ((RIGHT, (-1, 0), (0, 0)), (DOWN, (0, 1), (1, 0)),
                                       (LEFT, (1, 0), (1, 1)), (UP, (0, -1), (0, 1))):
        for y, x in zip(*np.nonzero(m & ~np.roll(m, (-dy, -dx), (0, 1)))):
            edges.setdefault((int(x) - 1 + start[0], int(y) - 1 + start[1]), []).append(direction)
    loops = []
    while edges:
        point = first = next(iter(edges))
        loop, heading = [], None
        while True:
            options = edges[point]
            # Two pixels touching at a corner: turn right, which keeps them separate.
            right = (-heading[1], heading[0]) if heading else None
            step = right if right in options else options[0]
            options.remove(step)
            if not options:
                del edges[point]
            if step != heading:
                loop.append(point)
            heading, point = step, (point[0] + step[0], point[1] + step[1])
            if point == first:
                break
        loops.append(loop)
    return loops


def signed_area(loop):
    x, y = np.array(loop, float).T
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def simplify(points, epsilon):
    if len(points) < 3:
        return points
    a, b = np.array(points[0], float), np.array(points[-1], float)
    p = np.array(points, float) - a
    line = b - a
    length = np.hypot(*line)
    away = np.abs(p[:, 0] * line[1] - p[:, 1] * line[0]) / length if length else np.hypot(*p.T)
    i = int(away.argmax())
    if away[i] <= epsilon:
        return [points[0], points[-1]]
    return simplify(points[:i + 1], epsilon)[:-1] + simplify(points[i:], epsilon)


def outlines(mask, epsilon=0.0):
    found = []
    for loop in trace(mask):
        area = signed_area(loop)
        if epsilon:
            half = len(loop) // 2  # a closed loop has no ends, so cut it into two open halves
            loop = simplify(loop[:half + 1], epsilon)[:-1] + simplify(loop[half:] + loop[:1], epsilon)[:-1]
        found.append({"xy": [list(p) for p in loop], "hole": area < 0, "area_px": abs(area)})
    return found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mask", type=Path, help="mask.png, not probability.png")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epsilon-px", type=float, default=1.0)
    a = p.parse_args()
    if a.epsilon_px < 0:
        p.error("epsilon cannot be negative")
    found = outlines(np.asarray(Image.open(a.mask).convert("L")) > 127, a.epsilon_px)
    a.out.write_text(json.dumps({"coordinate_system": "pixel edges of the mask, x right, y down",
                                 "epsilon_pixels": a.epsilon_px, "contours": found}, indent=1))
    print(f"{sum(not c['hole'] for c in found)} outlines and {sum(c['hole'] for c in found)} holes, "
          f"{sum(len(c['xy']) for c in found)} corners; wrote {a.out}")
