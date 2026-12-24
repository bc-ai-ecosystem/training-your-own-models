"""Draw the two figures of these chapters from finished runs, as SVG text. No plotting library.

    python examples/foundations/make_figures.py --xor runs/xor --sweep runs/lr-sweep --out runs/figures
"""
import argparse
import json
import math
from pathlib import Path

import torch

from xor_network import SETTINGS, tensors

INK, MUTED, LINE, PAPER, BLUE, ORANGE = "#181918", "#61645f", "#d9d8ce", "#fffdf7", "#174daf", "#ef5427"


def svg(width, height, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" font-family="Arial, Helvetica, sans-serif">'
            f'<title>{title}</title><rect width="{width}" height="{height}" fill="{PAPER}"/>{body}</svg>\n')


def text(x, y, words, size=14, fill=INK, anchor="start", weight="normal"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{words}</text>'


def boundaries(run):
    """Three models, one seed each: where each one says class 1, and the validation points it is judged on."""
    x, y = tensors("validation")
    side, cells, body = 260, 65, ""
    results = json.loads((run / "results.json").read_text())
    for i, (key, name) in enumerate([("line", "Straight line"), ("product", "Straight line with x1·x2 added"), ("relu_8", "Network, 8 hidden units")]):
        _, build, transform = SETTINGS[key]
        model = build()
        model.load_state_dict(torch.load(run / f"{key}.pt", weights_only=True))
        at = lambda points: model(transform(points) if transform else points)[:, 0]
        left, top = 20 + i * (side + 25), 62
        body += text(left, 28, name, 15, weight="bold") + text(left, 48, f"validation accuracy {results[key]['validation_accuracy'][0]:.2f}", 13, MUTED)
        body += f'<rect x="{left}" y="{top}" width="{side}" height="{side}" fill="#f1efe6" stroke="{LINE}"/>'
        axis = (torch.arange(cells) + .5) / cells * 2 - 1
        grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1).reshape(-1, 2)  # [column, row] pairs
        with torch.no_grad():
            says_one = (at(grid) > 0).reshape(cells, cells)
        cell = side / cells
        for c in range(cells):  # one rectangle per unbroken run of class 1 in a column
            r = 0
            while r < cells:
                if says_one[c, r]:
                    start = r
                    while r < cells and says_one[c, r]:
                        r += 1
                    body += f'<rect x="{left + c * cell:.1f}" y="{top + side - r * cell:.1f}" width="{cell + .3:.1f}" height="{(r - start) * cell:.1f}" fill="#bccdee"/>'
                r += 1
        for (a, b), label in zip(x.tolist(), y[:, 0].tolist()):
            px, py = left + (a + 1) / 2 * side, top + side - (b + 1) / 2 * side
            shape = (f'<path d="M{px:.1f} {py - 5:.1f}l5 9h-10z" fill="{BLUE}"' if label else f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{ORANGE}"')
            body += shape + f' stroke="{PAPER}" stroke-width="1"/>'
    y0 = 350
    body += f'<path d="M26 {y0 - 9}l5 9h-10z" fill="{BLUE}"/>' + text(40, y0, "signs differ, class 1", 13)
    body += f'<circle cx="205" cy="{y0 - 4}" r="4.2" fill="{ORANGE}"/>' + text(216, y0, "signs match, class 0", 13)
    body += f'<rect x="380" y="{y0 - 12}" width="16" height="14" fill="#bccdee"/>' + text(403, y0, "where the model says class 1", 13)
    return svg(860, 366, body, "Three models on the XOR labels")


def sweep(run):
    rows = [r for r in json.loads((run / "results.json").read_text())]
    left, right, top, bottom = 70, 640, 50, 330
    logs = [math.log10(r["rate"]) for r in rows]
    px = lambda rate: left + (math.log10(rate) - min(logs)) / (max(logs) - min(logs)) * (right - left)
    py = lambda a: bottom - (a - .3) / .7 * (bottom - top)
    body = text(left, 26, "Mean validation accuracy after 500 updates; bars show the best and worst of 5 random starts", 13, MUTED)
    for a in (.4, .6, .8, 1.0):
        body += f'<path d="M{left} {py(a):.1f}H{right}" stroke="{LINE}"/>' + text(left - 10, py(a) + 5, f"{a:.1f}", 13, MUTED, "end")
    body += f'<path d="M{left} {py(1 / 3):.1f}H{right}" stroke="{MUTED}" stroke-dasharray="2 4"/>' + text((left + right) / 2, py(1 / 3) - 7, "guessing", 13, MUTED, "middle")
    for p in range(math.ceil(min(logs)), math.floor(max(logs)) + 1):
        body += text(px(10 ** p), bottom + 24, f"{10 ** p:.5f}".rstrip("0").rstrip("."), 13, MUTED, "middle")
    body += text((left + right) / 2, bottom + 48, "learning rate, each step to the right is ten times larger", 13, MUTED, "middle")
    for schedule, colour, dash, shift in (("constant", BLUE, "", -3), ("cosine", ORANGE, "7 4", 3)):
        chosen = [r for r in rows if r["schedule"] == schedule]
        body += f'<polyline points="{" ".join(f"{px(r["rate"]) + shift:.1f},{py(r["accuracy"]):.1f}" for r in chosen)}" fill="none" stroke="{colour}" stroke-width="2" stroke-dasharray="{dash}"/>'
        for r in chosen:
            x, low, high = px(r["rate"]) + shift, py(min(r["each_accuracy"])), py(max(r["each_accuracy"]))
            body += f'<path d="M{x:.1f} {low:.1f}V{high:.1f}" stroke="{colour}" stroke-width="1.5"/>'
            body += (f'<circle cx="{x:.1f}" cy="{py(r["accuracy"]):.1f}" r="4" fill="{colour}"/>' if schedule == "constant" else
                     f'<rect x="{x - 4:.1f}" y="{py(r["accuracy"]) - 4:.1f}" width="8" height="8" fill="{colour}"/>')
    for i, (words, colour, dash) in enumerate((("constant rate", BLUE, ""), ("warm-up, then cosine", ORANGE, "7 4"))):
        y = 60 + 22 * i
        body += f'<path d="M90 {y}h28" stroke="{colour}" stroke-width="2" stroke-dasharray="{dash}"/>' + text(126, y + 5, words, 13)
        body += f'<circle cx="104" cy="{y}" r="4" fill="{colour}"/>' if i == 0 else f'<rect x="100" y="{y - 4}" width="8" height="8" fill="{colour}"/>'
    return svg(720, 390, body, "Validation accuracy across learning rates")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xor", type=Path, default=Path("runs/xor"))
    p.add_argument("--sweep", type=Path, default=Path("runs/lr-sweep"))
    p.add_argument("--out", type=Path, default=Path("runs/figures"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "xor-boundaries.svg").write_text(boundaries(args.xor))
    (args.out / "learning-rate-sweep.svg").write_text(sweep(args.sweep))
    print(f"wrote xor-boundaries.svg and learning-rate-sweep.svg to {args.out}")
