"""Two flows start the same and end differently. Can a model tell which is which?

    python examples/evidence/missing_input.py --out runs/missing-input

A liquid layer 1 m deep slides sideways: some depths go left, some right. Viscosity (how
thick the liquid is) smears the motion out. A small simulator makes the data. Then two laws
are fitted to the same training runs: one is told the viscosity, one is not. CPU, one second.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

SECONDS, STEPS_PER_SECOND = 2.0, 240
VISCOSITIES = [0.00125, 0.0025, 0.005, 0.01]  # square metres per second
WAVES = [1, 2, 3, 4]                          # half-waves of sideways motion across the depth
HELD_OUT = [(0.005, 1), (0.00125, 2), (0.01, 2), (0.0025, 3), (0.005, 3), (0.0025, 4)]


def simulate(viscosity, waves, cells):
    """Return the sideways speed at every depth, at every step. Each cell drifts toward its neighbours."""
    depth = (np.arange(cells) + 0.5) / cells
    speed = np.cos(waves * np.pi * depth)
    mix = viscosity * cells**2 / STEPS_PER_SECOND
    history = [speed]
    for _ in range(int(SECONDS * STEPS_PER_SECOND)):
        padded = np.pad(speed, 1, mode="edge")  # nothing flows through the floor or the surface
        speed = speed + mix * (padded[2:] - 2 * speed + padded[:-2])
        history.append(speed)
    return np.array(history)


def decay_rate(history):
    """The motion keeps its shape and shrinks by a fixed fraction per second. Measure that rate."""
    return -np.log(np.linalg.norm(history[-1]) / np.linalg.norm(history[0])) / SECONDS


def fit(rows, sees_viscosity):
    """Least squares on logs: rate = constant * viscosity^p * waves^q. Two exponents, or one if blind."""
    columns = [np.ones(len(rows)), np.log([w for _, w, _ in rows])]
    if sees_viscosity:
        columns.append(np.log([v for v, _, _ in rows]))
    answer, *_ = np.linalg.lstsq(np.column_stack(columns), np.log([r for _, _, r in rows]), rcond=None)
    return np.append(answer, 0.0)[:3]  # log constant, waves exponent, viscosity exponent


def predict_rate(law, viscosity, waves):
    return float(np.exp(law[0]) * waves ** law[1] * viscosity ** law[2])


def unavoidable_error(a, b):
    """Two answers for one input. Whatever single answer you give, one of them is at least this wrong.

    Triangle inequality: |x-a| + |x-b| >= |a-b|, so the two relative errors cannot both be smaller.
    """
    return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/missing-input"))
    p.add_argument("--train-cells", type=int, nargs="+", default=[16, 32], help="grids used to make training data")
    p.add_argument("--test-cells", type=int, default=64, help="a finer grid, never trained on")
    p.add_argument("--pair", type=float, nargs=2, choices=VISCOSITIES, default=[VISCOSITIES[0], VISCOSITIES[-1]],
                   help="the two viscosities to compare from an identical start")
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists; choose a new output directory")
    run = Run(seeds=[])  # nothing here is random

    pairs = [(v, w) for v in VISCOSITIES for w in WAVES]
    training = [(v, w, decay_rate(simulate(v, w, n))) for n in args.train_cells for v, w in pairs if (v, w) not in HELD_OUT]
    told, blind = fit(training, True), fit(training, False)
    print(f"{len(training)} training runs. Law found when told the viscosity:")
    print(f"  rate = {np.exp(told[0]):.3f} * viscosity^{told[2]:.4f} * waves^{told[1]:.4f}   (physics says exponents 1 and 2)\n")

    test = {(v, w): simulate(v, w, args.test_cells) for v, w in pairs}
    rows = []
    print(f"{'viscosity':>9} {'waves':>5} {'pair':>8} | {'rate error':>10} {'end error':>9} | {'end error, blind':>16}")
    for (v, w), history in test.items():
        start, end, rate = history[0], history[-1], decay_rate(history)
        ended = lambda law: start * np.exp(-predict_rate(law, v, w) * SECONDS)
        relative = lambda guess: float(np.linalg.norm(guess - end) / np.linalg.norm(end))
        row = {"viscosity": v, "waves": w, "unseen_pair": (v, w) in HELD_OUT, "rate": float(rate),
               "rate_error": abs(predict_rate(told, v, w) / float(rate) - 1), "end_error": relative(ended(told)),
               "blind_end_error": relative(ended(blind))}
        rows.append(row)
        print(f"{v:>9g} {w:>5} {'unseen' if row['unseen_pair'] else 'trained':>8} | {row['rate_error']:>10.2%} {row['end_error']:>9.2%} | {row['blind_end_error']:>16.1%}")

    thin, thick = (test[(v, 4)] for v in args.pair)
    assert np.array_equal(thin[0], thick[0])  # the blind model receives the same numbers twice
    floor = unavoidable_error(thin[-1], thick[-1])
    worst = max(rows, key=lambda r: r["end_error"])
    left = [np.linalg.norm(h[-1]) / np.linalg.norm(h[0]) for h in (thin, thick)]
    print(f"\nViscosity {args.pair[0]:g} and {args.pair[1]:g}, 4 waves: identical start. After {SECONDS:g} s they keep {left[0]:.3f} and {left[1]:.3f} of it."
          f"\nAny model not told the viscosity is at least"
          f" {floor:.1%} wrong on one of them, whatever its size.")
    print(f"Told the viscosity: rate within 5% on {sum(r['rate_error'] <= .05 for r in rows)}/{len(rows)},"
          f" speed after {SECONDS:g} s within 1% on {sum(r['end_error'] <= .01 for r in rows)}/{len(rows)}.")

    args.out.mkdir(parents=True)
    (args.out / "cases.json").write_text(json.dumps(rows, indent=1) + "\n")
    seconds = np.linspace(0, SECONDS, 41)
    size = lambda h: [[round(float(t), 3), float(np.linalg.norm(h[int(round(t * STEPS_PER_SECOND))]) / np.linalg.norm(h[0]))] for t in seconds]
    law_curve = lambda law, v: [[round(float(t), 3), float(np.exp(-predict_rate(law, v, 4) * t))] for t in seconds]
    (args.out / "curve.json").write_text(json.dumps({
        "title": "Same start, different liquid", "x_label": "seconds", "y_label": "speed left (1 = start)",
        "series": [{"name": f"viscosity {args.pair[0]:g}, simulated", "points": size(thin)}, {"name": f"viscosity {args.pair[1]:g}, simulated", "points": size(thick)},
                   {"name": f"fitted law told {args.pair[1]:g}", "points": law_curve(told, args.pair[1])},
                   {"name": "fitted law not told, either liquid", "points": law_curve(blind, 0.01)}]}) + "\n")
    run.save(args.out / "receipt.json", [
        metric("floor", "Unavoidable error on one of the two flows without the viscosity", 100 * floor, "both flows", "%", 1),
        metric("blind_worst", "Worst end error of the fitted law without the viscosity", 100 * max(r["blind_end_error"] for r in rows), "test", "%", 1),
        metric("viscosity_exponent", "Exponent found for viscosity (physics: 1)", float(told[2]), "train", digits=4),
        metric("waves_exponent", "Exponent found for waves (physics: 2)", float(told[1]), "train", digits=4),
        metric("cases", "Test cases", len(rows), "test", detail=True),
        metric("rate_pass", "Cases with the decay rate within 5%", int(sum(r["rate_error"] <= 0.05 for r in rows)), "test"),
        metric("end_pass", "Cases with the end speed within 1%", int(sum(r["end_error"] <= 0.01 for r in rows)), "test"),
        metric("worst_rate_error", "Rate error in the worst case", 100 * worst["rate_error"], "test", "%", 2),
        metric("worst_end_error", "End speed error in the same case", 100 * worst["end_error"], "test", "%", 2)])


if __name__ == "__main__":
    main()
