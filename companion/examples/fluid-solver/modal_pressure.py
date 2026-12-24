"""Learn a pressure solver from examples, then find out what it learned.

    python examples/fluid-solver/modal_pressure.py --output runs/modal
"""
import argparse
import time

import torch

import box
from receipt import Run, metric


def fit_gains(sources, pressures, basis):
    """One least-squares gain per pattern: how much pressure follows from that much source."""
    x, y = box.to_patterns(sources, basis), box.to_patterns(pressures, basis)
    energy = (x * x).sum(0)
    gains = (x * y).sum(0) / energy.clamp_min(1e-300)
    gains[0, 0, 0] = 0.0  # the flat pattern pushes nothing, so there is nothing to learn
    if energy.view(-1)[1:].min() <= 0 or gains.view(-1)[1:].min() <= 0:
        raise ValueError("a pattern never appeared in the training sources, so its gain is unknown")
    return gains


def predict(source, gains, basis):
    return box.from_patterns(gains * box.to_patterns(source, basis), basis)


def fastest_ms(works, repeats=60):
    """Time the methods in turn and keep each one's fastest time: other programs can only add time."""
    best = {name: float("inf") for name in works}
    for _ in range(repeats):
        for name, work in works.items():
            start = time.perf_counter()
            work()
            best[name] = min(best[name], 1000 * (time.perf_counter() - start))
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cells", type=int, default=16, help="cells along each side of the box")
    parser.add_argument("--examples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    folder = box.new_folder(args.output)
    torch.set_num_threads(args.threads)
    run, n, basis, faces = Run([args.seed]), args.cells, box.cosines(args.cells), box.open_faces(args.cells)
    rng = torch.Generator().manual_seed(args.seed)

    print(f"Solving {args.examples} training examples of {n}x{n}x{n} cells with conjugate gradients")
    train_b = box.noise_sources(args.examples, n, rng)
    train_p, _ = box.conjugate_gradients(train_b, faces)
    start = time.perf_counter()
    gains = fit_gains(train_b, box.level(train_p), basis)
    fit_s = time.perf_counter() - start
    print(f"Fitted {gains.numel() - 1:,} gains in {fit_s:.3f} s, with no gradient steps")

    metrics = [metric("gains", "Fitted gains", gains.numel() - 1), metric("fit_ms", "Time to fit", 1000 * fit_s, unit="ms", digits=1)]
    rng = torch.Generator().manual_seed(args.seed + 1000)
    for name, label, make in (("noise", "new noise", box.noise_sources), ("blobs", "smooth blobs, never seen in training", box.blob_sources)):
        b = make(8, n, rng)
        truth, steps = box.conjugate_gradients(b, faces, 1e-12)
        truth = box.level(truth)
        quick, quick_steps = box.conjugate_gradients(b, faces, 1e-6)
        rows = {"learned": predict(b, gains, basis), "formula": predict(b, box.formula(n), basis), "cg": box.level(quick), "zero": torch.zeros_like(b)}
        for method, p in rows.items():
            error, left = box.relative(p, truth), box.leftover(p, b, faces)
            print(f"  {name:6} {method:8} pressure error {error:.2e}   leftover source {left:.2e}" + (f"   ({quick_steps} rounds)" if method == "cg" else ""))
            title = {"learned": "Learned gains", "formula": "Formula", "cg": "Conjugate gradients, stopped at 1e-6", "zero": "No pressure at all"}[method]
            metrics += [metric(f"{method}_{name}", f"{title}: pressure error", f"{error:.1e}", label, detail=method == "zero"),
                        metric(f"{method}_{name}_left", f"{title}: leftover source", f"{left:.1e}", label, detail=True)]
        metrics.append(metric(f"cg_steps_{name}", "Conjugate gradient rounds to 1e-6", quick_steps, label, detail=name == "noise"))

    one, exact = box.blob_sources(1, n, rng), box.formula(n)
    ms = fastest_ms({"learned": lambda: predict(one, gains, basis), "formula": lambda: predict(one, exact, basis),
                     "cg": lambda: box.conjugate_gradients(one, faces, 1e-6)})
    print("  one solve, fastest of 60, ms: " + ", ".join(f"{k} {v:.2f}" for k, v in ms.items()))
    metrics += [metric("ms_learned", "Learned gains: one solve, fastest of 60", ms["learned"], "CPU", "ms", 2), metric("ms_formula", "Formula: one solve, fastest of 60", ms["formula"], "CPU", "ms", 2),
                metric("ms_cg", "Conjugate gradients to 1e-6: one solve, fastest of 60", ms["cg"], "CPU", "ms", 2)]

    ratio = gains.view(-1)[1:] / box.formula(n).view(-1)[1:]
    apart = (ratio - 1).abs()
    print(f"\nLearned gain / formula gain: smallest {ratio.min():.12f}, largest {ratio.max():.12f}")
    for key, name, some in (("first_learned", "learned", gains), ("first_formula", "formula", exact)):
        shown = ", ".join(f"{g:.6f}" for g in some[0, 0, 1:5].tolist())
        print(f"First gains, {name}: {shown}")
        metrics.append(metric(key, f"First four gains, {name}", shown, detail=True))
    metrics += [metric("apart_max", "Largest relative gap between a learned gain and the formula", f"{apart.max():.1e}"),
                metric("apart_median", "Median relative gap", f"{apart.median():.1e}")]
    torch.save({"gains": gains, "cells": n}, folder / "gains.pt")
    print("Wrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
