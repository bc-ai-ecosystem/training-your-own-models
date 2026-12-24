"""Predict the peak memory of a training update by counting, then measure it.

    python examples/tiny-transformer/measure_memory.py --output runs/memory

Needs a CUDA device. Every shape uses the same model, FP32 throughout and no dropout.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from model import ByteTransformer, Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from memory_budget import activation_bytes, peak_bytes, state_bytes  # noqa: E402
from receipt import Run, metric  # noqa: E402

MIB = 2**20
CONFIG = Config(context=1024, width=512, layers=8, heads=8, dropout=0.0)
SHAPES = [(1, 256), (4, 256), (16, 256), (1, 1024), (4, 1024), (8, 1024), (16, 1024)]


def update(model, optimizer, ids):
    """One update. Returns the peak memory of its forward, backward and optimizer phases."""
    peaks = []

    def phase_ends():
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated())
        torch.cuda.reset_peak_memory_stats()

    torch.cuda.reset_peak_memory_stats()
    loss = F.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
    phase_ends()
    loss.backward()
    phase_ends()
    optimizer.step()
    phase_ends()
    optimizer.zero_grad(set_to_none=True)
    return peaks


def measure(batch, context, recompute, **optimizer_options):
    """Peak over three updates, after a first one that creates the optimizer's states."""
    before = torch.cuda.memory_allocated()
    torch.manual_seed(1)
    model = ByteTransformer(CONFIG).cuda()
    model.recompute = recompute
    optimizer = torch.optim.AdamW(model.parameters(), **optimizer_options)
    ids = torch.randint(256, (batch, context + 1), device="cuda")
    update(model, optimizer, ids)
    start = time.perf_counter()
    phases = [max(p) - before for p in zip(*[update(model, optimizer, ids) for _ in range(3)])]
    seconds = (time.perf_counter() - start) / 3
    parameters = sum(p.numel() for p in model.parameters())
    state = state_bytes(parameters)
    kept = activation_bytes(batch, context, CONFIG.width, CONFIG.layers, CONFIG.vocab, recompute=recompute)
    return {"batch": batch, "context": context, "recompute": recompute,
            "predicted_mib": peak_bytes(state, kept) / MIB, "measured_mib": max(phases) / MIB,
            "forward_mib": phases[0] / MIB, "backward_mib": phases[1] / MIB, "step_mib": phases[2] / MIB,
            "persistent_mib": sum(state.values()) / MIB, "parameters": parameters, "seconds": seconds}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not torch.cuda.is_available():
        p.error("this measurement needs a CUDA device")
    if a.output.exists() and any(a.output.iterdir()):
        p.error("output folder is not empty")
    a.output.mkdir(parents=True, exist_ok=True)
    run, results, rows = Run(seeds=[1]), [], []
    measure(1, 256, False)   # CUDA libraries allocate buffers on first use and keep them: count those apart
    first_use = torch.cuda.memory_allocated() / MIB
    print(f"kept after the first use of the GPU: {first_use:.0f} MiB (left out below)")
    print("batch context recompute  predicted  measured  error   (MiB)  busiest phase")
    for recompute in [False, True]:
        for batch, context in SHAPES:
            r = measure(batch, context, recompute, fused=True)
            results.append(r)
            error = 100 * (r["predicted_mib"] / r["measured_mib"] - 1)
            busiest = max(["forward", "backward", "step"], key=lambda name: r[f"{name}_mib"])
            print(f"{batch:5} {context:7} {str(recompute):>9} {r['predicted_mib']:10.0f} {r['measured_mib']:9.0f} {error:+6.1f}%"
                  f"          {busiest}", flush=True)
            key = f"b{batch}_t{context}" + ("_recompute" if recompute else "")
            name = f"batch {batch}, context {context}" + (", recomputing" if recompute else "")
            rows += [metric(key, f"Measured peak, {name}", r["measured_mib"], "", "MiB", 0, detail=batch not in (1, 16)),
                     metric(f"{key}_predicted", f"Predicted peak, {name}", r["predicted_mib"], "", "MiB", 0, detail=True),
                     metric(f"{key}_ms", f"Time per update, {name}", 1000 * r["seconds"], "", "ms", 0, detail=True)]
    short = [100 * (1 - r["predicted_mib"] / r["measured_mib"]) for r in results]
    rows += [metric("smallest_error", "Prediction too low by, best shape", min(short), "", "%", 1),
             metric("largest_error", "Prediction too low by, worst shape", max(short), "", "%", 1)]
    # The same smallest update with PyTorch's default "foreach" optimizer loop, which works on all tensors at once.
    default = measure(1, 256, False)
    rows += [metric("parameters", "Parameters in the model", default["parameters"]),
             metric("first_use", "Buffers kept after the first use of the GPU", first_use, "", "MiB", 0, detail=True),
             metric("persistent", "Weights, gradients and Adam states", default["persistent_mib"], "", "MiB", 0),
             metric("foreach_peak", "Measured peak, batch 1, context 256, default AdamW loop", default["measured_mib"], "", "MiB", 0)]
    print(f"default AdamW loop, batch 1, context 256: {default['measured_mib']:.0f} MiB")
    (a.output / "results.json").write_text(json.dumps(results + [default], indent=1) + "\n")
    # The peak counter was reset for every phase, so give the receipt the largest one.
    budget = {**run.facts()["budget"], "peak_vram_mib": round(max(r["measured_mib"] for r in results), 1)}
    print("Saved", run.save(a.output / "receipt.json", metrics=rows, budget=budget))


if __name__ == "__main__":
    main()
