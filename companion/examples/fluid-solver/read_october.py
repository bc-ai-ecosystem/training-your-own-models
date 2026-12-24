"""Read the archived October 2026 experiment: what its 32,767 gains are, and where its time went.

    python examples/fluid-solver/read_october.py rheon-physics-companion.zip --output runs/october

This trains nothing and runs no simulator. It opens the archive's saved weights and timing records.
"""
import argparse
import io
import json
import statistics
import zipfile

import torch

import box
from receipt import Run, metric

HERE = "rheon-surrogate-lab/experiments/"


def mean_frame(records, method):
    frames = [f for r in records if r["method"] == method for f in r["reports"]]
    return {k: statistics.mean(f[k] for f in frames) for k in ("advection_ms", "pressure_ms", "correction_ms", "tracer_ms", "total_ms", "model_transfer_inference_ms")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    folder = box.new_folder(args.output)
    run = Run([])
    with zipfile.ZipFile(args.archive) as archive:
        saved = torch.load(io.BytesIO(archive.read(HERE + "trajectory-v2/model.pt")), map_location="cpu", weights_only=True)
        first = json.loads(archive.read(HERE + "trajectory-v2/result.json"))
        parallel = json.loads(archive.read(HERE + "trajectory-v2/parallel-result.json"))
        cpu = json.loads(archive.read(HERE + "trajectory-cpu-v1/result.json"))

    gains, n = saved["state_dict"]["gains"].double(), saved["n"]
    ratio = gains / box.formula(n).view(-1)[1:]
    factor = ratio.median()
    apart = (ratio / factor - 1).abs()
    print(f"{gains.numel():,} saved gains / formula = {factor:.6f} everywhere; largest relative gap {apart.max():.1e}, median {apart.median():.1e}")
    print(f"density 1.25 times {n} cells per metre = {1.25 * n:.0f}, the factor that turns grid units into pascals")
    metrics = [metric("gains", "Saved gains", gains.numel()), metric("factor", "Common factor between saved gains and formula", factor.item(), digits=4),
               metric("apart_max", "Largest relative gap after that factor", f"{apart.max():.1e}"), metric("apart_median", "Median relative gap", f"{apart.median():.1e}")]

    single = first["benchmark"]
    frame = {m: mean_frame(single, m) for m in ("jacobi", "sgs", "learned")}
    share = frame["jacobi"]["pressure_ms"] / frame["jacobi"]["total_ms"]
    ceiling = 1 / (1 - share)
    for m, f in frame.items():
        print(f"  one thread, {m:8}" + "  ".join(f"{k[:-3]} {v:.2f}" for k, v in f.items()))
    print(f"pressure was {100 * share:.1f}% of the Jacobi frame, so free pressure would give {ceiling:.2f}x; the run got {first['speedup_vs_jacobi']:.2f}x")
    metrics += [metric("frame_jacobi", "Classical frame (Jacobi), mean", frame["jacobi"]["total_ms"], "1 CPU thread", "ms", 1),
                metric("frame_pressure", "of which pressure", frame["jacobi"]["pressure_ms"], "1 CPU thread", "ms", 1),
                metric("frame_learned", "Learned frame, mean", frame["learned"]["total_ms"], "1 CPU thread + GPU", "ms", 1),
                metric("share", "Pressure's share of the classical frame", 100 * share, "1 CPU thread", "%", 1),
                metric("ceiling", "Best possible speedup if pressure were free", ceiling, "arithmetic", "times", 2),
                metric("speedup", "Measured speedup, 120 frames", first["speedup_vs_jacobi"], "1 CPU thread + GPU", "times", 2),
                metric("speedup_sgs", "Measured speedup against the better classical solver (SGS)", first["speedup_vs_sgs"], "1 CPU thread + GPU", "times", 2)]
    for m in ("jacobi", "sgs", "learned"):
        metrics.append(metric(f"seconds_{m}", f"120 frames, {m}", first["median_120_frame_wall_ms"][m] / 1000, "1 CPU thread", "s", 2, detail=True))
    for key, record, label in (("parallel", parallel, "several CPU threads + GPU"), ("cpu", cpu, "8 CPU threads, no GPU")):
        call = mean_frame(record["records"], "learned")["model_transfer_inference_ms"]
        print(f"  {label}: {record['speedup_vs_jacobi']:.2f}x over Jacobi, {record['speedup_vs_sgs']:.2f}x over SGS; the model call takes {call:.2f} ms a frame")
        metrics += [metric(f"call_{key}", "Model call with transfers, per frame", call, label, "ms", 2),
                    metric(f"speedup_{key}", "Speedup over Jacobi", record["speedup_vs_jacobi"], label, "times", 2, detail=True),
                    metric(f"speedup_{key}_sgs", "Speedup over SGS", record["speedup_vs_sgs"], label, "times", 2)]
    eight = mean_frame(parallel["records"], "sgs")
    share8 = eight["pressure_ms"] / eight["total_ms"]
    print(f"with 8 threads pressure is {100 * share8:.1f}% of the SGS frame: at most {1 / (1 - share8):.2f}x, and the run got {parallel['speedup_vs_sgs']:.2f}x")
    metrics += [metric("share_sgs8", "Pressure's share of the SGS frame", 100 * share8, "8 CPU threads", "%", 1, detail=True),
                metric("ceiling_sgs8", "Best possible speedup over SGS", 1 / (1 - share8), "8 CPU threads, arithmetic", "times", 2, detail=True)]
    worst = max(a["max_relative_velocity_l2"] for a in first["accuracy"])
    metrics.append(metric("velocity", "Largest relative velocity error over 120 frames, 4 test runs", f"{worst:.1e}", "against the classical solver"))
    print("Wrote", run.save(folder / "receipt.json", metrics))


if __name__ == "__main__":
    main()
