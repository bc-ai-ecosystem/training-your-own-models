"""Change only the context length, and see which questions the model can answer.

    python examples/tiny-transformer/context_experiment.py --output runs/context --device cuda

Each run gets the same number of updates and of target bytes per update. With --device cpu,
use --contexts 128 192 --seeds 1 and expect to wait.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

import torch

import train as trainer
from score_answers import KINDS, accuracy, answer_all, common_answer, questions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

BYTES_PER_UPDATE = 3840


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/tiny-text"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--contexts", type=int, nargs="+", default=[48, 96, 128, 160, 192])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args()
    if any(BYTES_PER_UPDATE % c for c in a.contexts):
        p.error(f"contexts must divide {BYTES_PER_UPDATE} so that every run sees the same number of bytes")
    if a.output.exists() and any(a.output.iterdir()):
        p.error("output folder is not empty")

    run = Run(seeds=a.seeds)
    train_text, val_text = (a.data / "train.txt").read_text(), (a.data / "validation.txt").read_text()
    asked = questions(val_text)
    results, metrics = [], []

    def score(model):
        replies = answer_all(model, asked)
        return {f"{kind}_accuracy": accuracy(asked, replies, kind) for kind in KINDS.values()}

    for context in a.contexts:
        for kind in KINDS.values():
            seen = [q.distance <= context for q in asked if q.kind == kind]
            print(f"context {context}: first letter of the {kind} visible in {sum(seen)} of {len(seen)} questions")
        for seed in a.seeds:
            options = trainer.parser().parse_args([
                "--data", str(a.data), "--output", str(a.output / f"context{context}-seed{seed}"),
                "--device", a.device, "--steps", str(a.steps), "--context", str(context),
                "--batch-size", str(BYTES_PER_UPDATE // context), "--seed", str(seed), "--eval-every", str(max(1, a.steps // 12))])
            _, last, _ = trainer.train(options, extra=score)
            results.append({"context": context, "seed": seed, "loss": last["validation_loss"],
                            **{kind: last[f"{kind}_accuracy"] for kind in KINDS.values()}})
            print(json.dumps(results[-1]), flush=True)
            (a.output / "results.json").write_text(json.dumps(results, indent=1) + "\n")
        rows = [r for r in results if r["context"] == context]
        for kind in KINDS.values():
            metrics.append(metric(f"{kind}_{context}", f"Exact {kind} answers, context {context}", mean(r[kind] for r in rows), "validation", "%", 1))
            for end, name in [(min, "lowest"), (max, "highest")]:
                metrics.append(metric(f"{kind}_{context}_{name}", f"{name.capitalize()} seed", end(r[kind] for r in rows), "validation", "%", 1, detail=True))
        metrics.append(metric(f"loss_{context}", f"Loss, context {context}", mean(r["loss"] for r in rows), "validation", "nats per byte"))
    for kind in KINDS.values():
        metrics.append(metric(f"{kind}_common", f"Exact {kind} answers, always the commonest", common_answer(train_text, asked, kind), "validation", "%", 1))
    print("Saved", run.save(a.output / "receipt.json", metrics=metrics))


if __name__ == "__main__":
    main()
