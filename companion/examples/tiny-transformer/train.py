"""Train the byte transformer from random weights.

    python examples/tiny-transformer/train.py --data data/tiny-text --output runs/byte

Writes checkpoint.pt, run.json, receipt.json and metrics.jsonl (one flat line per evaluation).
"""
import argparse
import hashlib
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from model import ByteTransformer, Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

# A resumed run must agree with the original on all of these.
MUST_MATCH = ["model_config", "train_sha256", "validation_sha256", "steps", "batch_size", "accumulation",
              "learning_rate", "weight_decay", "warmup", "bf16", "device", "seed"]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/tiny-text"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--steps", type=int, default=3000, help="optimizer updates, not microbatches")
    p.add_argument("--batch-size", type=int, default=20, help="windows per microbatch")
    p.add_argument("--accumulation", type=int, default=1, help="microbatches per update")
    p.add_argument("--context", type=int, default=192, help="bytes the model can see")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--learning-rate", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--bf16", action="store_true", help="compute in BF16; weights and Adam states stay FP32")
    p.add_argument("--resume", type=Path)
    return p


def check(a):
    if min(a.steps, a.batch_size, a.accumulation, a.context, a.width, a.layers, a.heads, a.eval_every) < 1:
        raise SystemExit("sizes and counts must be positive")
    if a.width % a.heads or a.learning_rate <= 0 or not 0 <= a.dropout < 1 or not 0 <= a.warmup < a.steps:
        raise SystemExit("check width/heads, learning rate, dropout, or warmup")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; this script never falls back to the CPU quietly")
    if a.bf16 and (a.device != "cuda" or not torch.cuda.is_bf16_supported()):
        raise SystemExit("BF16 needs a CUDA device that supports it")
    if a.output.exists() and any(a.output.iterdir()) and not a.resume:
        raise SystemExit("output folder is not empty; use a new one, or --resume")


def read_bytes(path):
    raw = Path(path).read_bytes()
    return torch.tensor(list(raw)), hashlib.sha256(raw).hexdigest()


def windows(data, context, batch_size, generator):
    """Random windows, and the same windows moved one byte ahead: the targets."""
    if len(data) <= context:
        raise ValueError("a split must hold more bytes than the context")
    starts = torch.randint(len(data) - context, (batch_size, 1), generator=generator)
    index = (starts + torch.arange(context)).to(data.device)
    return data[index], data[index + 1]


def amp(bf16):
    return torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()


@torch.no_grad()
def mean_loss(model, data, bf16=False):
    """Nats per byte over a whole split, cut into consecutive windows."""
    was_training = model.training
    model.eval()
    context, total = model.config.context, 0.0
    targets = len(data) - 1
    for start in range(0, targets, context):
        end = min(start + context, targets)
        with amp(bf16):
            logits = model(data[None, start:end])[0]
        total += F.cross_entropy(logits.float(), data[start + 1:end + 1], reduction="sum").item()
    model.train(was_training)
    return total / targets


def rate(step, a):
    """Warm up in a line, then fall along a cosine to a tenth of the peak."""
    if step < a.warmup:
        return a.learning_rate * (step + 1) / a.warmup
    progress = (step - a.warmup) / max(1, a.steps - a.warmup - 1)
    return a.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def save_checkpoint(path, model, optimizer, facts, step, generator):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "run": facts, "step": step,
             "batch_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if facts["device"] == "cuda" else []}
    temporary = path.with_suffix(".tmp")   # write beside it, then swap: never half a checkpoint
    torch.save(state, temporary)
    temporary.replace(path)


def load_checkpoint(path, model, optimizer, facts, generator):
    saved = torch.load(path, map_location=facts["device"], weights_only=True)
    for key in MUST_MATCH:
        if saved["run"][key] != facts[key]:
            raise ValueError(f"cannot resume: {key} was {saved['run'][key]}, now {facts[key]}")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    generator.set_state(saved["batch_rng"].cpu())
    torch.set_rng_state(saved["cpu_rng"].cpu())
    if facts["device"] == "cuda":
        torch.cuda.set_rng_state_all([x.cpu() for x in saved["cuda_rng"]])
    return saved["step"]


def train(a, stop_after=None, extra=None):
    """Run the whole schedule, or stop early after `stop_after` updates (the resume test does).

    `extra(model)` may return more numbers to log at every evaluation.
    """
    check(a)
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    generator = torch.Generator().manual_seed(a.seed + 1)
    train_data, train_hash = read_bytes(a.data / "train.txt")
    val_data, val_hash = read_bytes(a.data / "validation.txt")
    train_data, val_data = train_data.to(a.device), val_data.to(a.device)

    model = ByteTransformer(Config(a.context, a.width, a.layers, a.heads, a.dropout)).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.learning_rate, betas=(0.9, 0.95),
                                  weight_decay=a.weight_decay)
    facts = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    facts |= {"model_config": asdict(model.config), "train_sha256": train_hash, "validation_sha256": val_hash,
              "parameters": sum(x.numel() for x in model.parameters()), "torch": str(torch.__version__)}
    first = load_checkpoint(a.resume, model, optimizer, facts, generator) if a.resume else 0
    (a.output / "run.json").write_text(json.dumps(facts, indent=2) + "\n")
    print(f"{facts['parameters']:,} parameters, context {a.context}, {a.device}, from update {first}")
    if not first:
        print(f"validation loss before training: {mean_loss(model, val_data, a.bf16):.3f} nats per byte")

    started = time.perf_counter()
    model.train()
    for step in range(first, a.steps):
        for group in optimizer.param_groups:
            group["lr"] = rate(step, a)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(a.accumulation):
            x, y = windows(train_data, a.context, a.batch_size, generator)
            with amp(a.bf16):
                logits = model(x)
            # Every window has the same number of targets, so equal weights are right here.
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten()) / a.accumulation
            loss.backward()
            step_loss += loss.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        done = step + 1
        if done % a.eval_every == 0 or done == a.steps or done == stop_after:
            row = {"step": done, "time": round(time.perf_counter() - started, 3), "train_loss": float(step_loss),
                   "validation_loss": mean_loss(model, val_data, a.bf16),
                   "learning_rate": rate(step, a), "gradient_norm": float(norm),
                   "bytes_seen": done * a.accumulation * a.batch_size * a.context}
            if a.device == "cuda":
                row["peak_memory_mib"] = torch.cuda.max_memory_allocated() / 2**20
            if extra:
                model.eval()
                row |= extra(model)
                model.train()
            with (a.output / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"update {done:5d}  train {row['train_loss']:.3f}  validation {row['validation_loss']:.3f}  "
                  f"{row['time']:.0f} s", flush=True)
            save_checkpoint(a.output / "checkpoint.pt", model, optimizer, facts, done, generator)
        if done == stop_after:
            break
    return model, row, facts


def main():
    a = parser().parse_args()
    run = Run(seeds=[a.seed])
    _, last, facts = train(a)
    run.save(a.output / "receipt.json", metrics=[
        metric("val_loss", "Validation loss", last["validation_loss"], "validation", "nats per byte"),
        metric("parameters", "Parameters", facts["parameters"]),
        metric("bytes_seen", "Training bytes presented", last["bytes_seen"], "train")])
    print("Saved", a.output / "checkpoint.pt")


if __name__ == "__main__":
    main()
