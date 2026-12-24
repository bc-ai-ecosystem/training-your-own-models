"""Adapt Qwen3-ASR-0.6B to workshop words with a LoRA adapter. The sound encoder stays frozen.

    python examples/asr/train_asr.py --out runs/asr-seed7 --seed 7

Every few updates it scores the validation clips twice: the teacher-forced loss, and the word error
rate of transcripts the model writes on its own. Each scored step is saved; best.json names the winner.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from asr_model import MODEL, load, on, question, transcribe, with_answer
from metrics import read_jsonl, score, term_recall

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402


@torch.inference_mode()
def validate(net, processor, rows, encoded, device):
    net.eval()
    loss = tokens = 0
    for batch, n in encoded:
        loss += float(net(**on(batch, device)).loss) * n
        tokens += n
    written = [dict(id=r["id"], domain=r["domain"], term=r["term"], reference=r["text"],
                    hypothesis=transcribe(net, processor, r, device)) for r in rows]
    net.train()
    return {"val_loss": loss / tokens, "val_wer": score(written)["lexical_word"]["error_rate"],
            "val_terms_trained": term_recall(written, "trained terms"),
            "val_terms_held_out": term_recall(written, "held-out terms")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/speech/prepared"), help="folder made by prepare_audio.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--steps", type=int, default=96)
    p.add_argument("--accumulate", type=int, default=8, help="clips per update")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=24)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a new folder")
    train, val = read_jsonl(a.data / "train.jsonl"), read_jsonl(a.data / "validation.jsonl")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    run = Run(seeds=[a.seed])
    base, processor = load(a.model, device=a.device)
    # The names match only the language half; the sound encoder calls its layers something else.
    names = [n for n, m in base.named_modules() if isinstance(m, torch.nn.Linear)
             and "language_model" in n and n.endswith(("q_proj", "k_proj", "v_proj", "o_proj"))]
    net = get_peft_model(base, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, target_modules=names))
    weights = [q for q in net.parameters() if q.requires_grad]
    trainable, total = sum(q.numel() for q in weights), sum(q.numel() for q in net.parameters())
    print(f"{trainable:,} trainable of {total:,} parameters, in {len(names)} layers", flush=True)
    a.out.mkdir(parents=True)

    encode = lambda rows: [with_answer(processor, question(processor, r), r["text"]) for r in rows]  # noqa: E731
    train_encoded, val_encoded = encode(train), encode(val)
    optimizer = torch.optim.AdamW(weights, lr=a.lr, weight_decay=0.01)
    warmup = max(1, a.steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / a.steps))))
    history, queue, seen_loss = [], [], []
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            row = {"step": step, "train_loss": sum(seen_loss) / len(seen_loss) if seen_loss else None,
                   **validate(net, processor, val, val_encoded, a.device)}
            seen_loss = []
            history.append(row)
            print(json.dumps(row), flush=True)
            net.save_pretrained(a.out / f"step-{step:04d}")
        if step == a.steps:
            break
        while len(queue) < a.accumulate:
            queue += random.sample(range(len(train)), len(train))
        group, queue = [train_encoded[i] for i in queue[:a.accumulate]], queue[a.accumulate:]
        scored = sum(n for _, n in group)
        total_loss = 0.0
        net.train()
        for batch, n in group:
            loss = net(**on(batch, a.device)).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {loss.item()} at step {step}")
            (loss * n / scored).backward()  # a long transcript counts for more than a short one
            total_loss += loss.item() * n / scored
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        seen_loss.append(total_loss)

    best = min(history, key=lambda r: (r["val_wer"], r["step"]))  # ties go to the earlier step
    (a.out / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    (a.out / "best.json").write_text(json.dumps({**best, "adapter": f"step-{best['step']:04d}"}, indent=1) + "\n")
    first = history[0]
    run.save(a.out / "receipt.json", trainable_parameters=trainable, total_parameters=total, settings={
        k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k in
        ("steps", "accumulate", "lr", "rank", "eval_every", "seed")}, metrics=[
        metric("val_wer_before", "Word error rate before", first["val_wer"], "validation", digits=3),
        metric("val_wer_after", "Word error rate at the chosen step", best["val_wer"], "validation", digits=3),
        metric("best_step", "Chosen step", best["step"], "validation")])
    print(f"best on validation: step {best['step']}, word error rate {first['val_wer']:.3f} -> {best['val_wer']:.3f}")


if __name__ == "__main__":
    main()
