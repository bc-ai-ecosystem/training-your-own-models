"""Adapt Qwen3-Embedding-0.6B to the help desk, in one of three ways.

  --mode map    freeze the network; learn one matrix that corrects query vectors
  --mode lora   train small adapters inside the network
  --mode full   train every weight

    python train_embeddings.py --data data/helpdesk --mode lora --out runs/lora

The unmodified model is scored first and stays in the running: if no epoch beats it on
validation, it is what gets saved. The test questions are never read here.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from encoder import INSTRUCTION, MAX_LENGTH, MODEL, REVISION, Encoder, format_query
from retrieval_common import load_data, metrics_by_kind

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

RATES = {"map": 1e-3, "lora": 2e-4, "full": 1e-5}


def batches(pairs, size, rng):
    """Every pair once per epoch, never two pairs for the same document in one batch."""
    waiting = rng.sample(pairs, len(pairs))
    while waiting:
        batch, later, used = [], [], set()
        for p in waiting:
            if len(batch) < size and p["doc_id"] not in used:
                batch.append(p)
                used.add(p["doc_id"])
            else:
                later.append(p)
        if len(batch) > 1:  # one pair alone has no negatives
            yield batch
        waiting = later


def train(seed, a, corpus, queries, pairs):
    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    # Weights that will be trained are held in FP32; frozen ones can stay in BF16.
    encoder = Encoder(a.local, a.device, torch.float32 if a.mode == "full" or a.device == "cpu" else torch.bfloat16)
    if a.mode == "map":
        with torch.no_grad():  # the network never changes, so encode everything once
            frozen_q = dict(zip([p["query"] for p in pairs], encoder.encode([format_query(p["query"]) for p in pairs])))
            frozen_d = dict(zip([d["text"] for d in corpus], encoder.encode([d["text"] for d in corpus])))
        encoder.query_map = torch.nn.Parameter(torch.eye(1024, device=a.device))  # start by changing nothing
        parameters = [encoder.query_map]
    else:
        if a.mode == "lora":
            from peft import LoraConfig, get_peft_model
            encoder.network = get_peft_model(encoder.network, LoraConfig(
                r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        parameters = [p for p in encoder.network.parameters() if p.requires_grad]
    count = sum(p.numel() for p in parameters)
    print(f"seed {seed}: training {count:,} values", flush=True)
    optimizer = torch.optim.AdamW(parameters, lr=a.lr, weight_decay=0.0 if a.mode == "map" else 0.01)

    def validate():
        kinds = {k: m["top1"] for k, m in metrics_by_kind(encoder.scores(corpus, queries), corpus, queries).items()}
        return {**kinds, "mean": sum(kinds.values()) / len(kinds)}

    history, best = [{"epoch": 0, **validate()}], None
    print("  untouched", history[0], flush=True)
    save(encoder, Path(a.out) / f"seed-{seed}", "untouched")
    for epoch in range(1, a.epochs + 1):
        encoder.network.train()
        losses = []
        for batch in batches(pairs, a.batch_size, rng):
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda" and a.mode != "map"):
                if a.mode == "map":
                    q = F.normalize(torch.stack([frozen_q[p["query"]] for p in batch]) @ encoder.query_map, dim=-1)
                    d = torch.stack([frozen_d[p["positive"]] for p in batch])
                else:
                    q = encoder.vectors([format_query(p["query"]) for p in batch])
                    d = encoder.vectors([p["positive"] for p in batch])
            loss = F.cross_entropy(a.scale * q.float() @ d.float().T, torch.arange(len(batch), device=a.device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            losses.append(loss.item())
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses), **validate()})
        print("  ", {k: round(v, 3) for k, v in history[-1].items()}, flush=True)
        if history[-1]["mean"] > max(h["mean"] for h in history[:-1]):
            best = epoch
            save(encoder, Path(a.out) / f"seed-{seed}", a.mode)
    if best is None:
        print("  no epoch beat the untouched model, so that is what this seed saved")
    return {"seed": seed, "trained_parameters": count, "selected_epoch": best or 0, "history": history}


def save(encoder, folder, mode):
    """Everything a later program needs to make the same vectors."""
    folder.mkdir(parents=True, exist_ok=True)
    if mode == "map":
        np.save(folder / "query_map.npy", encoder.query_map.detach().cpu().numpy())
    elif mode == "lora":
        encoder.network.save_pretrained(folder / "adapter")
    elif mode == "full":
        half = {k: v.to(torch.bfloat16) for k, v in encoder.network.state_dict().items()}
        encoder.network.save_pretrained(folder / "network", state_dict=half)
        encoder.tokenizer.save_pretrained(folder / "network")
    (folder / "contract.json").write_text(json.dumps({
        "mode": mode, "base": MODEL, "revision": REVISION, "instruction": INSTRUCTION, "max_length": MAX_LENGTH,
        "query_format": format_query("{question}"), "pooling": "last token, left padding", "normalised": True}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/helpdesk")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=RATES, default="lora")
    ap.add_argument("--local", help="folder with a copy of the base model; default: download it")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32, help="pairs per update; each query sees batch-size minus one negatives")
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--lr", type=float, help=f"default depends on the mode: {RATES}")
    a = ap.parse_args()
    a.lr = a.lr or RATES[a.mode]
    corpus, queries, pairs = load_data(a.data)
    queries = [q for q in queries if q["split"] == "val"]
    Path(a.out).mkdir(parents=True)  # refuses to overwrite an earlier run
    run, results = Run(a.seeds), []
    for seed in a.seeds:
        results.append(train(seed, a, corpus, queries, pairs))
        torch.cuda.empty_cache()
    chosen = [r["history"][r["selected_epoch"]] for r in results]
    metrics = [metric("trained_parameters", "Values trained", results[0]["trained_parameters"])]
    metrics += [metric(k, f"{k}, top-1", sum(c[k] for c in chosen) / len(chosen), "validation") for k in chosen[0] if k not in ("epoch", "loss")]
    settings = {k: v for k, v in vars(a).items() if k != "local"}
    run.save(Path(a.out) / "receipt.json", metrics, runs=results, settings=settings,
             command="python " + " ".join(x for i, x in enumerate(sys.argv) if x != "--local" and sys.argv[i - 1] != "--local"))


if __name__ == "__main__":
    main()
