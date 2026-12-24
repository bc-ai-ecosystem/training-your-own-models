"""Count what a model really contains, from its configuration alone. No weights, no GPU.

  python inspect_model.py
  python inspect_model.py --model <owner/name> --revision <40-character commit> --out runs/inspect

The model is built on PyTorch's "meta" device: every tensor has a shape and no numbers.
"""
import argparse
from collections import defaultdict

import torch
from transformers import AutoConfig, AutoModelForCausalLM

import common
from receipt import Run, metric


def part_of(name):
    if "embed_tokens" in name or "lm_head" in name:
        return "embeddings and output head"
    if "self_attn" in name:
        return "attention"
    return "feed-forward" if "mlp" in name else "normalization"


def inventory(model):
    """Unique parameters by part. A tied matrix appears under one name only, so it is counted once."""
    groups = defaultdict(int)
    for name, p in model.named_parameters():
        groups[part_of(name)] += p.numel()
    return dict(groups)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=common.CHAT_MODEL)
    p.add_argument("--revision", default=common.CHAT_REVISION)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--out", help="also write a receipt here")
    a = p.parse_args()
    run = Run([])
    config = AutoConfig.from_pretrained(a.model, revision=a.revision)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    model.tie_weights()
    groups = inventory(model)
    total = sum(groups.values())
    stored = sum(t.numel() for t in model.state_dict().values())  # the tied matrix is listed twice here
    adapter = common.count_parameters(common.add_lora(model, a.rank))["trainable"]
    print(f"{a.model} at {a.revision[:8]}: {config.model_type}, {config.num_hidden_layers} layers, width {config.hidden_size}, tied embeddings {config.tie_word_embeddings}")
    for name, count in sorted(groups.items(), key=lambda x: -x[1]):
        print(f"  {name:<34}{count:>14,}  {count / total:6.1%}")
    print(f"  {'unique parameters':<34}{total:>14,}\n  {'entries if every name is stored':<34}{stored:>14,}")
    print(f"  {'LoRA rank ' + str(a.rank) + ', all linear layers':<34}{adapter:>14,}  {adapter / total:6.1%}")
    print(f"  weights alone: {total * 2 / 1e9:.2f} GB in BF16, {total * 4 / 1e9:.2f} GB in FP32")
    print(f"  full training state (FP32 weights, gradients, two Adam moments): {total * 16 / 1e9:.2f} GB before activations")
    if a.out:
        rows = [metric(n.split()[0].replace("-", "_"), n.capitalize(), c) for n, c in groups.items()]
        rows += [metric("unique", "Unique parameters", total), metric("stored", "Entries when every name is stored", stored),
                 metric("adapter", f"LoRA rank {a.rank} parameters", adapter),
                 metric("embedding_share", "Share in embeddings", round(100 * groups["embeddings and output head"] / total, 3), unit="%", digits=1)]
        run.save(common.fresh_folder(a.out) / "receipt.json", rows)


if __name__ == "__main__":
    main()
