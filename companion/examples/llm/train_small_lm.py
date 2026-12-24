"""Fine-tune a small language model on your own JSONL file: LoRA, every weight, or QLoRA.

  python train_small_lm.py --train data/updates_train.jsonl --valid data/updates_valid.jsonl --out runs/lora

Writes run.json (model, revision, settings, data hashes, curve), receipt.json, and final/ (adapter or full model).
--inspect-only prints one example exactly as the model sees it, with its target, and stops. It needs no GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path

import common


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True)
    p.add_argument("--valid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=common.CHAT_MODEL)
    p.add_argument("--revision", default=common.CHAT_REVISION, help="exact 40-character commit of the model")
    p.add_argument("--mode", choices=["lora", "full", "qlora"], default="lora")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, help="default 1e-4 for adapters, 3e-6 for full")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--inspect-only", action="store_true")
    a = p.parse_args()
    if len(a.revision) != 40 or (a.model != common.CHAT_MODEL and a.revision == common.CHAT_REVISION):
        p.error("Give the exact 40-character --revision of this model, so the run can be repeated")
    a.lr = a.lr or (3e-6 if a.mode == "full" else 1e-4)
    train_rows, valid_rows = common.read_jsonl(a.train), common.read_jsonl(a.valid)
    common.check_splits(train_rows, valid_rows)
    tokenizer = common.load_tokenizer(a.model, a.revision)
    train = [common.encode(r, tokenizer, a.max_length) for r in train_rows]
    valid = [common.encode(r, tokenizer, a.max_length) for r in valid_rows]
    print("--- the model reads\n" + tokenizer.decode(train[0]["ids"]))
    print("--- the loss counts\n" + tokenizer.decode([t for t in train[0]["labels"] if t != common.IGNORE]))
    print(f"--- {len(train)} training rows, {len(valid)} validation rows, longest {max(len(r['ids']) for r in train + valid)} tokens")
    if a.inspect_only:
        return
    import torch  # noqa: F401  (receipt.py reads GPU facts from it)
    from receipt import Run, metric
    out = common.fresh_folder(a.out)
    run = Run([a.seed])
    model = common.load_model(a.model, a.revision, a.mode, a.rank)
    counts = common.count_parameters(model)
    print(f"{counts['trainable']:,} of {counts['total']:,} parameters will change")
    curve = common.train(model, train, tokenizer.pad_token_id, a.steps, a.lr, a.batch, a.seed, valid)
    model.save_pretrained(out / "final")
    tokenizer.save_pretrained(out / "final")
    record = {"settings": vars(a), "parameters": counts, "validation_curve": curve,
              "data_sha256": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in (a.train, a.valid)}}
    (out / "run.json").write_text(json.dumps(record, indent=1))
    run.save(out / "receipt.json", [metric("before", "Validation loss before", curve[0][1], "validation"),
                                    metric("after", "Validation loss after", curve[-1][1], "validation"),
                                    metric("trainable", "Parameters updated", counts["trainable"])])
    print(f"Saved {out}/final")


if __name__ == "__main__":
    main()
