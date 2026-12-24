"""Turn a small language model into a decision model that points at one of the options it was given.

    python decision_pointer.py train   --data data/helpdesk --mode full --run runs/full-0
    python decision_pointer.py predict --run runs/full-0 --data data/helpdesk/calibration.jsonl --out runs/full-0/calibration.json

`train` reads the train and dev splits only. `predict` writes one row of logits per record;
evaluate.py turns those rows into probabilities, a temperature and a threshold.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from decisions import encode, read_rows, read_splits, reorder, score, target

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"


class OptionPointer(torch.nn.Module):
    """backbone -> vectors; two small projections -> one score per option."""

    def __init__(self, backbone, width=256):
        super().__init__()
        self.backbone = backbone
        self.decision = torch.nn.Linear(backbone.config.hidden_size, width)
        self.option = torch.nn.Linear(backbone.config.hidden_size, width)

    def forward(self, encoded):
        device = self.decision.weight.device
        longest = max(len(ids) for ids, _, _ in encoded)
        tokens = torch.zeros(len(encoded), longest, dtype=torch.long, device=device)
        mask = torch.zeros_like(tokens)
        for i, (ids, _, _) in enumerate(encoded):  # padding goes on the right, after the readout
            tokens[i, :len(ids)] = torch.tensor(ids, device=device)
            mask[i, :len(ids)] = 1
        hidden = self.backbone(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        logits = []
        for i, (_, ends, readout) in enumerate(encoded):
            q = self.decision(hidden[i, readout])      # [width]
            keys = self.option(hidden[i, ends])        # [options, width]
            logits.append((keys @ q).float() / math.sqrt(len(q)))
        return logits  # one tensor per record, because records have different numbers of options


def autocast(device):
    return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")


@torch.no_grad()
def predict(model, rows, tokenizer, device, batch_size=32):
    model.eval()
    found = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        with autocast(device):
            logits = model([encode(r, tokenizer) for r in chunk])
        found += [{"id": r["id"], "group": r["group"], "kind": r.get("kind", "all"), "target": target(r),
                   "option_ids": [o["id"] for o in r["options"]], "logits": z.tolist()} for r, z in zip(chunk, logits)]
    return found


def train(a):
    splits = read_splits(a.data, ["train", "dev"])
    folder = Path(a.run)
    folder.mkdir(parents=True)  # refuses to overwrite an earlier run
    torch.manual_seed(a.seed)
    rng, run = random.Random(a.seed), Run([a.seed])
    tokenizer = AutoTokenizer.from_pretrained(a.local or MODEL)
    # Weights that train are held in FP32; a frozen backbone can stay in BF16.
    exact = a.mode == "full" or a.device == "cpu"
    backbone = AutoModel.from_pretrained(a.local or MODEL, dtype=torch.float32 if exact else torch.bfloat16)
    if a.mode == "head":
        backbone.requires_grad_(False)
    model = OptionPointer(backbone).to(a.device)
    head = [*model.decision.parameters(), *model.option.parameters()]
    body = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": head, "lr": a.head_lr}, {"params": body, "lr": a.backbone_lr}], weight_decay=0.01)
    updates = a.epochs * math.ceil(len(splits["train"]) / a.batch_size)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / max(1, updates // 10), 1 - s / updates))
    trained = sum(p.numel() for p in head + body)
    print(f"{a.mode}: training {trained:,} of {sum(p.numel() for p in model.parameters()):,} values, {updates} updates", flush=True)

    history, best = [], math.inf
    for epoch in range(a.epochs + 1):  # epoch 0 scores the random head
        losses = []
        if epoch:
            model.train()
            order = rng.sample(splits["train"], len(splits["train"]))
            for start in range(0, len(order), a.batch_size):
                # A new option order every time, so position never predicts the answer.
                rows = [reorder(r, rng) for r in order[start:start + a.batch_size]]
                with autocast(a.device):
                    logits = model([encode(r, tokenizer) for r in rows])
                loss = sum(F.cross_entropy(z[None], torch.tensor([target(r)], device=a.device)) for z, r in zip(logits, rows)) / len(rows)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head + body, 1.0, error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                losses.append(loss.item())
        dev = score(predict(model, splits["dev"], tokenizer, a.device))
        history.append({"epoch": epoch, "loss": sum(losses) / len(losses) if losses else None, "dev_nll": dev["nll"], "dev_accuracy": dev["accuracy"]})
        print("  ", history[-1], flush=True)
        if epoch and dev["nll"] < best:
            best, chosen = dev["nll"], epoch
            save(model, tokenizer, folder, a.mode)
    settings = {k: v for k, v in vars(a).items() if k not in ("local", "action")}
    run.save(folder / "receipt.json", [metric("trained_parameters", "Values trained", trained),
                                       metric("dev_accuracy", "Accuracy", history[chosen]["dev_accuracy"], "dev"),
                                       metric("dev_nll", "Negative log likelihood", history[chosen]["dev_nll"], "dev")],
             selected_epoch=chosen, history=history, settings=settings, command=public_command())


def save(model, tokenizer, folder, mode):
    """The head means nothing without its exact backbone, tokenizer and text format, so keep them together."""
    head = {"decision": model.decision.state_dict(), "option": model.option.state_dict()}
    torch.save(head, folder / "head.pt")
    if mode == "full":
        half = {k: v.to(torch.bfloat16) for k, v in model.backbone.state_dict().items()}
        model.backbone.save_pretrained(folder / "backbone", state_dict=half)
    tokenizer.save_pretrained(folder / "tokenizer")
    (folder / "config.json").write_text(json.dumps({"mode": mode, "base": MODEL, "width": model.decision.out_features,
                                                    "example": "Message / Question / Option... / Decision:"}, indent=1))


def load(folder, device, local=None):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    source = folder / "backbone" if config["mode"] == "full" else local or config["base"]
    backbone = AutoModel.from_pretrained(source, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    model = OptionPointer(backbone, config["width"])
    head = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    model.decision.load_state_dict(head["decision"])
    model.option.load_state_dict(head["option"])
    return model.to(device), AutoTokenizer.from_pretrained(folder / "tokenizer")


def public_command():
    """The command without the reader's own folder names."""
    return "python " + " ".join(x for i, x in enumerate(sys.argv) if x != "--local" and sys.argv[i - 1] != "--local")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    t, p = sub.add_parser("train"), sub.add_parser("predict")
    t.add_argument("--data", default="data/helpdesk", help="folder with train.jsonl and dev.jsonl")
    t.add_argument("--mode", choices=["head", "full"], default="full")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--head-lr", type=float, default=1e-3)
    t.add_argument("--backbone-lr", type=float, default=2e-5)
    p.add_argument("--data", required=True, help="one JSONL file; labels are optional")
    p.add_argument("--out", required=True)
    p.add_argument("--reorder", type=int, help="shuffle the options with this seed first")
    for q in (t, p):
        q.add_argument("--run", required=True)
        q.add_argument("--local", help="folder with a copy of the base model; default: download it")
        q.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.action == "train":
        return train(a)
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists")
    rows = read_rows(a.data, labeled=False)
    if a.reorder is not None:
        rng = random.Random(a.reorder)
        rows = [reorder(r, rng) for r in rows]
    model, tokenizer = load(a.run, a.device, a.local)
    found = predict(model, rows, tokenizer, a.device)
    Path(a.out).write_text(json.dumps(found, indent=1))
    print(f"wrote {len(found)} rows of logits to {a.out}")


if __name__ == "__main__":
    main()
