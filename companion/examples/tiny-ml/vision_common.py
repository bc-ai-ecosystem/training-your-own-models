"""Helpers shared by the vision scripts: safe start, checkpoints, and one training loop."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402,F401  (re-exported for the trainers)

CONSTANT = {"threshold", "background_share"}  # facts about the setup, not worth a column in the log


def add_run_options(parser, epochs, batch_size):
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new folder; an old run is never overwritten")
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=batch_size)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--overfit", type=int, default=0, metavar="N",
                        help="step one: fit only N training images and score those same N")


def start(parser, args):
    """Refuse surprises early, then fix the seed and return the device."""
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; choose a new --out")
    device = pick_device(parser, args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    return device


def pick_device(parser, name):
    if name == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # else even a CPU optimizer opens the GPU, and fails if it is full
    if name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested and is not available")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name
    print(f"device: {device}")
    return device


def pick(tensors, n):
    """N examples spread evenly over the files, so a sorted-by-class folder gives every class."""
    index = torch.linspace(0, len(tensors[0]) - 1, n).long()
    return tuple(t[index] for t in tensors)


def fit(model, params, train, val_score, loss_fn, epochs, batch_size, seed=0, before_batch=None, augment=None, log=print):
    """Train and keep the weights with the lowest validation loss.

    train is a tuple of tensors (inputs first). loss_fn(model, *batch) returns the loss.
    val_score(model) returns a dict that contains "loss". Returns (history, best_state).
    """
    optimizer = torch.optim.AdamW(params, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)  # ends near zero
    order = torch.Generator().manual_seed(seed)
    history, best, best_state = [], float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        if before_batch:
            before_batch(model)  # e.g. put frozen layers back into evaluation mode
        total = 0.0
        for index in torch.randperm(len(train[0]), generator=order).split(batch_size):
            batch = [t[index] for t in train]
            if augment:
                batch = augment(*batch)
            loss = loss_fn(model, *batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss became {loss.item()} in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(index)
        schedule.step()
        model.eval()
        with torch.inference_mode():
            row = {"epoch": epoch, "train_loss": total / len(train[0]), "val": val_score(model)}
        history.append(row)
        if row["val"]["loss"] < best:
            best = row["val"]["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if log and (epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0):
            shown = {k: v for k, v in row["val"].items() if isinstance(v, float) and k not in CONSTANT}
            log(f"epoch {epoch:3d}  train loss {row['train_loss']:.4f}  val " +
                "  ".join(f"{k} {v:.3f}" for k, v in shown.items()))
    model.load_state_dict(best_state)
    return history, best_state


def flip_and_turn(*stacks):
    """One random flip and quarter turn per batch. Pass the images and everything drawn on them."""
    turns, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))

    def move(t):
        t = t.rot90(turns, (-2, -1))
        return t.flip(-1) if flip else t

    return [move(t) for t in stacks]


def digest(files):
    """One fingerprint for a data split: change a file, and it changes."""
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def save_run(out, config, history, state):
    """best.pt is useless without config.json: keep the folder together."""
    torch.save(state, out / "best.pt")
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str))
    (out / "metrics.json").write_text(json.dumps(history, indent=1))


def load_state(run, model, device):
    model.load_state_dict(torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval()


def load_config(run, task):
    config = json.loads((Path(run) / "config.json").read_text())
    if config["task"] != task:
        raise SystemExit(f"{run} holds a {config['task']} run, not a {task} run")
    return config


def parameters(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
