"""Five quiet mistakes in sequence training, each made on purpose and then measured.

    python examples/tiny-transformer/masking_checks.py --output runs/masking

Runs on a CPU: it trains two very small models, one of which can see the future.
"""
import argparse
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from model import ByteTransformer, Config
from train import read_bytes, windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

IGNORE = -100   # the target value that cross_entropy skips


def small_model(context=128, width=64, layers=2, seed=1):
    torch.manual_seed(seed)
    return ByteTransformer(Config(context, width, layers, heads=4, dropout=0.0))


def everything(t):
    """An attention mask with nothing masked."""
    return torch.ones(1, 1, t, t, dtype=torch.bool)


# 1. A leaked future token ---------------------------------------------------------------

def change_in_the_past(model, ids, allowed=None):
    """Edit the second half of a sequence. How far do the scores in the FIRST half move?"""
    half = ids.shape[1] // 2
    edited = ids.clone()
    edited[:, half:] = (edited[:, half:] + 1) % 256
    with torch.no_grad():
        return (model(ids, allowed)[:, :half] - model(edited, allowed)[:, :half]).abs().max().item()


def fit(model, data, updates, allowed=None, seed=2):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(updates):
        x, y = windows(data, model.config.context, 16, generator)
        loss = F.cross_entropy(model(x, allowed).flatten(0, 1), y.flatten())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


@torch.no_grad()
def two_losses(model, data, allowed=None, count=64):
    """The loss a trainer logs, and the loss when each byte is predicted before it exists."""
    x, y = windows(data, model.config.context, count, torch.Generator().manual_seed(3))
    logged = F.cross_entropy(model(x, allowed).flatten(0, 1), y.flatten()).item()
    honest = []
    for t in range(8, model.config.context + 1, 8):
        mask = None if allowed is None else allowed[:, :, :t, :t]
        honest.append(F.cross_entropy(model(x[:, :t], mask)[:, -1], y[:, t - 1]).item())
    return logged, sum(honest) / len(honest)


# 2. The denominator of an accumulated gradient ---------------------------------------------

def gradient(model, batches, denominator):
    """Add up gradients over microbatches. `denominator(count)` divides each summed loss."""
    model.zero_grad()
    if not any((y != IGNORE).any() for _, y in batches):
        raise ValueError("update has no graded tokens")
    for x, y in batches:
        summed = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE, reduction="sum")
        (summed / denominator(int((y != IGNORE).sum()))).backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def accumulation_errors(model, data):
    """100 supervised bytes in one microbatch, 1,000 in the next. Compare with one big batch."""
    x, y = windows(data, 100, 11, torch.Generator().manual_seed(4))
    parts, total = [(x[:1], y[:1]), (x[1:], y[1:])], y.numel()
    whole = gradient(model, [(x, y)], lambda n: total)
    by_batch = gradient(model, parts, lambda n: n * len(parts))   # mean of the two means
    by_token = gradient(model, parts, lambda n: total)            # one shared token count
    return [((g - whole).norm() / whole.norm()).item() for g in (by_batch, by_token)]


# 3. Two documents in one window ---------------------------------------------------------------

def packed(lengths):
    """Attention mask and positions that keep packed documents apart."""
    owner = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    same_document = owner[:, None] == owner[None, :]
    causal = torch.ones(len(owner), len(owner), dtype=torch.bool).tril()
    positions = torch.cat([torch.arange(n) for n in lengths])
    return (same_document & causal)[None, None], positions


@torch.no_grad()
def packing_errors(model, first, second):
    """How far do the second document's scores move when it is packed behind the first?"""
    alone = model(second[None])[0]
    both = torch.cat([first, second])[None]
    mask, positions = packed([len(first), len(second)])
    tail = slice(len(first), None)
    return {"causal mask only": (model(both)[0, tail] - alone).abs().max().item(),
            "document mask": (model(both, mask)[0, tail] - alone).abs().max().item(),
            "document mask and positions": (model(both, mask, positions)[0, tail] - alone).abs().max().item()}


# 4. Padding with the end token ------------------------------------------------------------

def padded_targets(answers, end, by_length):
    """Targets for a padded batch where the padding ID is also the end-of-answer ID."""
    longest = max(len(a) for a in answers) + 1
    targets = torch.tensor([list(a) + [end] * (longest - len(a)) for a in answers])
    if by_length:   # right: keep one end token after each answer
        real = torch.arange(longest) <= torch.tensor([[len(a)] for a in answers])
    else:           # wrong: throw away everything that looks like padding
        real = targets != end
    return targets.masked_fill(~real, IGNORE)


# 5. Cutting a record to fit ---------------------------------------------------------------

def truncation(text, limit):
    """Cut each record-with-questions to `limit` bytes. Is the color answer, and its evidence, still there?"""
    records = [r for r in text.split("\n\n") if r]
    counts = {"cut the end": [0, 0], "cut the start": [0, 0]}
    for r in records:
        color = r.rsplit("Answer: ", 1)[1]
        for name, kept in [("cut the end", r[:limit]), ("cut the start", r[-limit:])]:
            counts[name][0] += kept.endswith(f"Answer: {color}")
            counts[name][1] += f": the {color[:-1]} " in kept
    return {name: [100 * n / len(records) for n in pair] for name, pair in counts.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/tiny-text"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=800)
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error("output folder is not empty")
    run = Run(seeds=[1])
    train_data, val_data = read_bytes(a.data / "train.txt")[0], read_bytes(a.data / "validation.txt")[0]
    rows = []

    def show(key, label, value, split="", unit="", digits=None):
        rows.append(metric(key, label, value, split, unit, digits))
        print(f"{label:<70} {value:.4g} {unit}", flush=True)

    causal = fit(small_model(), train_data, a.updates)
    open_mask = everything(causal.config.context)
    leaky = fit(small_model(), train_data, a.updates, open_mask)
    for name, model, mask in [("causal", causal, None), ("leaky", leaky, open_mask)]:
        logged, honest = two_losses(model, val_data, mask)
        show(f"{name}_past", f"{name}: change in earlier scores after editing later bytes",
             change_in_the_past(model, val_data[None, :model.config.context], mask))
        show(f"{name}_logged", f"{name}: logged loss", logged, "validation", "nats per byte")
        show(f"{name}_honest", f"{name}: loss when the future does not exist yet", honest, "validation", "nats per byte")

    wrong, right = accumulation_errors(small_model().double(), train_data)
    show("mean_of_means", "gradient error, averaging two microbatch means", 100 * wrong, unit="%", digits=1)
    show("token_count", "gradient error, dividing by the shared token count", 100 * right, unit="%", digits=1)

    errors = packing_errors(causal, val_data[:64], val_data[200:264])
    for key, (name, value) in zip(["packed_causal", "packed_mask", "packed_both"], errors.items()):
        show(key, f"packed document, {name}: largest score change", value)

    answers, end = [b"blue.", b"on.", b"green."], 0
    for key, by_length in [("ends_equality", False), ("ends_length", True)]:
        targets = padded_targets(answers, end, by_length)
        show(key, f"end tokens still supervised, mask by {'length' if by_length else 'equality'}", int((targets == end).sum()))
    empty = F.cross_entropy(torch.zeros(4, 256), torch.full((4,), IGNORE)).item()
    rows.append(metric("empty_loss", "loss of a batch with no supervised target", str(empty)))
    print("loss of a batch with no supervised target:", empty)

    for name, (answer, evidence) in truncation((a.data / "train.txt").read_text(), 128).items():
        key = name.replace(" ", "_")
        show(f"{key}_answer", f"records cut to 128 bytes, {name}: color answer kept", answer, "train", "%", 1)
        show(f"{key}_evidence", f"records cut to 128 bytes, {name}: color evidence kept", evidence, "train", "%", 1)
    print("Saved", run.save(a.output / "receipt.json", metrics=rows))


if __name__ == "__main__":
    main()
