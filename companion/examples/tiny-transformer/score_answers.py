"""Score whole answers about entities the model never trained on, next to simple baselines.

    python examples/tiny-transformer/score_answers.py runs/byte/checkpoint.pt            # validation
    python examples/tiny-transformer/score_answers.py runs/byte/checkpoint.pt --final-test

An answer counts only when every byte up to the full stop is right.
"""
import argparse
import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from make_data import record
from train import mean_loss, read_bytes
from use_model import extend, load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

ANSWER = re.compile(r"Question: (Where|What color) is (item\d+)\? Answer: ([^\n]+)\n")
RECORD = re.compile(r"Record (item\d+): the (\w+) \w+ is in the (\w+)\.")
KINDS = {"Where": "room", "What color": "color"}


@dataclass
class Question:
    kind: str       # "room" or "color"
    prompt: str     # all the text before the answer
    answer: str     # "the office." or "blue."
    distance: int   # bytes from the start of the evidence to the start of the answer


def questions(text, skip_records=2):
    """Every question in a split. The first records are skipped: they have little text before them."""
    found = []
    for m in ANSWER.finditer(text):
        kind = KINDS[m[1]]
        evidence = [r for r in RECORD.finditer(text, 0, m.start()) if r[1] == m[2]][-1]
        # A room answer starts with "the ", which needs no evidence: measure to the room itself.
        needed_at = m.start(3) + (4 if kind == "room" else 0)
        found.append(Question(kind, text[:m.start(3)], m[3], needed_at - evidence.start(3 if kind == "room" else 2)))
    return found[2 * skip_records:]


def two_record_questions(count=200, seed=77):
    """Two records in a row, then a question about the FIRST. The training text never does this."""
    rng, found = random.Random(seed), []
    for _ in range(count):
        first, second = [record(f"item{n}", rng).split("\n") for n in rng.sample(range(1000, 9999), 2)]
        near = RECORD.match(second[0])[3]
        if RECORD.match(first[0])[3] == near:
            continue
        entity, _, room = RECORD.match(first[0]).groups()
        ask, answer = f"Question: Where is {entity}? ", f"the {room}."
        found.append((Question("room", "\n".join([first[0], second[0], ask + "Answer: "]), answer, 0), f"the {near}."))
    return found


@torch.inference_mode()
def answer_all(model, asked, longest=16):
    """The model's greedy answer to each question, cut at the first line break."""
    context = model.config.context
    device = next(model.parameters()).device
    replies = [None] * len(asked)
    groups = {}
    for i, q in enumerate(asked):
        prompt = q.prompt.encode()[-context:]
        groups.setdefault(len(prompt), []).append((i, prompt))
    for members in groups.values():   # rows of equal length go through together
        ids = torch.tensor([list(prompt) for _, prompt in members], device=device)
        for (i, _), row in zip(members, extend(model, ids, longest)[:, -longest:].tolist()):
            replies[i] = bytes(row).decode(errors="replace").split("\n")[0]
    return replies


def accuracy(asked, replies, kind):
    rows = [(q, r) for q, r in zip(asked, replies) if q.kind == kind]
    return 100 * sum(q.answer == r for q, r in rows) / len(rows)


def ngram_loss(train, held_out, before):
    """Nats per byte when counts of (previous `before` bytes -> next byte) are the whole model."""
    pairs = Counter(train[i - before:i + 1] for i in range(before, len(train)))
    contexts = Counter(train[i - before:i] for i in range(before, len(train)))
    total = sum(math.log((pairs[held_out[i - before:i + 1]] + 0.01) / (contexts[held_out[i - before:i]] + 0.01 * 256))
                for i in range(before, len(held_out)))
    return -total / (len(held_out) - before)


def common_answer(train_text, asked, kind):
    """Always give the training split's most frequent answer."""
    guess = Counter(q.answer for q in questions(train_text) if q.kind == kind).most_common(1)[0][0]
    return accuracy(asked, [guess] * len(asked), kind)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=Path("data/tiny-text"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--final-test", action="store_true", help="score the test split; do this once, at the end")
    p.add_argument("--output", type=Path, help="folder for receipt.json")
    a = p.parse_args()
    if a.output and a.output.exists() and any(a.output.iterdir()):
        p.error("output folder is not empty")
    split = "test" if a.final_test else "validation"
    model = load(a.checkpoint, a.device)
    run = Run(seeds=[torch.load(a.checkpoint, map_location="cpu", weights_only=True)["run"]["seed"]])
    train_text, text = (a.data / "train.txt").read_text(), (a.data / f"{split}.txt").read_text()
    asked = questions(text)
    replies = answer_all(model, asked)
    loss = mean_loss(model, read_bytes(a.data / f"{split}.txt")[0].to(a.device))
    rows = [metric("loss", "Loss, this model", loss, split, "nats per byte")]
    for before, name in [(0, "byte frequencies"), (1, "previous byte"), (4, "previous four bytes")]:
        rows.append(metric(f"count{before}_loss", f"Loss, counting: {name}",
                           ngram_loss(train_text.encode(), text.encode(), before), split, "nats per byte"))
    for kind in KINDS.values():
        rows.append(metric(f"{kind}_accuracy", f"Exact {kind} answers, this model", accuracy(asked, replies, kind), split, "%", 1))
        rows.append(metric(f"{kind}_common", f"Exact {kind} answers, always the commonest", common_answer(train_text, asked, kind), split, "%", 1))
    trick = two_record_questions()
    replies = answer_all(model, [q for q, _ in trick])
    rows.append(metric("older_right", "Two records, asked about the first: right", 100 * sum(q.answer == r for (q, _), r in zip(trick, replies)) / len(trick), "new format", "%", 1))
    rows.append(metric("older_nearer", "Two records, asked about the first: gave the second one's room", 100 * sum(near == r for (_, near), r in zip(trick, replies)) / len(trick), "new format", "%", 1))
    for row in rows:
        print(f"{row['label']:<65} {row['value']:8.3f} {row.get('unit', '')}")
    if a.output:
        print("Saved", run.save(a.output / "receipt.json", metrics=rows))


if __name__ == "__main__":
    main()
