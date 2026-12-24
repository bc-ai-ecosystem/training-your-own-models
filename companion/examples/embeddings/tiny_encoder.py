"""Train a tiny text encoder from random weights, on pairs that share no words.

A query says "loo tap dripping"; the matching document says "faucet leaking bathroom". Keyword
search scores zero, because no word appears on both sides. The encoder is never told which
words mean the same thing: it only sees which query belongs to which document.

    python tiny_encoder.py --out runs/tiny                 # train, report validation
    python tiny_encoder.py --out runs/tiny-final --final-test
    python tiny_encoder.py --out runs/tiny-sweep --sweep   # batch size, accumulation, false negatives
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402

# Each line is one meaning: words a customer uses | words the manual uses | a customer word kept out of training.
THINGS = """tap spigot | faucet valve | spout
fridge icebox | refrigerator chiller | cooler
telly tv | television screen | box
sofa settee | couch loveseat | divan
lamp torch | light luminaire | lantern
cooker hob | stove range | oven
bin wastebasket | trashcan receptacle | dustbin
lift hoist | elevator platform | dumbwaiter
hoover sweeper | vacuum cleaner | dustbuster
curtain blind | drape shade | shutter
rug mat | carpet runner | flooring
door gate | entrance portal | hatch"""
FAULTS = """dripping weeping | leaking seeping | oozing
smashed cracked | broken fractured | shattered
stuck jammed | seized immobile | wedged
noisy loud | rattling buzzing | squeaky
hot scorching | overheating warm | boiling
smelly stinking | odorous musty | whiffy
wobbly shaky | loose unstable | rickety
dead kaput | unpowered inoperative | lifeless
filthy grubby | dirty stained | mucky
missing lost | absent removed | vanished
rusty flaky | corroded oxidised | pitted
slow sluggish | delayed lagging | crawling"""
PLACES = """loo washroom | bathroom lavatory | restroom
hall corridor | passage foyer | hallway
attic loft | roofspace garret | eaves
cellar basement | undercroft vault | crypt
garden yard | grounds lawn | patio
garage carport | workshop outbuilding | shed
bedroom dorm | sleeping quarters | nursery
office study | workspace bureau | den
canteen cafe | kitchen galley | diner
stairs steps | landing stairway | staircase
porch veranda | entryway vestibule | stoop
shop store | showroom retail | boutique"""
SLOTS = [[[side.split() for side in line.split("|")] for line in block.splitlines()] for block in (THINGS, FAULTS, PLACES)]
WORDS = ["<unseen>"] + [w for slot in SLOTS for meaning in slot for side in meaning for w in side]
INDEX = {w: i for i, w in enumerate(WORDS)}


def split_meanings(seed=0):
    """Every combination of thing, fault and place, shuffled once. Test combinations are new; their words are not."""
    every = [(a, b, c) for a in range(12) for b in range(12) for c in range(12)]
    random.Random(seed).shuffle(every)
    return {"train": every[:1200], "val": every[1200:1400], "test": every[1400:]}


def write_text(meaning, side, rng, unseen_word=False):
    """side 0 = customer wording, side 1 = manual wording. Word order is random and carries no meaning."""
    words = [rng.choice(SLOTS[slot][m][side]) for slot, m in enumerate(meaning)]
    if unseen_word:
        slot = rng.randrange(3)
        words[slot] = SLOTS[slot][meaning[slot]][2][0]
    rng.shuffle(words)
    return " ".join(words)


def ids(texts):
    return torch.tensor([[INDEX[w] for w in t.split()] for t in texts])


class TinyEncoder(torch.nn.Module):
    """Look up one vector per word, average them, mix, scale to length one."""

    def __init__(self, width=64):
        super().__init__()
        self.words = torch.nn.Embedding(len(WORDS), width)
        self.mix = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.GELU(), torch.nn.Linear(width, width))

    def forward(self, token_ids):
        return F.normalize(self.mix(self.words(token_ids).mean(1)), dim=-1)


def contrastive_loss(queries, documents, scale=20.0, same_meaning=None):
    """Row i must pick document i out of the batch. same_meaning[i, j] hides j from row i."""
    scores = scale * queries @ documents.T
    if same_meaning is not None:
        hide = same_meaning & ~torch.eye(len(scores), dtype=torch.bool)
        scores = scores.masked_fill(hide, float("-inf"))
    return F.cross_entropy(scores, torch.arange(len(scores)))


def make_batch(meanings, size, rng, duplicates=0.0):
    """`duplicates` is the share of rows whose meaning repeats an earlier row in different words."""
    fresh = max(1, round(size * (1 - duplicates)))
    chosen = rng.sample(meanings, fresh)
    chosen += [chosen[i % fresh] for i in range(size - fresh)]
    same = torch.tensor([[a == b for b in chosen] for a in chosen]) if duplicates else None
    return ids([write_text(m, 0, rng) for m in chosen]), ids([write_text(m, 1, rng) for m in chosen]), same


@torch.no_grad()
def evaluate(model, meanings, unseen_word=False):
    """One document per meaning; three queries per document. Returns recall@1 over the whole split."""
    rng = random.Random(123)
    documents = ids([write_text(m, 1, rng) for m in meanings])
    queries = ids([write_text(m, 0, rng, unseen_word) for m in meanings for _ in range(3)])
    best = (model(queries) @ model(documents).T).argmax(1)
    return (best == torch.arange(len(meanings)).repeat_interleave(3)).float().mean().item()


def keyword_overlaps(meanings):
    """How many query-document pairs share even one word? Keyword search can rank only those."""
    rng = random.Random(123)
    documents = [set(write_text(m, 1, rng).split()) for m in meanings]
    queries = [set(write_text(m, 0, rng).split()) for m in meanings]
    return sum(bool(q & d) for q in queries for d in documents)


def train(seed, updates=600, batch=64, accumulate=1, duplicates=0.0, mask=False, lr=3e-3, scale=20.0, watch=0):
    torch.manual_seed(seed)
    rng, data = random.Random(seed), split_meanings()
    model = TinyEncoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history, losses = [(0, evaluate(model, data["val"]))], []
    for step in range(1, updates + 1):
        optimizer.zero_grad()
        for _ in range(accumulate):  # each pass is its own batch, with its own negatives
            queries, documents, same = make_batch(data["train"], batch, rng, duplicates)
            loss = contrastive_loss(model(queries), model(documents), scale, same if mask else None)
            (loss / accumulate).backward()
        optimizer.step()
        losses.append(loss.item())
        if watch and step % watch == 0:
            history.append((step, evaluate(model, data["val"])))
            print(f"  update {step:4d}  loss {loss.item():.3f}  validation recall@1 {history[-1][1]:.3f}", flush=True)
    return model, history, sum(losses[-20:]) / 20


def average(rows):
    mean = sum(rows) / len(rows)
    return mean, min(rows), max(rows)


def sweep(seeds, val):
    """150 updates each, except the row that spends the same pairs on more updates."""
    settings = {f"batch-{b}": dict(batch=b) for b in (2, 4, 8, 16, 32, 64, 128)}
    settings["batch-16-accumulated-8"] = dict(batch=16, accumulate=8)
    settings["batch-16-updates-1200"] = dict(batch=16, updates=1200)
    for copies, share in ((2, 0.5), (4, 0.75)):
        settings[f"copies-{copies}"] = dict(duplicates=share)
        settings[f"copies-{copies}-hidden"] = dict(duplicates=share, mask=True)
    results = {}
    for name, options in settings.items():
        rows = []
        for seed in seeds:
            model, _, loss = train(seed, **{"updates": 150, **options})
            rows.append({"recall@1": evaluate(model, val), "loss": loss})
        results[name] = rows
        mean, low, high = average([r["recall@1"] for r in rows])
        print(f"{name:24s} recall@1 {mean:.3f}  range {low:.3f}-{high:.3f}  final loss {average([r['loss'] for r in rows])[0]:.3f}", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--updates", type=int, default=600)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--sweep", action="store_true", help="compare batch sizes, accumulation and false negatives")
    ap.add_argument("--final-test", action="store_true", help="also score the test combinations, once, at the end")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True)  # refuses to overwrite an earlier run
    torch.set_num_threads(4)
    run, data = Run(a.seeds), split_meanings()
    size = sum(p.numel() for p in TinyEncoder().parameters())
    print(f"{size:,} parameters; {len(WORDS) - 1} words; word overlaps between validation queries and documents: "
          f"{keyword_overlaps(data['val'])}")
    if a.sweep:
        results = sweep(a.seeds, data["val"])
        (out / "sweep.json").write_text(json.dumps(results, indent=1))
        run.save(out / "receipt.json", [metric(f"{k}-{m}", f"{k}, {m}", average([r[m] for r in v])[0], "validation" if m == "recall@1" else "train")
                                          for k, v in results.items() for m in v[0]], per_seed=results)
        return
    rows, histories = [], []
    for seed in a.seeds:
        print(f"seed {seed}")
        model, history, _ = train(seed, a.updates, a.batch, watch=50)
        torch.manual_seed(seed)
        row = {"untrained": evaluate(TinyEncoder(), data["val"]), "val": evaluate(model, data["val"])}
        if a.final_test:
            row |= {"test": evaluate(model, data["test"]), "test_unseen_word": evaluate(model, data["test"], True)}
        print("  ", {k: round(v, 3) for k, v in row.items()})
        rows.append(row)
        histories.append(history)
        torch.save(model.state_dict(), out / f"seed-{seed}.pt")
    metrics = [metric("parameters", "Parameters", size)]
    metrics += [metric(k, k, average([r[k] for r in rows])[0], "test" if "test" in k else "validation") for k in rows[0]]
    run.save(out / "receipt.json", metrics, per_seed=rows, histories=histories)


if __name__ == "__main__":
    main()
