"""Records, option order, probabilities and scores. Standard library only."""
import json
import math
import random
from pathlib import Path


def read_rows(path, labeled=True):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for n, row in enumerate(rows, 1):
        for key in ("id", "group", "state", "question"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{path}:{n}: {key} must be a nonempty string")
        names = [o["id"] for o in row["options"]]
        if len(names) < 2 or len(set(names)) != len(names) or not all(o["text"] for o in row["options"]):
            raise ValueError(f"{path}:{n}: need two or more options with unique ids and nonempty text")
        if labeled and row.get("label") not in names:
            raise ValueError(f"{path}:{n}: label must be the id of an option")
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: empty file or repeated id")
    return rows


def read_splits(folder, names):
    """Load splits and refuse to continue if one group appears in two of them."""
    splits = {name: read_rows(Path(folder) / f"{name}.jsonl") for name in names}
    owner = {}
    for name, rows in splits.items():
        for group in {r["group"] for r in rows}:
            if owner.setdefault(group, name) != name:
                raise ValueError(f"group {group} is in both {owner[group]} and {name}")
    return splits


def reorder(row, rng):
    """Shuffle the options. The label is an id, so it still names the right one."""
    return {**row, "options": rng.sample(row["options"], len(row["options"]))}


def target(row):
    return [o["id"] for o in row["options"]].index(row["label"]) if "label" in row else -1


def encode(row, tokenizer, max_length=320):
    """Token ids, the last position of every option, and the last position of all.

    Each part is tokenized on its own so that we know exactly where every option ends.
    """
    ids, ends = [], []

    def add(text):
        ids.extend(tokenizer.encode(text, add_special_tokens=False))
        return len(ids) - 1

    add(f"Message:\n{row['state']}\nQuestion:\n{row['question']}\n")
    for option in row["options"]:
        ends.append(add(f"Option: {option['text']}\n"))
    readout = add("Decision:")
    if len(ids) > max_length:
        raise ValueError(f"{row['id']}: {len(ids)} tokens is over {max_length}; cutting could remove the evidence")
    return ids, ends, readout


def softmax(logits, temperature=1.0):
    if not logits or not all(math.isfinite(z) for z in logits) or not temperature > 0:
        raise ValueError("need finite logits and a positive temperature")
    top = max(logits)
    exp = [math.exp((z - top) / temperature) for z in logits]
    return [e / sum(exp) for e in exp]


def score(predictions, temperature=1.0):
    """Accuracy, two probability scores, and a reliability table with counts."""
    hits, nll, brier = 0, 0.0, 0.0
    bins = [[0, 0.0, 0] for _ in range(10)]  # count, summed confidence, correct
    for item in predictions:
        p, y = softmax(item["logits"], temperature), item["target"]
        hit = p.index(max(p)) == y
        hits += hit
        nll -= math.log(max(p[y], 1e-12))
        brier += sum((q - (i == y)) ** 2 for i, q in enumerate(p))
        b = bins[min(9, int(max(p) * 10))]
        b[0], b[1], b[2] = b[0] + 1, b[1] + max(p), b[2] + hit
    n = len(predictions)
    table = [{"from": i / 10, "count": c, "confidence": s / c, "accuracy": h / c} for i, (c, s, h) in enumerate(bins) if c]
    return {"count": n, "accuracy": hits / n, "nll": nll / n, "brier": brier / n,
            "calibration_error": sum(abs(b["confidence"] - b["accuracy"]) * b["count"] for b in table) / n, "reliability": table}


def fit_temperature(predictions):
    """The one number that makes these probabilities least surprising. A grid from 0.1 to 10."""
    return min((10 ** (i / 100 - 1) for i in range(201)), key=lambda t: score(predictions, t)["nll"])


def confident(predictions, temperature):
    """(highest probability, was it right?) for each decision."""
    rows = []
    for item in predictions:
        p = softmax(item["logits"], temperature)
        rows.append((max(p), p.index(max(p)) == item["target"]))
    return rows


def choose_threshold(predictions, temperature, allowed_error):
    """The lowest confidence at which the decisions we keep are wrong at most this often. None if there is none."""
    best, wrong = None, 0
    rows = sorted(confident(predictions, temperature), reverse=True)
    for kept, (p, right) in enumerate(rows, 1):
        wrong += not right
        last_of_ties = kept == len(rows) or rows[kept][0] < p
        if last_of_ties and wrong / kept <= allowed_error:
            best = p
    return best


def selective(predictions, temperature, threshold):
    """Coverage: the share we act on. Risk: the share of those that is wrong."""
    kept = [right for p, right in confident(predictions, temperature) if threshold is not None and p >= threshold]
    return {"coverage": len(kept) / len(predictions), "risk": 1 - sum(kept) / len(kept) if kept else None}


def group_interval(predictions, draws=2000, seed=0):
    """95% interval for accuracy, resampling whole groups because records in a group are related."""
    groups = {}
    for item in predictions:
        groups.setdefault(item["group"], []).append(item["logits"].index(max(item["logits"])) == item["target"])
    rng, names, means = random.Random(seed), sorted(groups), []
    for _ in range(draws):
        hits = [h for name in rng.choices(names, k=len(names)) for h in groups[name]]
        means.append(sum(hits) / len(hits))
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws)]
