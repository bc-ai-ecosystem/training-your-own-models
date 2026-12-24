"""Write small synthetic train, validation and test texts about household objects.

    python examples/tiny-transformer/make_data.py --output data/tiny-text

Every record is followed by two questions about it. An entity number appears in one
split only. Standard library only; the same seed always gives the same bytes.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

COLORS = ["red", "blue", "green", "white", "black"]
OBJECTS = ["lamp", "clock", "radio", "fan"]
ROOMS = ["kitchen", "office", "studio", "hall"]
SPLITS = {"train": 800, "validation": 200, "test": 200}


def record(entity, rng):
    color, thing, room = rng.choice(COLORS), rng.choice(OBJECTS), rng.choice(ROOMS)
    return (f"Record {entity}: the {color} {thing} is in the {room}. Its switch is {rng.choice(['on', 'off'])}.\n"
            f"Question: Where is {entity}? Answer: the {room}.\n"
            f"Question: What color is {entity}? Answer: {color}.\n\n")


def make_splits(seed):
    rng = random.Random(seed)
    numbers = iter(rng.sample(range(10_000), sum(SPLITS.values())))
    return {name: "".join(record(f"item{next(numbers):04d}", rng) for _ in range(count))
            for name, count in SPLITS.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=Path("data/tiny-text"))
    p.add_argument("--seed", type=int, default=401)
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error("output is not empty; choose a new directory")
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = {"source": "made by make_data.py", "seed": a.seed, "split_unit": "entity number", "splits": {}}
    for name, text in make_splits(a.seed).items():
        raw = text.encode()
        (a.output / f"{name}.txt").write_bytes(raw)
        manifest["splits"][name] = {"records": SPLITS[name], "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
