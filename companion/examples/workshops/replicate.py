"""Compare a complete independent validation run with the published predictions."""

import argparse
import json
from pathlib import Path

from audit import ROOT, SEEDS, digest, filename, load, recipes
from walk import walk


def compare(study, root):
    for base in [ROOT / "records", root]:
        walk(study, root=base)
    counts = dict(decisions=0, changed=0)
    evidence = {}
    for n in range(1, len(recipes(study)) + 1):
        original, repeat = [
            load(filename(base, study, n, "validation"))
            for base in (ROOT / "records", root)
        ]
        if original["gold"] != repeat["gold"]:
            raise ValueError("replication has different cases")
        for a, b in zip(original["predictions"], repeat["predictions"], strict=True):
            counts["decisions"] += len(original["gold"])
            counts["changed"] += sum(
                a["answers"][k] != b["answers"][k] for k in original["gold"]
            )
            evidence[f"{n}-{b['seed']}"] = dict(
                weights=b["weights"], answers=digest(b["answers"])
            )
    return {**counts, "states": evidence}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--study", choices=SEEDS)
    args = cli.parse_args()
    studies = [args.study] if args.study else SEEDS
    print(json.dumps({s: compare(s, args.root) for s in studies}, indent=2))
