"""Put facts into the weights by continued pretraining, then change the facts.

  python facts_in_weights.py --out runs/facts

Four ways to answer, on the old warehouse and on the new one:
  untouched model, untouched model + the current record, trained model, trained model + the current record.
"""
import argparse
import gc
import json
import math

import torch

import common
import facts
from receipt import Run, metric

BASE_MODEL, BASE_REVISION = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"


def measure(model, tokenizer, current, old, moved, raw):
    """Share right about the CURRENT warehouse, with and without the current record in the prompt."""
    rules = common.generate(model, tokenizer, [facts.rule_question(x) for x in facts.ROOMS], 8)
    out = {"rule": sum(t.startswith(room) for t, room in zip(rules, facts.ROOMS.values())) / len(rules)}
    raw["rules"] = rules
    for source in ("memory", "record"):
        seen = lambda p: current[p] if source == "record" else None
        parts = sorted(current)
        bins = common.generate(model, tokenizer, [facts.bin_question(p, seen(p)) for p in parts], 8)
        rooms = common.generate(model, tokenizer, [facts.room_question(p, seen(p)) for p in parts], 8)
        raw[source] = {p: [current[p], b, r] for p, b, r in zip(parts, bins, rooms)}
        bin_right = {p: t.startswith(current[p]) for p, t in zip(parts, bins)}
        room_right = {p: t.startswith(facts.ROOMS[current[p][0]]) for p, t in zip(parts, rooms)}
        stale = {p: t.startswith(old[p]) for p, t in zip(parts, bins)}
        share = lambda d, keys: sum(d[k] for k in keys) / max(1, len(keys))
        out |= {f"{source}_bin": share(bin_right, parts), f"{source}_room": share(room_right, parts)}
        if moved:
            out |= {f"{source}_bin_moved": share(bin_right, moved), f"{source}_room_moved": share(room_right, moved), f"{source}_bin_stale": share(stale, moved)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, nargs="*", default=[5e-6, 1e-5, 2e-5], help="a gentle, a medium and a strong run")
    a = p.parse_args()
    out, run = common.fresh_folder(a.out), Run(range(a.seeds))
    tokenizer = common.load_tokenizer(BASE_MODEL, BASE_REVISION)
    ordinary = [common.encode({"text": t}, tokenizer) for t in facts.ORDINARY]
    results, answers = [], {}

    def report(model, label, seed, old, new, moved):
        loss = common.mean_loss(model, ordinary, tokenizer.pad_token_id)
        for version, current in (("before the move", old), ("after the move", new)):
            row = {"label": label, "seed": seed, "warehouse": version, "ordinary_loss": loss, "ordinary_perplexity": math.exp(loss)}
            results.append(row | measure(model, tokenizer, current, old, sorted(moved) if current is new else [],
                                         answers.setdefault(f"{label} {seed} {version}", {})))
            print(f"{label:<18} seed {seed} {version:<16}" + "  ".join(f"{k} {v:.2f}" for k, v in results[-1].items() if isinstance(v, float)), flush=True)

    for seed in range(a.seeds):
        old, new, moved = facts.make_world(seed)
        model = common.load_model(BASE_MODEL, BASE_REVISION)
        report(model, "untouched", seed, old, new, moved)
        del model
        pages = [common.encode(r, tokenizer) for r in facts.documents(old, seed, per_part=40)]
        for lr in a.lr:
            model = common.load_model(BASE_MODEL, BASE_REVISION, "full")
            common.train(model, pages, tokenizer.pad_token_id, a.steps, lr, seed=seed)
            report(model, f"trained lr {lr:g}", seed, old, new, moved)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    (out / "answers.json").write_text(json.dumps(answers, indent=1))
    (out / "results.json").write_text(json.dumps(results, indent=1))
    run.save(out / "receipt.json", [metric(f"{r['label']}_{r['seed']}_{r['warehouse'].split()[0]}_{k}", f"{r['label']} seed {r['seed']}, {r['warehouse']}: {k.replace('_', ' ')}", v, detail=True)
                                    for r in results for k, v in r.items() if isinstance(v, float)])


if __name__ == "__main__":
    main()
