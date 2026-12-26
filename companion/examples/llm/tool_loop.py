"""Teach two tools, then score isolated decisions and the whole closed loop.

  python tool_loop.py --out runs/tools                 validation parts
  python tool_loop.py --out runs/tools-test --final-test

Two adapters see the same questions for the same number of updates. One learns from transcripts
recorded while every lookup worked. The other's transcripts include lookups that time out.
"""
import argparse
import gc
import json

import torch

import catalog
import common
from receipt import Run, metric


def measure(model, tokenizer, clean, faulty):
    def answer(batch):
        return common.generate(model, tokenizer, [common.render(tokenizer, m, t) for m, t in batch], 96)

    def isolated(episodes):
        """Every decision starts from the recorded history, however wrong the model's previous turn was."""
        rows = [(e, r["messages"]) for e in episodes for r in catalog.decisions(e)]
        texts = answer([(m[:-1], e["tools"]) for e, m in rows])
        right = [catalog.same_decision(m[-1], t, e["request"], e["faults"]) for (e, m), t in zip(rows, texts)]
        broken = {e["source_id"] for (e, _), ok in zip(rows, right) if not ok}
        return sum(right) / len(right), {e["source_id"] for e in episodes} - broken

    share = lambda runs: sum(r["end"] == "right" for r in runs) / max(1, len(runs))
    decisions_clean, perfect = isolated(clean)
    decisions_faulty, _ = isolated(faulty)
    healthy, live = catalog.closed_loop(clean, answer), catalog.closed_loop(faulty, answer)
    once, never = [r for r in live if r["faults"] == 1], [r for r in live if r["faults"] == 99]
    # Episodes where every isolated decision was right on the clean recording, yet the live loop failed.
    betrayed = [r | {"source_id": e["source_id"]} for e, r in zip(faulty, live) if e["source_id"] in perfect and r["end"] != "right"]
    out = {"decisions_clean": decisions_clean, "episodes_all_decisions_right": len(perfect) / len(clean),
           "decisions_faulty": decisions_faulty, "loop_healthy": share(healthy), "loop_live": share(live),
           "loop_timeout_once": share(once), "loop_timeout_forever": share(never),
           "ran_out_of_turns": sum(r["end"] == "ran out of turns" for r in live) / len(live),
           "invented_after_timeout": sum(r["end"] == "wrong answer" and bool(catalog.stated_counts(r)) for r in never) / max(1, len(never)),
           "looked_perfect_but_failed": len(betrayed) / max(1, len(perfect))}
    # Compare the actual sequence of tool names and arguments as well as the final reply.
    def calls(messages):
        return [call["function"] for m in messages for call in m.get("tool_calls", [])]

    permanent = [(r, e) for r, e in zip(live, faulty, strict=True) if r["faults"] == 99]
    out["timeout_exact"] = sum(r["end"] == "right" and calls(r["messages"]) == calls(e["messages"])
                               and r["messages"][-1]["content"] == e["messages"][-1]["content"]
                               for r, e in permanent) / max(1, len(permanent))
    return out, betrayed, live


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--final-test", action="store_true")
    a = p.parse_args()
    out, run = common.fresh_folder(a.out), Run(range(a.seeds))
    tokenizer = common.load_tokenizer()
    split = "test" if a.final_test else "valid"
    clean, faulty = (catalog.make_episodes(split, 150, 0, f) for f in (False, True))
    results, traces = [], {}

    def report(model, label, seed=None):
        numbers, betrayed, live = measure(model, tokenizer, clean, faulty)
        results.append({"label": label, "seed": seed} | numbers)
        traces[f"{label} {seed}"] = {"looked_perfect_but_failed": betrayed[:5], "live": [
            {"end": r["end"], "faults": r["faults"], "calls": r["calls"], "last": r["messages"][-1]["content"]} for r in live]}
        print(f"{label:<20}" + "  ".join(f"{k} {v:.2f}" for k, v in numbers.items()), flush=True)

    report(common.load_model(), "untouched")
    for seed in range(a.seeds):
        for label, with_faults in (("clean transcripts", False), ("with timeouts", True)):
            episodes = catalog.make_episodes("train", a.episodes, 0, with_faults)
            rows = [common.encode(d, tokenizer, 1024) for e in episodes for d in catalog.decisions(e)]
            torch.manual_seed(seed)
            model = common.load_model(mode="lora")
            common.train(model, rows, tokenizer.pad_token_id, a.steps, 1e-4, seed=seed)
            report(model, label, seed)
            if a.final_test is False and seed == 0:
                model.save_pretrained(out / label.replace(" ", "-"))
            del model
            gc.collect()
            torch.cuda.empty_cache()
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "traces.json").write_text(json.dumps(traces, indent=1))
    run.save(out / "receipt.json", [metric(f"{r['label'].replace(' ', '_')}_{r['seed']}_{k}", f"{r['label']} seed {r['seed']}: {k.replace('_', ' ')}", v, split, detail=True)
                                    for r in results for k, v in r.items() if k not in ("label", "seed")])


if __name__ == "__main__":
    main()
