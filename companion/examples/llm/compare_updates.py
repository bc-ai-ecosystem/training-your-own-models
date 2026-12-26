"""Controlled comparisons on the status-note task. One thing changes in each study.

  python compare_updates.py prompt   --out runs/prompt      no training: rules only, then rules + 4 examples
  python compare_updates.py lr       --out runs/lr          choose a learning rate for each method, on validation
  python compare_updates.py methods  --out runs/methods     LoRA against every weight, 3 seeds; QLoRA once
  python compare_updates.py fourbit  --out runs/fourbit     the untouched model in four bits, then QLoRA, 3 seeds
  python compare_updates.py size     --out runs/size        25, 100 or 400 examples, same number of updates
  python compare_updates.py rank     --out runs/rank        LoRA rank 1 to 32
  python compare_updates.py shortcut --out runs/shortcut    400 examples that never show an unknown plan

Every study scores the validation jobs. Add --final-test once, at the end, to score the test jobs instead.
"""
import argparse
import gc
import json
import time

import torch

import common
import retention
import updates
from receipt import Run, metric

STEPS = 150
LR = {"lora": 1e-4, "qlora": 1e-4, "full": 3e-6}  # the winners of the lr study


class Bench:
    def __init__(self, split):
        self.tokenizer = common.load_tokenizer()
        self.rows = updates.make_rows(split, 200, 0)
        self.valid = [common.encode(r, self.tokenizer) for r in updates.make_rows("valid", 80, 0)]
        self.questions = retention.questions()
        self.answers, self.before = {}, None

    def ask(self, model, conversations, max_new_tokens=80):
        return common.generate(model, self.tokenizer, [common.render(self.tokenizer, c) for c in conversations], max_new_tokens)

    def measure(self, model, label, conversations=None):
        answers = self.ask(model, conversations or [r["messages"][:-1] for r in self.rows])
        general = self.ask(model, [q["messages"] for q in self.questions], 24)
        self.before = self.before or general  # the first model measured is always the untouched one
        self.answers[label] = {"notes": answers, "general": general}
        out = updates.score(self.rows, answers) | retention.score(self.questions, general, self.before)
        print(f"{label:<24}" + "  ".join(f"{k} {out[k]:.3f}" for k in ("correct", "exact", "format", "unsupported", "unknown_plan_invented", "retained")), flush=True)
        return out

    def trial(self, label, data, mode="lora", rank=8, seed=0, lr=None):
        """Train from the untouched model, then measure. Peak memory covers training only."""
        torch.manual_seed(seed)
        model = common.load_model(mode=mode, rank=rank)
        counts = common.count_parameters(model)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        curve = common.train(model, data, self.tokenizer.pad_token_id, STEPS, lr or LR[mode], seed=seed,
                             valid=self.valid, log=lambda *_: None)
        seconds, peak = time.perf_counter() - start, torch.cuda.max_memory_allocated() / 2**20
        out = self.measure(model, label) | {
            "label": label, "mode": mode, "rank": rank, "seed": seed, "lr": lr or LR[mode], "examples": len(data), "steps": STEPS,
            "trainable": counts["trainable"], "train_s": seconds, "peak_mib": peak, "valid_loss": curve[-1][1], "curve": curve}
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return out

    def untouched(self, shots=0):
        model = common.load_model()
        out = [self.measure(model, "rules only") | {"label": "rules only"}]
        if shots:
            examples = updates.make_rows("train", 40, 99)
            picked = [next(e for e in examples if e["facts"]["status"] == s and e["facts"]["plan"] == plan)
                      for s, plan in [("partly done", "none"), ("done", "dated"), ("blocked", "none"), ("partly done", "undated")]][:shots]
            out.append(self.measure(model, "rules + 4 examples", updates.few_shot(self.rows, picked)) | {"label": "rules + 4 examples"})
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("study", choices=["prompt", "lr", "methods", "fourbit", "size", "rank", "shortcut"])
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--lora-lr", type=float, nargs="*", default=[3e-5, 1e-4, 5e-4, 2e-3])
    p.add_argument("--full-lr", type=float, nargs="*", default=[3e-6, 1e-5, 3e-5, 1e-4])
    p.add_argument("--sizes", type=int, nargs="*", default=[25, 100, 400])
    p.add_argument("--final-test", action="store_true")
    a = p.parse_args()
    out = common.fresh_folder(a.out)
    seeds = range(1 if a.study in ("prompt", "lr") else a.seeds)
    run, bench = Run(seeds), Bench("test" if a.final_test else "valid")
    encode = lambda rows: [common.encode(r, bench.tokenizer) for r in rows]
    full_set = encode(updates.make_rows("train", 400, 0))
    results = bench.untouched(shots=4 if a.study == "prompt" else 0)
    if a.study == "lr":
        for mode, rates in (("lora", a.lora_lr), ("full", a.full_lr)):
            results += [bench.trial(f"{mode} lr {lr:g}", full_set, mode, lr=lr) for lr in rates]
    if a.study == "fourbit":  # a new adapter starts at zero, so this is the untouched model, only stored in four bits
        model = common.load_model(mode="qlora")
        results.append(bench.measure(model, "untouched, 4 bit") | {"label": "untouched, 4 bit"})
        del model
    for seed in seeds:
        if a.study == "fourbit":
            results.append(bench.trial(f"qlora seed {seed}", full_set, "qlora", seed=seed))
        elif a.study == "methods":
            results += [bench.trial(f"{mode} seed {seed}", full_set, mode, seed=seed) for mode in ("lora", "full")]
            if seed == 0:  # QLoRA's claim is about memory, which does not vary between seeds
                results.append(bench.trial("qlora seed 0", full_set, "qlora"))
        elif a.study == "size":  # nested sets: the first 25 are inside the first 100, and so on
            results += [bench.trial(f"{n} examples seed {seed}", full_set[:n], seed=seed) for n in a.sizes]
        elif a.study == "rank":
            results += [bench.trial(f"rank {r} seed {seed}", full_set, rank=r, seed=seed) for r in (1, 2, 8, 32)]
        elif a.study == "shortcut":
            sets = {"all plans": full_set, "no unknown plans": encode(updates.make_rows("train", 400, 0, plans=["dated", "dated", "undated"]))}
            results += [bench.trial(f"{name} seed {seed}", data, seed=seed) for name, data in sets.items()]
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "answers.json").write_text(json.dumps(bench.answers, indent=1, ensure_ascii=False))
    split = "test jobs" if a.final_test else "validation jobs"
    metrics = [metric(f"{r['label'].replace(' ', '_')}_{k}", f"{r['label']}: {k.replace('_', ' ')}", r[k], split, detail=True)
               for r in results for k in ("correct", "exact", "exact_job", "exact_status", "exact_result", "exact_plan", "unsupported", "unknown_plan_invented", "retained", "peak_mib", "train_s") if k in r]
    run.save(out / "receipt.json", metrics)


if __name__ == "__main__":
    main()
