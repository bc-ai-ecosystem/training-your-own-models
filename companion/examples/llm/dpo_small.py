"""Direct Preference Optimization on one known bad habit, next to plain controls with the same budget.

  python dpo_small.py --out runs/dpo                 validation jobs
  python dpo_small.py --out runs/dpo-test --final-test

1. Fine-tune on 400 status notes that never show an unknown plan. The model learns to always name one.
2. Let that model answer 400 new training notes. Where it is wrong, keep the pair:
   chosen = the correct note, rejected = what the model really wrote.
3. From the same starting point, train on those pairs for the same number of updates:
   DPO on chosen against rejected, and ordinary supervised training on the chosen notes alone.
4. A third arm also uses supervised training, on all 400 new notes, including those it already got right.
"""
import argparse
import gc
import json
import math

import torch

import common
import retention
import updates
from receipt import Run, metric


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=0.1):
    """Each argument is the total log-probability of one whole answer. Works on floats or tensors.

    z is how much the chosen answer has gained on the rejected one, compared with the reference.
    """
    z = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
    if isinstance(z, float):
        return math.log1p(math.exp(-z))
    return -torch.nn.functional.logsigmoid(z)


def answer_logprob(model, rows, pad_id):
    logp, _ = common.token_logprobs(model, *common.collate(rows, pad_id, model.device))
    return logp.sum(1)


def train_dpo(model, pairs, pad_id, steps, lr, beta, seed, batch=8):
    torch.manual_seed(seed)
    model.eval()
    with torch.no_grad(), common.autocast():  # the new adapter is still zero, so this IS the reference
        for i in range(0, len(pairs), 16):
            part = pairs[i:i + 16]
            for side in ("chosen", "rejected"):
                for p, value in zip(part, answer_logprob(model, [p[side] for p in part], pad_id).tolist()):
                    p[f"ref_{side}"] = value
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer, feed, curve = torch.optim.AdamW(params, lr=lr, weight_decay=0.01), common.batches(pairs, batch, seed), []
    model.train()
    for step in range(steps):
        part = next(feed)
        for group in optimizer.param_groups:
            group["lr"] = common.schedule(step, steps, lr)
        ref = {s: torch.tensor([p[f"ref_{s}"] for p in part], device=model.device) for s in ("chosen", "rejected")}
        with common.autocast():
            logp = {s: answer_logprob(model, [p[s] for p in part], pad_id) for s in ("chosen", "rejected")}
        loss = dpo_loss(logp["chosen"], logp["rejected"], ref["chosen"], ref["rejected"], beta).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        curve.append((step, loss.item(), (logp["chosen"] - ref["chosen"]).mean().item(), (logp["rejected"] - ref["rejected"]).mean().item()))
    return curve


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--dpo-lr", type=float, nargs="+", default=[5e-6, 1e-5])
    p.add_argument("--sft-lr", type=float, nargs="+", default=[5e-5])
    p.add_argument("--all-lr", type=float, nargs="*", default=[2e-4])
    p.add_argument("--final-test", action="store_true")
    a = p.parse_args()
    out, run = common.fresh_folder(a.out), Run(range(a.seeds))
    tokenizer, questions = common.load_tokenizer(), retention.questions()
    rows = updates.make_rows("test" if a.final_test else "valid", 200, 0)
    before, results, curves, samples = None, [], {}, {}
    ask = lambda model, chats, n=80: common.generate(model, tokenizer, [common.render(tokenizer, c) for c in chats], n)

    def measure(model, label, seed):
        nonlocal before
        answers, general = ask(model, [r["messages"][:-1] for r in rows]), ask(model, [q["messages"] for q in questions], 24)
        before = before or general
        words = sum(len(t.split()) for t in answers) / len(answers)
        results.append({"label": label, "seed": seed, "words": words} | updates.score(rows, answers) | retention.score(questions, general, before))
        samples[f"{label} {seed}"] = answers[:20]
        print(f"{label:<28}" + "  ".join(f"{k} {results[-1][k]:.3f}" for k in ("correct", "unknown_plan_invented", "unknown_plan_correct", "known_plan_correct", "retained", "words")), flush=True)

    measure(common.load_model(), "untouched", None)
    lopsided = [common.encode(r, tokenizer) for r in updates.make_rows("train", 400, 0, plans=["dated", "dated", "undated"])]
    fresh = updates.make_rows("train", 400, 1)
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        model = common.load_model(mode="lora")
        common.train(model, lopsided, tokenizer.pad_token_id, 150, 1e-4, seed=seed)
        start = model.merge_and_unload()  # the bad habit is now part of the frozen weights
        measure(start, "start", seed)
        said = ask(start, [r["messages"][:-1] for r in fresh])
        pairs = [{"chosen": common.encode(r, tokenizer),
                  "rejected": common.encode(r | {"messages": r["messages"][:-1] + [{"role": "assistant", "content": t}]}, tokenizer)}
                 for r, t in zip(fresh, said) if not updates.check_note(r["facts"], t)["correct"]]
        print(f"seed {seed}: {len(pairs)} of {len(fresh)} answers were wrong and became pairs", flush=True)
        no_plan = sum(r["facts"]["plan"] == "none" for r, t in zip(fresh, said) if not updates.check_note(r["facts"], t)["correct"])
        results[-1] |= {"pairs": len(pairs), "pairs_without_plan": no_plan, "new_without_plan": sum(r["facts"]["plan"] == "none" for r in fresh)}
        chosen, everything = [p["chosen"] for p in pairs], [common.encode(r, tokenizer) for r in fresh]
        for method, rates in (("dpo", a.dpo_lr), ("sft on chosen", a.sft_lr), ("sft on all new", a.all_lr)):
            for lr in rates:
                torch.manual_seed(seed)
                model = common.add_lora(start, 8)
                if method == "dpo":
                    curves[f"{method} {lr:g} {seed}"] = train_dpo(model, pairs, tokenizer.pad_token_id, a.steps, lr, a.beta, seed)
                else:
                    common.train(model, chosen if method == "sft on chosen" else everything, tokenizer.pad_token_id, a.steps, lr, seed=seed)
                measure(model, f"{method} lr {lr:g}", seed)
                start = model.unload()  # drop this adapter, keep the starting weights
        del model, start
        gc.collect()
        torch.cuda.empty_cache()
    for name, value in (("results", results), ("curves", curves), ("samples", samples)):
        (out / f"{name}.json").write_text(json.dumps(value, indent=1, ensure_ascii=False))
    run.save(out / "receipt.json", [metric(f"{r['label'].replace(' ', '_')}_{r['seed']}_{k}", f"{r['label']} seed {r['seed']}: {k.replace('_', ' ')}", r[k], "test jobs" if a.final_test else "validation jobs", detail=True)
                                    for r in results for k in ("correct", "unknown_plan_invented", "unknown_plan_correct", "known_plan_correct", "retained", "words")])


if __name__ == "__main__":
    main()
