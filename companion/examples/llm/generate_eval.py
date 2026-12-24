"""Write a model's answers to a file, for scoring or for reading. It never runs a tool.

  python generate_eval.py --input data/updates_test.jsonl --output base.jsonl
  python generate_eval.py --input data/updates_test.jsonl --output tuned.jsonl --run runs/lora
  python generate_eval.py --prompt "19 checks passed, one failed. no retry planned." --output one.jsonl --run runs/lora

If the last message of an input row is the reference answer, it is removed first. --raw continues plain text.
"""
import argparse
import json
from pathlib import Path

import common


def load(run=None, device="cuda"):
    """The untouched model, or the model a run produced."""
    if not run:
        return common.load_model(device=device), common.load_tokenizer()
    settings, final = json.loads((Path(run) / "run.json").read_text())["settings"], Path(run) / "final"
    tokenizer = common.load_tokenizer(str(final), None)
    if settings["mode"] == "full":  # final/ is a complete model
        return common.load_model(str(final), None, device=device), tokenizer
    from peft import PeftModel  # final/ is only a correction: it needs its exact base
    base = common.load_model(settings["model"], settings["revision"], device=device)
    return PeftModel.from_pretrained(base, str(final)), tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input")
    source.add_argument("--prompt")
    p.add_argument("--system", help="system message to use with --prompt; default: the status-note rules")
    p.add_argument("--output", required=True)
    p.add_argument("--run")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=128)
    a = p.parse_args()
    if Path(a.output).exists():
        p.error("--output exists; choose a new name to keep the earlier answers")
    if a.prompt:
        import updates
        rows = [{"source_id": "prompt", "text": a.prompt, "messages": [
            {"role": "system", "content": a.system or updates.RULES}, {"role": "user", "content": a.prompt}]}]
    else:
        rows = common.read_jsonl(a.input)
    model, tokenizer = load(a.run, a.device)
    prompts = []
    for r in rows:
        messages = r.get("messages", [])
        messages = messages[:-1] if messages and messages[-1]["role"] == "assistant" else messages
        prompts.append(r["text"] if a.raw else common.render(tokenizer, messages, r.get("tools")))
    answers = common.generate(model, tokenizer, prompts, a.max_new_tokens)
    common.write_jsonl(a.output, [{"source_id": r["source_id"], "text": t, "run": a.run or "base"} for r, t in zip(rows, answers)])
    print(answers[0])


if __name__ == "__main__":
    main()
