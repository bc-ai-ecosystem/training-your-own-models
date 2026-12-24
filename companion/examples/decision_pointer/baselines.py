"""Three systems that the trained pointer has to beat, writing the same prediction files.

    python baselines.py words  --data data/helpdesk --splits dev calibration --out runs/words
    python baselines.py letter --data data/helpdesk --splits dev calibration --out runs/letter
    python baselines.py text   --data data/helpdesk --splits dev --out runs/text

words   TF-IDF and logistic regression, trained on the same records
letter  the untrained chat model reads the options as A, B, C...; we compare the scores of those letters
text    the same model writes its answer out, one token at a time, and we look for an option in it
rule    a date comparison in ordinary code; answers the refund question only
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

from decisions import read_splits, score, target

NUMBERS = {"one": 7, "two": 14, "three": 21, "four": 28, "six": 42}


def rule(row):
    """Refund question only: read two numbers and compare them."""
    window = int(re.search(r"including (\d+) days", row["question"])[1])
    days = re.search(r"(\d+) days ago", row["state"])
    weeks = re.search(r"(one|two|three|four|six) weeks? ago", row["state"])
    bought = int(days[1]) if days else NUMBERS[weeks[1]] if weeks else None
    answer = "unstated" if bought is None else "yes" if bought <= window else "no"
    return [20.0 if o["id"] == answer else 0.0 for o in row["options"]]


def words(splits, wanted):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    text = lambda rows: [r["question"] + " " + r["state"] for r in rows]
    best = None
    for strength in (0.1, 1, 10, 100):  # chosen on dev
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=strength, max_iter=2000))
        model.fit(text(splits["train"]), [r["label"] for r in splits["train"]])
        names = list(model.classes_)

        def logits(rows):  # keep only the options this record offers
            return [[float(p[names.index(o["id"])]) for o in r["options"]] for r, p in zip(rows, model.predict_log_proba(text(rows)))]
        nll = score(pack(splits["dev"], logits(splits["dev"])))["nll"]
        if best is None or nll < best[0]:
            best = nll, strength, {s: logits(splits[s]) for s in wanted}
    print("chosen C:", best[1])
    return best[2]


def pack(rows, logits):
    return [{"id": r["id"], "group": r["group"], "kind": r.get("kind", "all"), "target": target(r),
             "option_ids": [o["id"] for o in r["options"]], "logits": z} for r, z in zip(rows, logits)]


class ChatModel:
    def __init__(self, local, device, examples):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        source = local or "Qwen/Qwen3-0.6B"
        self.torch, self.device, self.examples = torch, device, examples
        self.tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
        self.letters = [self.tokenizer.encode(c, add_special_tokens=False)[0] for c in "ABCDEFGHI"]

    def batch(self, rows, instruction, answer):
        def turn(r):
            options = "\n".join(f"{c}. {o['text']}" for c, o in zip("ABCDEFGHI", r["options"]))
            return {"role": "user", "content": f"Message:\n{r['state']}\n\nQuestion: {r['question']}\n\nOptions:\n{options}\n\n{instruction}"}
        before = [m for r in self.examples for m in (turn(r), {"role": "assistant", "content": answer(r)})]
        prompts = [self.tokenizer.apply_chat_template(before + [turn(r)], tokenize=False, add_generation_prompt=True,
                                                      enable_thinking=False) for r in rows]
        return self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.device)

    def letter(self, rows):
        with self.torch.no_grad():
            last = self.model(**self.batch(rows, "Reply with the letter of the correct option and nothing else.",
                                           lambda r: "ABCDEFGHI"[target(r)]), logits_to_keep=1).logits[:, -1].float()
        share = last.softmax(-1)
        self.mass = [float(share[i, self.letters[:len(r["options"])]].sum()) for i, r in enumerate(rows)]
        return [last[i, self.letters[:len(r["options"])]].tolist() for i, r in enumerate(rows)]

    def text(self, rows):
        inputs = self.batch(rows, "Reply with the exact text of the correct option and nothing else.",
                            lambda r: r["options"][target(r)]["text"])
        with self.torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=24, do_sample=False)
        return self.tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def find_option(reply, options):
    """Which option did it write? None when the reply names no option, or more than one."""
    plain = lambda s: re.sub(r"[^a-z ]", "", s.lower()).strip()
    hits = [i for i, o in enumerate(options) if plain(o["text"]) in plain(reply)]
    return hits[0] if len(hits) == 1 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system", choices=["words", "letter", "text", "rule"])
    ap.add_argument("--data", default="data/helpdesk")
    ap.add_argument("--splits", nargs="+", default=["dev"], choices=["dev", "calibration", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", type=int, default=0, help="letter and text: show this many solved training records first")
    ap.add_argument("--local", help="folder with a copy of the base model")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    splits = read_splits(a.data, ["train", "dev", *[s for s in a.splits if s != "dev"]])
    out = Path(a.out)
    out.mkdir(parents=True)
    notes = {}
    if a.system == "words":
        found = words(splits, a.splits)
    elif a.system == "rule":
        found = {}
        for s in a.splits:
            splits[s] = [r for r in splits[s] if r.get("kind") == "refund"]
            found[s] = [rule(r) for r in splits[s]]
    else:
        examples = random.Random(0).sample(splits["train"], a.shots)
        chat, found = ChatModel(a.local, a.device, examples), {}
        for s in a.splits:
            rows, started, results, mass = splits[s], time.perf_counter(), [], []
            for i in range(0, len(rows), 16):
                results += getattr(chat, a.system)(rows[i:i + 16])
                mass += chat.mass if a.system == "letter" else []
            notes[s] = {"seconds_per_decision": (time.perf_counter() - started) / len(rows)}
            if a.system == "letter":
                notes[s]["mean_probability_on_the_letters"] = sum(mass) / len(mass)
                found[s] = results
            else:
                picks = [find_option(reply, r["options"]) for reply, r in zip(results, rows)]
                notes[s]["replies_naming_no_single_option"] = sum(p is None for p in picks)
                (out / f"replies-{s}.json").write_text(json.dumps(results, indent=1))
                # Text carries no probability. An unusable reply is a wrong answer, so it points at a wrong option.
                found[s] = [[1.0 if i == (p if p is not None else (target(r) + 1) % len(r["options"])) else 0.0
                             for i in range(len(r["options"]))] for p, r in zip(picks, rows)]
    for s in a.splits:
        predictions = pack(splits[s], found[s])
        (out / f"{s}.json").write_text(json.dumps(predictions, indent=1))
        print(f"{a.system} on {s}: accuracy {score(predictions)['accuracy']:.3f}", notes.get(s, ""))
    (out / "notes.json").write_text(json.dumps(notes, indent=1))


if __name__ == "__main__":
    main()
