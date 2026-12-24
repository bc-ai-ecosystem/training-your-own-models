"""Shared pieces of the small-language-model projects: data checks, masks, training, generation.

JSONL contracts used throughout:
  chat rows  {"source_id": ..., "messages": [..., {"role": "assistant", ...}], "tools": [...] (optional)}
             the last message is the one supervised target
  text rows  {"source_id": ..., "text": ...}   every token is a target (continued pretraining)
Extra keys are allowed and ignored by training.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shared"))

CHAT_MODEL, CHAT_REVISION = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
IGNORE = -100  # the loss skips positions with this label


# ---------------------------------------------------------------- data

def read_jsonl(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty data file: {path}")
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def check_splits(train_rows, eval_rows):
    """source_id names the original situation. One situation must not sit on both sides."""
    overlap = {r["source_id"] for r in train_rows} & {r["source_id"] for r in eval_rows}
    if overlap:
        raise ValueError(f"Source leakage between splits: {sorted(overlap)}")


def render(tokenizer, messages, tools=None, prompt=True):
    return tokenizer.apply_chat_template(messages, tools=tools, tokenize=False,
                                         add_generation_prompt=prompt, enable_thinking=False)


def encode(row, tokenizer, max_length=512):
    """Token IDs plus labels. Labels are IGNORE wherever the model only reads."""
    if "text" in row:
        ids = tokenizer(row["text"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        labels = list(ids)
    else:
        messages = row["messages"]
        if messages[-1]["role"] != "assistant":
            raise ValueError(f"{row['source_id']}: a training row must end with the target assistant turn")
        prompt = render(tokenizer, messages[:-1], row.get("tools"))
        full = render(tokenizer, messages, row.get("tools"), prompt=False)
        if not full.startswith(prompt):
            raise ValueError("The template changed earlier context: read the rendered text before training")
        prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids = tokenizer(full, add_special_tokens=False)["input_ids"]
        if ids[:len(prefix)] != prefix:
            raise ValueError("Tokenization crosses the prompt boundary: do not guess the mask")
        labels = [IGNORE] * len(prefix) + ids[len(prefix):]
    if len(ids) > max_length:
        raise ValueError(f"{row['source_id']}: {len(ids)} tokens is over {max_length}; shorten the data on purpose")
    return {"ids": ids, "labels": labels}


def collate(batch, pad_id, device="cpu"):
    """Pad on the right. Padding is hidden from attention and from the loss by position, not by token value."""
    import torch
    width = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), IGNORE)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n], labels[i, :n], mask[i, :n] = torch.tensor(b["ids"]), torch.tensor(b["labels"]), 1
    return ids.to(device), labels.to(device), mask.to(device)


# ---------------------------------------------------------------- model

def load_tokenizer(name=CHAT_MODEL, revision=CHAT_REVISION):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=revision)


def load_model(name=CHAT_MODEL, revision=CHAT_REVISION, mode="frozen", rank=8, device="cuda"):
    """mode: frozen (inference), full, lora, qlora."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kwargs = {"revision": revision, "attn_implementation": "sdpa"}
    # Full training keeps FP32 weights and lets autocast use BF16 for the arithmetic.
    # A frozen base can be stored in BF16, because no small update is ever added to it.
    kwargs["dtype"] = torch.float32 if mode == "full" or device == "cpu" else torch.bfloat16
    if mode == "qlora":
        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if mode != "qlora":
        model.to(device)
    if mode in ("lora", "qlora"):
        model = add_lora(model, rank)
    elif mode == "frozen":
        model.requires_grad_(False)
    return model


def add_lora(model, rank):
    from peft import LoraConfig, get_peft_model
    model.requires_grad_(False)
    # alpha = 2 x rank keeps the scale alpha/rank at 2, so changing rank changes only capacity.
    return get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", target_modules="all-linear", r=rank,
                                            lora_alpha=2 * rank, lora_dropout=0.0, bias="none"))


def count_parameters(model):
    unique = {id(p): p for p in model.parameters()}.values()
    return {"total": sum(p.numel() for p in unique), "trainable": sum(p.numel() for p in unique if p.requires_grad)}


# ---------------------------------------------------------------- training

def token_logprobs(model, ids, labels, mask):
    """Log-probability of each supervised token, shape (batch, kept), and which positions count."""
    import torch
    # Position t predicts token t+1. Skip the shared start where nothing is supervised: logits are large.
    first = int((labels != IGNORE).any(0).nonzero()[0])
    keep = ids.shape[1] - max(first - 1, 0)
    logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep, use_cache=False).logits
    targets = labels[:, -keep:][:, 1:]
    counted = targets != IGNORE
    logp = torch.log_softmax(logits[:, :-1].float(), -1).gather(-1, targets.clamp(min=0)[..., None])[..., 0]
    return logp * counted, counted


def autocast():
    import torch
    return torch.autocast("cuda", torch.bfloat16, enabled=torch.cuda.is_available())


def mean_loss(model, rows, pad_id, batch=16):
    """Average surprise per supervised token over a whole split."""
    import torch
    total = count = 0
    model.eval()
    with torch.inference_mode(), autocast():
        for i in range(0, len(rows), batch):
            logp, counted = token_logprobs(model, *collate(rows[i:i + batch], pad_id, model.device))
            total, count = total - logp.sum().item(), count + counted.sum().item()
    return total / count


def batches(rows, size, seed):
    """Endless shuffled batches. Every example is used once before any is used again."""
    rng, order = random.Random(seed), []
    while True:
        while len(order) < size:
            order += rng.sample(range(len(rows)), len(rows))
        picked, order = order[:size], order[size:]
        yield [rows[i] for i in picked]


def schedule(step, steps, lr):
    """A short warm-up, then a straight line down to zero."""
    warmup = max(1, steps // 20)
    return lr * min((step + 1) / warmup, (steps - step) / max(1, steps - warmup))


def train(model, rows, pad_id, steps, lr, batch=8, seed=0, valid=None, every=25, log=print):
    """Plain AdamW on the masked loss. Returns the validation curve [(step, loss), ...]."""
    import torch
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    feed, curve = batches(rows, batch, seed), []

    def check(step):
        curve.append((step, mean_loss(model, valid, pad_id)))
        log(f"step {step:4d}  validation loss {curve[-1][1]:.4f}")

    for step in range(steps):
        if valid and step % every == 0:
            check(step)
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = schedule(step, steps, lr)
        with autocast():
            logp, counted = token_logprobs(model, *collate(next(feed), pad_id, model.device))
        loss = -logp.sum() / counted.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    if valid:
        check(steps)
    return curve


# ---------------------------------------------------------------- generation

def generate(model, tokenizer, prompts, max_new_tokens=96, batch=32, sample=False):
    """Greedy unless sample=True. Returns only the new text.

    Left padding puts the last token of every prompt next to the answer.
    """
    import torch
    model.eval()
    answers = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    choice = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0} if sample else {
        "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        inputs = tokenizer([prompts[j] for j in part], add_special_tokens=False, padding=True,
                           return_tensors="pt").to(model.device)
        with torch.inference_mode(), autocast():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True,
                                 pad_token_id=tokenizer.pad_token_id, **choice)
        for j, row in zip(part, out[:, inputs["input_ids"].shape[1]:]):
            answers[j] = tokenizer.decode(row, skip_special_tokens=True).strip()
    tokenizer.padding_side = side
    return answers


def fresh_folder(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} already holds a run. Choose a new --out so nothing is overwritten.")
    path.mkdir(parents=True, exist_ok=True)
    return path
