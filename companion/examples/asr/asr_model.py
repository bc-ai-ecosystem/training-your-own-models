"""Load Qwen3-ASR, turn one clip into model inputs, and transcribe. Shared by training and evaluation."""
import json
from pathlib import Path

import torch
from prepare_audio import load_audio

MODEL = "Qwen/Qwen3-ASR-0.6B-hf"
REVISION = "7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c"


def adapter_folder(path):
    """runs/asr-seed7/best means the step that best.json names."""
    path = Path(path)
    return path.parent / json.loads((path.parent / "best.json").read_text())["adapter"] if path.name == "best" else path


def load(model=MODEL, adapter=None, device="cuda"):
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
    options = {"revision": REVISION} if model == MODEL else {}
    processor = AutoProcessor.from_pretrained(model, **options)
    # Half precision for the frozen model on a GPU. PEFT keeps the adapter itself in 32-bit numbers.
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    net = Qwen3ASRForConditionalGeneration.from_pretrained(model, dtype=dtype, attn_implementation="sdpa", **options)
    if adapter:
        from peft import PeftModel
        net = PeftModel.from_pretrained(net, adapter_folder(adapter))
    return net.to(device).eval(), processor


def question(processor, row, vocabulary=None):
    """Everything the model sees before it writes: optional word list, the sound, and the language header."""
    audio, _ = load_audio(row["audio"])
    hint = {"prompt": f"Vocabulary: {vocabulary}."} if vocabulary else {}
    return processor.apply_transcription_request(audio=audio, language=row.get("language", "English"), **hint)


def with_answer(processor, inputs, text):
    """Append the transcript and its end marker. Only those tokens are scored; the rest of the labels are -100."""
    answer = processor.tokenizer(text + processor.tokenizer.eos_token, return_tensors="pt",
                                 add_special_tokens=False)["input_ids"]
    prefix = inputs["input_ids"]
    batch = dict(inputs)
    batch["input_ids"] = torch.cat([prefix, answer], dim=1)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    batch["labels"] = torch.cat([torch.full_like(prefix, -100), answer], dim=1)
    return batch, answer.shape[1]


def on(batch, device):
    """Move a batch to the device; the sound features also need the model's number format."""
    batch = {k: v.to(device) for k, v in batch.items()}
    if str(device).startswith("cuda"):
        batch["input_features"] = batch["input_features"].to(torch.bfloat16)
    return batch


@torch.inference_mode()
def transcribe(net, processor, row, device, vocabulary=None, max_new_tokens=200):
    inputs = on(question(processor, row, vocabulary), device)
    out = net.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out[:, inputs["input_ids"].shape[1]:], return_format="transcription_only")[0].strip()
