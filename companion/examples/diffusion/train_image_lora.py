#!/usr/bin/env python3
"""Teach SD-Turbo the paper-card style with a LoRA adapter. Only the adapter's weights change.

    python examples/diffusion/train_image_lora.py --data data/papercards/train --out runs/cards

The loop is the one from the diffusion chapter: take a clean picture, mix in a known amount of noise,
ask the network which noise was added, and score the answer.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from image_run_manifest import base_identity, dataset_identity
from sample_image_lora import BASE, load_base

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric  # noqa: E402


def add_noise(clean, noise, keep):
    """keep is the share of the signal's power that survives: 1 is the clean picture, 0 is noise only."""
    keep = keep.view(-1, 1, 1, 1)
    return keep.sqrt() * clean + (1 - keep).sqrt() * noise


@torch.no_grad()
def encode(pipe, folder, device):
    """Compress every picture and caption once. The pair stays together under one index."""
    rows = [json.loads(line) for line in (folder / "metadata.jsonl").read_text().splitlines() if line.strip()]
    latents, texts = [], []
    for row in rows:
        pixels = np.array(Image.open(folder / row["file_name"]).convert("RGB").resize((512, 512)))
        x = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(device, pipe.vae.dtype) / 127.5 - 1
        latents.append(pipe.vae.encode(x).latents * pipe.vae.config.scaling_factor)
        tokens = pipe.tokenizer(row["text"], padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        texts.append(pipe.text_encoder(tokens.input_ids.to(device))[0])
    return torch.cat(latents).float(), torch.cat(texts).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/papercards/train"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", default=BASE)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--save-memory", action="store_true",
                   help="recompute parts of the network instead of storing them: less memory, more time")
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a new folder")
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    torch.manual_seed(a.seed)
    device, run = "cuda", Run(seeds=[a.seed])
    pipe = load_base(a.base, device)
    latents, texts = encode(pipe, a.data, device)
    pipe.text_encoder.cpu(), pipe.vae.cpu()  # their work is done
    torch.cuda.empty_cache()
    keep = pipe.scheduler.alphas_cumprod.to(device).float()

    unet = pipe.unet
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian",
                                target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    if a.save_memory:
        unet.enable_gradient_checkpointing()
    weights = [q for q in unet.parameters() if q.requires_grad]
    for q in weights:
        q.data = q.data.float()  # the frozen model stays in half precision; what we train does not
    trainable, total = sum(q.numel() for q in weights), sum(q.numel() for q in unet.parameters())
    print(f"{len(latents)} pictures; {trainable:,} trainable of {total:,} parameters in the denoiser", flush=True)
    optimizer = torch.optim.AdamW(weights, lr=a.lr, weight_decay=1e-2)
    a.out.mkdir(parents=True)
    curve, recent = [], []
    unet.train()
    for step in range(1, a.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = a.lr * min(1, step / 50)
        pick = torch.randint(len(latents), (a.batch,), device=device)
        clean, noise = latents[pick], torch.randn(a.batch, *latents.shape[1:], device=device)
        level = torch.randint(1000, (a.batch,), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            guess = unet(add_noise(clean, noise, keep[level]), level, encoder_hidden_states=texts[pick]).sample
        loss = (guess.float() - noise).square().mean()
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"loss is {loss.item()} at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        recent.append(loss.item())
        if step % 50 == 0:
            curve.append([step, sum(recent) / len(recent)])
            recent = []
            print(f"step {step:4d}  noise-guess error {curve[-1][1]:.4f}", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            StableDiffusionPipeline.save_lora_weights(
                a.out / f"step-{step:04d}", convert_state_dict_to_diffusers(get_peft_model_state_dict(unet)))
    settings = {k: getattr(a, k) for k in ("steps", "batch", "rank", "lr", "seed")}
    (a.out / "run.json").write_text(json.dumps(
        {"base": base_identity(a.base), "settings": settings,
         "data": dataset_identity(a.data)}, indent=1) + "\n")
    (a.out / "curve.json").write_text(json.dumps(curve) + "\n")
    run.save(a.out / "receipt.json", settings=settings, trainable_parameters=trainable, total_parameters=total,
             metrics=[metric("loss_first", "Noise-guess error, first 50 updates", curve[0][1], "train", digits=4),
                      metric("loss_last", "Noise-guess error, last 50 updates", curve[-1][1], "train", digits=4)])


if __name__ == "__main__":
    main()
