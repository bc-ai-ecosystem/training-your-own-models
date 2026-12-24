#!/usr/bin/env python3
"""Make one picture with the unchanged SD-Turbo model, or with an adapter on top.

    python examples/diffusion/sample_image_lora.py --prompt "a blue house, rivetpaper style" --seed 17 --out house.png
    python examples/diffusion/sample_image_lora.py --lora runs/cards/step-1000 --prompt "..." --seed 17 --out house-lora.png

The other image scripts import load_base and generate from here, so every picture is made the same way.
"""
import argparse
import json
from pathlib import Path

import torch

from image_run_manifest import check_adapter

BASE = "stabilityai/sd-turbo"
AUTOENCODER = "madebyollin/taesd"  # a 2.4-million-parameter stand-in for the 84-million-parameter original
STEPS = 4  # the most this distilled model was made for; it uses no guidance


def load_base(base=BASE, device="cuda", adapter=None):
    """Load the pipeline. A local folder that already holds the tiny autoencoder needs no second download."""
    from diffusers import AutoencoderTiny, StableDiffusionPipeline
    dtype = torch.float16 if device == "cuda" else torch.float32
    extra = {} if Path(base).is_dir() else {"vae": AutoencoderTiny.from_pretrained(AUTOENCODER, dtype=dtype)}
    pipe = StableDiffusionPipeline.from_pretrained(base, variant="fp16", dtype=dtype, safety_checker=None,
                                                   requires_safety_checker=False, **extra)
    if adapter:
        check_adapter(adapter, base)
        pipe.load_lora_weights(adapter)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def generate(pipe, prompt, seed):
    # The starting noise is drawn on the CPU, so the same seed starts from the same noise on any device.
    noise = torch.Generator("cpu").manual_seed(seed)
    return pipe(prompt, num_inference_steps=STEPS, guidance_scale=0.0, generator=noise, height=512, width=512).images[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=BASE)
    p.add_argument("--lora")
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a new name")
    image = generate(load_base(a.base, a.device, a.lora), a.prompt, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(a.out)
    a.out.with_suffix(".json").write_text(json.dumps(
        {"prompt": a.prompt, "seed": a.seed, "steps": STEPS, "guidance": 0.0, "adapter": a.lora}, indent=1) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
