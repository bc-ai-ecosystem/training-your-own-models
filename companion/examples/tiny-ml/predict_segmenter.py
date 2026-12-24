"""Label the pixels of one image. Writes probability.png and mask.png at the input's own size."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_segmenter import TinyUNet, predict
from vision_common import load_config, load_state, pick_device

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    if not 0 <= a.threshold <= 1:
        p.error("the threshold must lie between 0 and 1")
    device = pick_device(p, a.device)
    config = load_config(a.run, "segmenter")
    model = load_state(a.run, TinyUNet(config["width"], config["skips"]), device)
    pixels = np.array(Image.open(a.image).convert("RGB")).transpose(2, 0, 1)
    chance = predict(model, torch.from_numpy(pixels)[None].to(device)).sigmoid()[0].cpu().numpy()
    a.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((chance * 255).astype(np.uint8)).save(a.out / "probability.png")
    Image.fromarray(((chance >= a.threshold) * 255).astype(np.uint8)).save(a.out / "mask.png")
    print(f"{(chance >= a.threshold).sum()} of {chance.size} pixels are object; wrote {a.out}")
