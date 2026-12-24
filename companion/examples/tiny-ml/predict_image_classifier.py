"""Classify one image with a saved run. The same preprocessing comes back with the weights."""
import argparse
import json
from pathlib import Path

from PIL import Image

from train_image_classifier import build, predict, resizer
from vision_common import load_config, load_state, pick_device

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    device = pick_device(p, a.device)
    config = load_config(a.run, "image-classifier")
    model = load_state(a.run, build(config), device)
    with Image.open(a.image) as image:
        x = resizer(config)(image)[None].to(device)
    chance = predict(model, x).softmax(1)[0].tolist()
    print(json.dumps({"predicted_class": config["classes"][chance.index(max(chance))],
                      "probabilities": {c: round(v, 4) for c, v in zip(config["classes"], chance)}}, indent=1))
