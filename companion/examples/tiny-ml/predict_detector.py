"""Find the object in one image and give its box in that image's own pixels."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from train_detector import Detector, image_tensor, predict
from vision_common import load_config, load_state, pick_device

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("--overlay", type=Path, help="write a copy of the image with the box drawn on it")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    device = pick_device(p, a.device)
    config = load_config(a.run, "detector")
    model = load_state(a.run, Detector(config["grid"]), device)
    image = Image.open(a.image).convert("RGB")
    logit, box = predict(model, image_tensor(image)[None].to(device))
    w, h = image.size
    x0, y0, x1, y1 = box[0].tolist()
    pixels = [x0 * w, y0 * h, x1 * w, y1 * h]  # undo the resize: the network saw 96 x 96
    probability = logit.sigmoid().item()
    found = probability >= config["threshold"]
    if a.overlay:
        if found:
            ImageDraw.Draw(image).rectangle(pixels, outline="red", width=2)
        a.overlay.parent.mkdir(parents=True, exist_ok=True)
        image.save(a.overlay)
    print(json.dumps({"found": found, "probability": round(probability, 4), "image_size": [w, h],
                      "box_xyxy_pixels": [round(v, 1) for v in pixels] if found else None}, indent=1))
