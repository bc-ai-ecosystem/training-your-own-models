"""Score a finished run on held-out images, once, on purpose.

    python examples/tiny-ml/final_test.py runs/parts --data data/parts

The score is stored as RUN/final-DATA-SPLIT.json. Asking again shows the stored score: if you
change the model because of it, the test set has become a second validation set.
"""
import argparse
import importlib
import json
from pathlib import Path

from vision_common import Run, pick_device

TRAINERS = {"image-classifier": "train_image_classifier", "detector": "train_detector", "segmenter": "train_segmenter"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    a = p.parse_args()
    path = a.run / f"final-{a.data.name}-{a.split}.json"
    if path.exists():
        print("already scored; this is the stored result")
    else:
        config = json.loads((a.run / "config.json").read_text())
        device = pick_device(p, a.device)
        run = Run(seeds=[config["seed"]])
        result, metrics = importlib.import_module(TRAINERS[config["task"]]).final_scores(a.run, a.data, a.split, device)
        run.save(path, metrics=metrics, result=result)
    for m in json.loads(path.read_text())["metrics"]:
        print(f"{m['label']:45s} {m['value']}")


if __name__ == "__main__":
    main()
