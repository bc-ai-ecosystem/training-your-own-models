"""Load a saved first model and predict one two-number input.

    python examples/first-model/predict.py runs/first/model.json 0.8 -0.4
"""
import argparse
import json
from pathlib import Path

from train import score, sigmoid

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("x1", type=float)
    p.add_argument("x2", type=float)
    a = p.parse_args()
    m = json.loads(a.model.read_text(encoding="utf-8"))
    probability = sigmoid(score([a.x1, a.x2], m["weights"], m["bias"]))
    print(json.dumps({"probability": probability, "class": int(probability >= m["threshold"])}))
