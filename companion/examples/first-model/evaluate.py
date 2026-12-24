"""Score a finished model on the test set, once.

    python examples/first-model/evaluate.py runs/first

Run this after you have stopped changing things. It refuses to run twice on the same model:
a test set you keep consulting has become a second validation set.
"""
import argparse
import json
from pathlib import Path

from train import make_data, measure


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    record = args.run / "final_test.json"
    if record.exists():
        p.error(f"this model was already tested; the answer is in {record}")
    model = json.loads((args.run / "model.json").read_text(encoding="utf-8"))
    result = measure(make_data("test", model["labels"]), model["weights"], model["bias"])
    record.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"test loss {result['loss']:.4f}  test accuracy {result['accuracy']:.3f}")


if __name__ == "__main__":
    main()
