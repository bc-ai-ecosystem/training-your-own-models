"""Let a trained checkpoint continue some text.

    python examples/tiny-transformer/use_model.py runs/byte/checkpoint.pt --prompt "Record item9999: the red lamp"

Load only checkpoints you made or trust.
"""
import argparse
from pathlib import Path

import torch

from model import ByteTransformer, Config


def load(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = ByteTransformer(Config(**saved["run"]["model_config"])).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()


@torch.inference_mode()
def extend(model, ids, count, temperature=0.0, generator=None):
    """Add `count` bytes to every row of `ids`. Temperature 0 always takes the likeliest byte."""
    for _ in range(count):
        scores = model(ids[:, -model.config.context:])[:, -1]
        if temperature:
            next_id = torch.multinomial(torch.softmax(scores.float() / temperature, -1), 1, generator=generator)
        else:
            next_id = scores.argmax(-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    return ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--prompt", default="Record item9999: the red lamp is in the hall.")
    p.add_argument("--new-bytes", type=int, default=140)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if not a.prompt or a.new_bytes < 0 or a.temperature < 0:
        p.error("give a prompt, and nonnegative --new-bytes and --temperature")
    model = load(a.checkpoint, a.device)
    ids = torch.tensor([list(a.prompt.encode())], device=a.device)
    generator = torch.Generator(a.device).manual_seed(a.seed)
    out = extend(model, ids, a.new_bytes, a.temperature, generator)
    print(bytes(out[0].tolist()).decode(errors="replace"))


if __name__ == "__main__":
    main()
