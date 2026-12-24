#!/usr/bin/env python3
"""Check a folder of captioned pictures before training on it.

    python examples/diffusion/check_image_data.py data/papercards

Expects train/, val/ and test/, each with its pictures and a metadata.jsonl of file_name, text and group.
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


def check(root):
    seen, groups, counts = {}, {}, {}
    for split in ("train", "val", "test"):
        lines = (root / split / "metadata.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        if not rows:
            raise ValueError(f"{split} is empty")
        for row in rows:
            path = root / split / row["file_name"]
            if not row.get("text", "").strip() or not row.get("group", "").strip():
                raise ValueError(f"missing caption or group: {path}")
            if groups.setdefault(row["group"], split) != split:
                raise ValueError(f"group {row['group']} is in two splits")
            with Image.open(path) as image:
                if image.getexif().get(274, 1) != 1:
                    raise ValueError(f"picture relies on a rotation tag; save it upright first: {path}")
                if min(image.size) < 512:
                    print(f"warning: {path} is only {image.size}")
                digest = hashlib.sha256(str(image.size).encode() + image.convert("RGB").tobytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"same picture twice: {path} and {seen[digest]}")
            seen[digest] = path
        counts[split] = len(rows)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    print("passed:", check(p.parse_args().root))
    print("Now look at the pictures. This cannot see a wrong caption, a near copy, or a picture you may not use.")
