"""Tie an image adapter to the base model and the exact pictures it was trained on.

An adapter is a correction to one particular network. Loaded on another one it may run and be wrong,
so train_image_lora.py writes run.json and the sampling scripts check it before they draw anything.
"""
import hashlib
import json
from pathlib import Path

WEIGHTS = "unet/diffusion_pytorch_model.fp16.safetensors"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_identity(base):
    """Size and first megabyte of the denoiser file: quick to read, and different for different weights."""
    path = Path(base) / WEIGHTS
    if not path.is_file():
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(str(base), WEIGHTS))
    with path.open("rb") as f:
        return {"bytes": path.stat().st_size, "first_megabyte_sha256": hashlib.sha256(f.read(1 << 20)).hexdigest()}


def dataset_identity(folder):
    folder = Path(folder).resolve()
    metadata = folder / "metadata.jsonl"
    rows = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("no captions found")
    files = {}
    for row in rows:
        path = (folder / row["file_name"]).resolve()
        if not path.is_relative_to(folder):
            raise ValueError(f"picture lies outside the data folder: {row['file_name']}")
        if row["file_name"] in files:
            raise ValueError(f"file listed twice: {row['file_name']}")
        files[row["file_name"]] = sha256(path)
    return {"metadata_sha256": sha256(metadata), "pictures_sha256": files}


def check_adapter(adapter, base):
    """Raise if the adapter was trained on another base. Returns the run record."""
    record = Path(adapter).parent / "run.json"
    if not record.is_file():
        raise ValueError(f"no run.json beside {adapter}; keep the whole run folder together")
    run = json.loads(record.read_text())
    if run["base"] != base_identity(base):
        raise ValueError("this adapter was trained on different base weights")
    return run
