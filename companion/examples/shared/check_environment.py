"""Print what this computer and this Python environment offer. Installs and downloads nothing.

    python examples/shared/check_environment.py
"""
import importlib.metadata
import json
import os
import platform
import shutil

PACKAGES = ["torch", "transformers", "peft", "trl", "datasets", "diffusers", "sentence-transformers",
            "scikit-learn", "numpy"]


def installed(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def gpu():
    """The first GPU PyTorch can use, after a real calculation on it, or the reason there is none."""
    if not installed("torch"):
        return "torch is not installed"
    import torch
    if not torch.cuda.is_available():
        return f"torch {torch.__version__} sees no CUDA device"
    free, total = torch.cuda.mem_get_info()
    x = torch.ones(256, 256, device="cuda")
    return {"name": torch.cuda.get_device_name(0), "memory_gib": round(total / 2**30, 1),
            "free_gib": round(free / 2**30, 1), "bf16": torch.cuda.is_bf16_supported(),
            "test_calculation": "passed" if (x @ x)[0, 0].item() == 256 else "WRONG RESULT"}


def main():
    print(json.dumps({"python": platform.python_version(), "system": platform.platform(),
                      "cpu_threads": os.cpu_count(), "free_disk_gib": round(shutil.disk_usage(".").free / 2**30, 1),
                      "packages": {name: installed(name) for name in PACKAGES}, "gpu": gpu()}, indent=2))


if __name__ == "__main__":
    main()
