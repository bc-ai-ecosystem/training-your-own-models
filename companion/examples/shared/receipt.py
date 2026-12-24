"""Record what a run actually did: command, machine, versions, time, peak memory, results.

    from receipt import Run              # add examples/shared to sys.path first
    run = Run(seeds=[7])
    ... train ...
    run.save("runs/x/receipt.json", metrics=[metric("test_acc", "Test accuracy", 0.98, "test")])

The file holds facts from this process only. Judgement (what went wrong, what the run
does not show) is written by a person afterwards.
"""
import datetime
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

PACKAGES = ["torch", "torchvision", "torchaudio", "transformers", "peft", "trl", "datasets", "diffusers",
            "sentence-transformers", "bitsandbytes", "scikit-learn", "numpy"]


def metric(key, label, value, split="", unit="", digits=None, detail=False):
    """detail=True keeps a value in the full record but out of the summary table."""
    row = {"key": key, "label": label, "value": value, "split": split, "unit": unit, "digits": digits, "detail": detail}
    return {k: v for k, v in row.items() if k == "value" or not (v == "" or v is None or v is False)}


def versions():
    found = {"python": platform.python_version()}
    for name in PACKAGES:
        if name.replace("-", "_") in sys.modules or {"scikit-learn": "sklearn"}.get(name) in sys.modules:
            found[name] = importlib.metadata.version(name)
    return found


class Run:
    def __init__(self, seeds):
        self.seeds = list(seeds)
        self.torch = sys.modules.get("torch")
        self.cuda = bool(self.torch and self.torch.cuda.is_available())
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats()
        self.start = time.perf_counter()

    def facts(self):
        hardware = {"device": platform.processor() or platform.machine(), "platform": platform.system()}
        budget = {"wall_s": round(time.perf_counter() - self.start, 3)}
        if self.cuda and self.torch.cuda.max_memory_allocated():
            card = self.torch.cuda.get_device_properties(0)
            hardware["device"] = card.name
            hardware["vram_gib"] = round(card.total_memory / 2**30, 1)
            budget["peak_vram_mib"] = round(self.torch.cuda.max_memory_allocated() / 2**20, 1)
            budget["peak_reserved_mib"] = round(self.torch.cuda.max_memory_reserved() / 2**20, 1)
        return {"date": datetime.date.today().isoformat(), "command": "python " + " ".join(sys.argv),
                "hardware": hardware, "software": versions(), "seeds": self.seeds, "budget": budget}

    def save(self, path, metrics, **extra):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**self.facts(), "metrics": metrics, **extra}, indent=1) + "\n")
        return path
