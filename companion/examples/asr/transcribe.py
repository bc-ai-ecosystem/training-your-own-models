"""Transcribe one WAV on a CPU or a GPU.

    python examples/asr/transcribe.py note.wav --adapter runs/asr-seed7/best --device cpu
"""
import argparse
import time

from asr_model import MODEL, load, transcribe

p = argparse.ArgumentParser()
p.add_argument("audio")
p.add_argument("--adapter")
p.add_argument("--model", default=MODEL)
p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
p.add_argument("--language", default="English")
p.add_argument("--vocabulary", help='words to expect, for example "circlip, Quillbar"')

if __name__ == "__main__":
    a = p.parse_args()
    net, processor = load(a.model, a.adapter, a.device)
    start = time.perf_counter()
    print(transcribe(net, processor, {"audio": a.audio, "language": a.language}, a.device, a.vocabulary))
    print(f"{time.perf_counter() - start:.1f} s on {a.device}, after loading")
