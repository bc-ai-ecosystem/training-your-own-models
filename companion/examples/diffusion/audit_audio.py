#!/usr/bin/env python3
"""Measure generated clips against real ones. This supports listening; it does not replace it.

    python audit_audio.py --data data/tiny_sfx --samples samples/audio --out runs/audio-audit

Three questions, each with real held-out clips measured the same way for comparison:
  1. Would a simple classifier, fitted on real training clips, call it the class you asked for?
  2. Do pitch, decay, loudness and background noise cover the same range as real clips?
  3. Is any clip suspiciously close to one training clip?
Generated files are named <class>-anything.wav. Needs only numpy.
"""
import argparse
import csv
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from receipt import Run, metric

SR, LENGTH, CLASSES = 16000, 8192, ("thump", "ping", "hiss")
FEATURES = ("centroid_hz", "peak_hz", "flatness", "length_ms", "peak_level", "lead_in_db", "offset")
UNITS = {"centroid_hz": ("Hz", 0), "peak_hz": ("Hz", 0), "length_ms": ("ms", 0), "lead_in_db": ("dB", 1), "peak_level": ("", 2)}


def read(path):
    with wave.open(str(path), "rb") as f:
        if (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()) != (1, 2, SR, LENGTH):
            raise ValueError(f"Unexpected format: {path}")
        return np.frombuffer(f.readframes(LENGTH), dtype="<i2").astype(np.float64) / 32768


def features(x):
    """Seven numbers that say what kind of sound this is, and whether it is clean."""
    offset, x = x.mean(), x - x.mean()
    power = np.abs(np.fft.rfft(x)) ** 2 + 1e-12
    hz = np.fft.rfftfreq(LENGTH, 1 / SR)
    energy = np.cumsum(x ** 2) + 1e-12
    reach = lambda share: np.searchsorted(energy, share * energy[-1]) / SR * 1000
    peak = max(np.abs(x).max(), 1e-4)
    return np.array([
        (hz * power).sum() / power.sum(),                         # centroid: where the energy sits, dull to bright
        hz[power.argmax()],                                       # strongest single frequency
        np.exp(np.log(power).mean()) / power.mean(),              # flatness: near 0 for a tone, higher for noise
        reach(.95) - reach(.05),                                  # how long the middle 90% of the energy lasts
        peak,                                                     # loudest sample
        20 * np.log10(np.sqrt((x[:64] ** 2).mean()) / peak + 1e-5),  # first 4 ms, before any real sound starts
        abs(offset) / peak,                                       # a waveform should swing around zero
    ])


def spectrum(x, size=256, hop=128):
    """Log-magnitude spectrogram: frames in rows, frequencies in columns."""
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop] * np.hanning(size)
    return np.log1p(100 * np.abs(np.fft.rfft(frames)) / size)


def shape(x):
    v = spectrum(x).ravel()
    return v / max(np.linalg.norm(v), 1e-8)


def view(f):
    """What the classifier sees: brightness, tone or noise, and length, on log scales."""
    return np.log(np.maximum(f[:, [0, 2, 3]], 1e-9))


def fit_classifier(f, labels):
    """Gaussian per class with a shared covariance: fitted in one line, no training loop."""
    v = view(f)
    means = np.stack([v[labels == k].mean(0) for k in range(len(CLASSES))])
    inverse = np.linalg.inv(np.cov((v - means[labels]).T))
    return lambda g: np.stack([-np.einsum("ij,jk,ik->i", view(g) - m, inverse, view(g) - m) for m in means], 1).argmax(1)


def gap(a, b):
    """Kolmogorov-Smirnov distance: the largest difference between two cumulative curves, 0 to 1."""
    grid = np.sort(np.concatenate([a, b]))
    return np.abs(np.searchsorted(np.sort(a), grid, "right") / len(a) - np.searchsorted(np.sort(b), grid, "right") / len(b)).max()


def picture(path, rows):
    """Spectrograms side by side as a PNG: time runs right, frequency runs up."""
    from PIL import Image, ImageDraw
    scale, pad, head = 3, 10, 18
    images = [[(np.clip(spectrum(x).T[::-1] / 2.2, 0, 1) * 255).astype(np.uint8) for x in clips] for _, clips in rows]
    h, w = images[0][0].shape[0], images[0][0].shape[1] * scale
    sheet = Image.new("L", (len(images[0]) * (w + pad) + pad, len(rows) * (h + head + pad) + pad), 255)
    draw = ImageDraw.Draw(sheet)
    for r, (text, _) in enumerate(rows):
        top = pad + r * (h + head + pad)
        draw.text((pad, top), text, fill=0)
        for c, image in enumerate(images[r]):
            sheet.paste(Image.fromarray(255 - image).resize((w, h)), (pad + c * (w + pad), top + head))
    sheet.save(path, optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="val", help="real clips to compare with; use test once, at the end")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error(f"{a.out} exists; choose a new folder")
    with (a.data / "manifest.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = {s: [r for r in rows if r["split"] == s] for s in ("train", a.split)}
    clips = {s: [read(a.data / r["path"]) for r in names[s]] for s in names}
    label = {s: np.array([CLASSES.index(r["label"]) for r in names[s]]) for s in names}
    files = sorted(a.samples.glob("*.wav"))
    clips["made"], label["made"] = [read(f) for f in files], np.array([CLASSES.index(f.name.split("-")[0]) for f in files])
    run = Run(seeds=[])
    measured = {s: np.stack([features(x) for x in c]) for s, c in clips.items()}
    classify = fit_classifier(measured["train"], label["train"])
    guess = {s: classify(measured[s]) for s in (a.split, "made")}
    bank = np.stack([shape(x) for x in clips["train"]])
    near = {s: np.stack([shape(x) for x in clips[s]]) @ bank.T for s in (a.split, "made")}

    out = []
    for k, name in enumerate(CLASSES):
        real, made = label[a.split] == k, label["made"] == k
        if not made.any():
            continue
        right = 100 * (guess["made"][made] == k).mean()
        print(f"\n{name}: classified as asked {right:.1f}% of {made.sum()} (real {a.split} clips {100 * (guess[a.split][real] == k).mean():.1f}%)")
        out += [metric(f"{name}_right", f"Generated {name} classified as {name}", right, "generated", "%", 1),
                metric(f"{name}_real_right", f"Real {name} classified as {name}", 100 * (guess[a.split][real] == k).mean(), a.split, "%", 1, detail=True)]
        for j, feature in enumerate(FEATURES):
            r, m, t = measured[a.split][real, j], measured["made"][made, j], measured["train"][label["train"] == k, j]
            g, floor = gap(m, t), gap(r, t)
            q = lambda v: "/".join(f"{x:.4g}" for x in np.percentile(v, [5, 50, 95]))
            print(f"  {feature:12s} real {q(r):28s} generated {q(m):28s} gap {g:.2f} (real {floor:.2f})")
            out += [metric(f"{name}_{feature}_gap", f"{name} {feature}: distribution gap", g, "generated", digits=2, detail=True),
                    metric(f"{name}_{feature}_real_gap", f"{name} {feature}: distribution gap of real clips", floor, a.split, digits=2, detail=True)]
            unit, digits = UNITS.get(feature, ("", 5))
            for who, values, split in (("", m, "generated"), ("_real", r, a.split)):
                out += [metric(f"{name}_{feature}{who}{key}", f"{'Real' if who else 'Generated'} {name} {feature}: {word}", float(np.percentile(values, q)),
                               split, unit, digits, detail=True) for key, word, q in (("", "median", 50), ("_p5", "5th percentile", 5), ("_p95", "95th percentile", 95))]
        r, m = near[a.split][real].max(1), near["made"][made].max(1)
        print(f"  nearest training clip: real {np.median(r):.3f} (max {r.max():.3f}), generated {np.median(m):.3f} (max {m.max():.3f})")
        out += [metric(f"{name}_near", f"Generated {name}: similarity to nearest training clip, median", float(np.median(m)), "generated", digits=3, detail=True),
                metric(f"{name}_near_max", f"Generated {name}: similarity to nearest training clip, highest", float(m.max()), "generated", digits=3, detail=True),
                metric(f"{name}_near_real", f"Real {name}: similarity to nearest training clip, median", float(np.median(r)), a.split, digits=3, detail=True),
                metric(f"{name}_near_real_max", f"Real {name}: similarity to nearest training clip, highest", float(r.max()), a.split, digits=3, detail=True)]
    a.out.mkdir(parents=True)
    with (a.out / "clips.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "classified_as", *FEATURES, "nearest_train", "similarity"])
        for i, path in enumerate(files):
            j = near["made"][i].argmax()
            w.writerow([path.name, CLASSES[guess["made"][i]], *(f"{v:.5g}" for v in measured["made"][i]), names["train"][j]["path"], f"{near['made'][i, j]:.4f}"])
    first = lambda s, k: [clips[s][i] for i in np.flatnonzero(label[s] == k)[:4]]
    picture(a.out / "spectrograms.png", [(f"{who} {CLASSES[k]}", first(s, k)) for k in range(3) if (label["made"] == k).any()
                                         for who, s in (("real", a.split), ("generated", "made"))])
    run.save(a.out / "receipt.json", out)
    print(f"\nWrote {a.out}: clips.csv, spectrograms.png, receipt.json. Listen to the clips with the highest similarity beside their neighbours.")


if __name__ == "__main__":
    main()
