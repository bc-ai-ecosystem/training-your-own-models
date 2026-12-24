"""Make a small workshop-vocabulary speech set with synthetic voices.

You do not need to run this: workshop_speech.zip holds its output. It is here so you can see how the
clips were made, or change them. It needs the kokoro package, which wants Python 3.12 or older.

    python examples/asr/make_workshop_speech.py --out data/speech/raw

Every clip is computer-made by Kokoro-82M (Apache-2.0). No person was recorded for it.

What is held out:
  voices     no voice appears in two splits
  sentences  no sentence pattern appears in two splits
  terms      eight terms never appear in training at all
"""
import argparse
import json
from pathlib import Path

# House names are invented, so no model can have met their spelling before.
TRAINED = ["circlip", "Nyloc nut", "spudger", "jubilee clip", "banjo bolt", "Woodruff key", "collet", "trunnion",
           "Quillbar", "Tessip valve", "Dorvane filter", "Skelby plate", "Vantik seal", "Orrip bracket",
           "Pellow jig", "Marn coupler"]
HELD_OUT = ["grub screw", "clevis pin", "sprag clutch", "gland nut",
            "Wexlet valve", "Fennig clamp", "Ruvane plate", "Kobbin jig"]

SENTENCES = {
    "train": ["Replace the {} on pump three.", "The {} is worn and needs changing.", "Order one more {} before Friday.",
              "Do not tighten the {} yet.", "Check the {} for cracks.", "I left the {} on the bench.",
              "The new {} does not fit.", "Clean the {} and dry it.", "Fit the {} before you close the cover.",
              "Someone dropped the {} behind the lathe.", "We are missing a {} for this job.",
              "Take a photo of the {} first."],
    "validation": ["Put the {} back in the drawer.", "The {} came loose overnight.", "Is there a spare {} in the van?"],
    "test": ["Never reuse an old {}.", "The {} on line two is leaking.", "Bring me the {} and a clean rag.",
             "Measure the {} twice.", "The customer asked about the {}."],
}
VOICES = {
    "train": ["af_bella", "af_kore", "af_sarah", "af_aoede", "af_nova", "am_michael", "am_fenrir", "am_puck",
              "bf_emma", "bm_george"],
    "validation": ["af_heart", "am_echo", "bm_fable"],
    "test": ["af_nicole", "am_eric", "bf_isabella", "bm_lewis"],
}


def plan():
    """List every clip before making any sound, so the split rules can be tested on their own."""
    rows = []
    for split, sentences in SENTENCES.items():
        terms = TRAINED if split == "train" else TRAINED + HELD_OUT
        for t, term in enumerate(terms):
            for s, sentence in enumerate(sentences):
                voice = VOICES[split][(t + s) % len(VOICES[split])]
                clip = f"{split}_{t:02d}_{s:02d}"
                rows.append({
                    "id": clip, "audio": f"audio/{clip}.wav", "text": sentence.format(term), "language": "English",
                    "speaker_id": voice, "session_id": f"{split}-{voice}", "source_id": clip, "split": split,
                    "domain": "trained terms" if term in TRAINED else "held-out terms", "term": term,
                    "synthetic_voice": True, "consent": True,
                    "rights": f"Synthetic voice {voice} from Kokoro-82M, Apache-2.0; no person was recorded for this clip"})
    return rows


def kokoro_speaker(path, device):
    import torch
    from kokoro import KModel, KPipeline
    path = Path(path) if path else None
    files = {"config": str(path / "config.json"), "model": str(path / "kokoro-v1_0.pth")} if path else {}
    model = KModel(repo_id="hexgrad/Kokoro-82M", **files).to(device).eval()
    pipelines = {code: KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M", model=model) for code in "ab"}

    def speak(text, voice):
        source = str(path / "voices" / f"{voice}.pt") if path else voice
        with torch.inference_mode():
            parts = [part.audio for part in pipelines[voice[0]](text, voice=source)]
        return 24000, torch.cat(parts).cpu().numpy()
    return speak


def main():
    import numpy as np
    from scipy.io import wavfile
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/speech/raw"))
    p.add_argument("--kokoro", help="local Kokoro-82M folder; downloads if omitted")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a new folder")
    speak, rows = kokoro_speaker(a.kokoro, a.device), plan()
    (a.out / "audio").mkdir(parents=True)
    for n, row in enumerate(rows, 1):
        rate, wave = speak(row["text"], row["speaker_id"])
        wave = 0.5 * wave / max(1e-6, float(np.abs(wave).max()))
        wavfile.write(a.out / row["audio"], rate, (wave * 32767).astype(np.int16))
        if n % 50 == 0:
            print(f"{n}/{len(rows)} clips", flush=True)
    (a.out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (a.out / "vocabulary.txt").write_text(", ".join(TRAINED + HELD_OUT) + "\n")
    print(f"{len(rows)} synthetic clips written to {a.out}")


if __name__ == "__main__":
    main()
