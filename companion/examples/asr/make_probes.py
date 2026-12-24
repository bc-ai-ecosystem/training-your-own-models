"""Make the three check sets that the workshop clips cannot replace.

    python examples/asr/make_probes.py --out data/speech/probes

ordinary.jsonl  73 clips of people reading aloud, from LibriSpeech (CC BY 4.0). Did normal speech get worse?
nonspeech.jsonl silence, hiss, hum, taps and backwards speech. The right transcript is empty.
other_engine.jsonl  the test sentences read by a different speech program, MMS-TTS English. Its licence is
                CC-BY-NC-4.0, so these clips are not for commercial use; --skip-mms leaves them out.
"""
import argparse
import io
import json
from pathlib import Path

from make_workshop_speech import plan

RATE = 16000
REPO, REVISION = "hf-internal-testing/librispeech_asr_dummy", "5be91486e11a2d616f4ec5db8d3fd248585ac07a"


def nonspeech(np, kind, seconds, rng):
    n = int(seconds * RATE)
    t = np.arange(n) / RATE
    if kind == "silence":
        return np.zeros(n)
    if kind == "hiss":
        return rng.normal(0, 0.03, n)
    if kind == "hum":  # mains hum with its overtones
        return sum(0.1 / k * np.sin(2 * np.pi * 60 * k * t + rng.uniform(0, 6)) for k in (1, 2, 3, 5))
    if kind == "taps":  # short decaying clicks, like a hammer in the next room
        wave = np.zeros(n)
        for start in rng.integers(0, n - 2000, int(3 * seconds)):
            wave[start:start + 2000] += rng.normal(0, 0.3, 2000) * np.exp(-np.arange(2000) / 200)
        return wave
    raise ValueError(kind)


def other_engine(name):
    """Read the test sentences with MMS-TTS. Its random timing is seeded, so a rerun gives the same clips."""
    import torch
    from transformers import AutoTokenizer, VitsModel
    model, tokenizer = VitsModel.from_pretrained(name).eval(), AutoTokenizer.from_pretrained(name)
    assert model.config.sampling_rate == RATE
    for i, row in enumerate(r for r in plan() if r["split"] == "test" and r["id"].endswith(("_00", "_01"))):
        torch.manual_seed(i)
        with torch.inference_mode():
            wave = model(**tokenizer(row["text"], return_tensors="pt")).waveform[0].numpy()
        rights = "Synthetic voice from MMS-TTS English, CC-BY-NC-4.0; no person was recorded for this clip"
        yield dict(row, id="mms_" + row["id"], speaker_id="mms_eng", rights=rights), 0.5 * wave / abs(wave).max()


def main():
    import numpy as np
    import soundfile
    from scipy.io import wavfile
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/speech/probes"))
    p.add_argument("--parquet", help="local copy of the LibriSpeech sample; downloads 9 MB if omitted")
    p.add_argument("--mms", default="facebook/mms-tts-eng", help="model name or local folder")
    p.add_argument("--skip-mms", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("output exists; choose a new folder")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    source = a.parquet or hf_hub_download(REPO, "clean/validation-00000-of-00001.parquet", repo_type="dataset",
                                          revision=REVISION)
    (a.out / "audio").mkdir(parents=True)

    def save(name, wave):
        path = a.out / "audio" / f"{name}.wav"
        wavfile.write(path, RATE, (np.clip(wave, -1, 1) * 32767).astype(np.int16))
        return str(path.resolve())

    ordinary, waves = [], []
    for row in pq.read_table(source).to_pylist():
        wave, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]))
        assert rate == RATE, "resample this source first"
        waves.append(wave)
        ordinary.append({"id": row["id"], "audio": save(row["id"], wave), "text": row["text"].lower(),
                         "language": "English", "domain": "ordinary speech", "speaker_id": str(row["speaker_id"])})
    rng, empty = np.random.default_rng(7), []
    for kind in ("silence", "hiss", "hum", "taps", "backwards"):
        for i, seconds in enumerate((1, 2, 3, 5, 8)):
            wave = waves[i][:seconds * RATE][::-1] if kind == "backwards" else nonspeech(np, kind, seconds, rng)
            empty.append({"id": f"{kind}_{seconds}s", "audio": save(f"{kind}_{seconds}s", wave), "text": "",
                          "language": "English", "domain": kind, "speaker_id": "none"})
    other = [] if a.skip_mms else [dict(row, audio=save(row["id"], wave)) for row, wave in other_engine(a.mms)]
    for name, rows in (("ordinary", ordinary), ("nonspeech", empty), ("other_engine", other)):
        (a.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{name}: {len(rows)} clips")


if __name__ == "__main__":
    main()
