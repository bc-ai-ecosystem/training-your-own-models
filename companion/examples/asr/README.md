# Teach a speech model your words

A small public speech model, Qwen3-ASR-0.6B, learns sixteen workshop terms through a LoRA adapter. The project asks four questions: did the trained words improve, did untrained words improve, did ordinary speech get worse, and does the model invent words for silence. It also tries the free alternative first: putting the word list in the prompt.

From the companion folder:

```bash
python -m zipfile -e examples/asr/workshop_speech.zip data/speech      # 384 synthetic clips
python examples/asr/prepare_audio.py data/speech/raw/manifest.jsonl data/speech/prepared
python examples/asr/make_probes.py --out data/speech/probes            # ordinary speech, silence and noise
python examples/asr/train_asr.py --out runs/asr-seed7 --seed 7
python examples/asr/evaluate_asr.py --adapters runs/asr-seed7/best --out runs/asr-validation
python examples/asr/evaluate_asr.py --adapters runs/asr-seed7/best --out runs/asr-test --final-test   # once, at the end
python examples/asr/transcribe.py note.wav --adapter runs/asr-seed7/best --device cpu
cd examples/asr && python -m unittest test_asr
```

Expected result: the trained terms come out right with new voices, the untrained terms get slightly worse, and the word list in the prompt does nearly as well without training. Given silence, the word list makes the model recite the list.

The model is about 1.6 GB and downloads on first use. `--model` takes a local folder instead.

| File | What it does |
|---|---|
| `workshop_speech.zip` | The clips and their manifest. Computer-made voices, Apache-2.0 speech model, no person recorded |
| `make_workshop_speech.py` | The terms, sentences, voices and split plan, and the code that made the clips |
| `prepare_audio.py` | Refuses missing consent records, leaks between splits and clips over 8 seconds; resamples |
| `make_probes.py` | LibriSpeech readers (CC BY 4.0), non-speech sounds, and one voice from MMS-TTS (CC-BY-NC-4.0, not for commercial use; `--skip-mms` leaves it out) |
| `asr_model.py` | Turns one clip into model inputs; masks the loss; transcribes |
| `train_asr.py` | The training loop, with validation by generated transcripts |
| `evaluate_asr.py` | Unchanged model, word list and adapters on the same clips |
| `metrics.py` | Word and character error rates and term recall, standard library only |
| `test_asr.py` | CPU tests of resampling, splits and scoring, in under a second |

To use your own recordings, write a manifest with the same fields and start at `prepare_audio.py`. Each clip needs a pseudonym for the speaker, a session, a source recording, the permission you have, and exactly the words in the clip.

The shipped clips came from `make_workshop_speech.py`, stored as 24 kbit/s Opus. You need Kokoro only to make new ones, and Kokoro needs Python 3.12 or older.
