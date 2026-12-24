# Decision pointer: a language model that chooses instead of writing

Turns Qwen3-0.6B into a model that scores the options you give it, for the decisions chapter. A small head compares the vector at the end of each option with the vector at the end of `Decision:`. Nothing is generated.

Run from this folder, in the companion environment. Tests and data need only the standard library; training wants a CUDA GPU and downloads about 1.5 GB once.

```bash
python -m unittest test_decisions
python make_decisions.py --out data/helpdesk

for s in words letter text rule; do python baselines.py $s --splits dev calibration --out runs/$s; done
python decision_pointer.py train --mode head --epochs 12 --head-lr 3e-4 --run runs/head-0
python decision_pointer.py train --mode full --run runs/full-0
for r in head-0 full-0; do
  python decision_pointer.py predict --run runs/$r --data data/helpdesk/calibration.jsonl --out runs/$r/calibration.json
done
python evaluate.py --systems words=runs/words letter=runs/letter head=runs/head-0 full=runs/full-0 --out runs/compare
```

When every choice is fixed, once: predict on `test.jsonl` into `test.json`, twice more with `--reorder 1` and `--reorder 2` into `test-order-1.json` and `test-order-2.json`, and run `evaluate.py` with `--final-test`.

Expected: the untrained model is close to guessing, the trained head does better, and training all weights does best on routing. Whether it learns to compare a date with a limit depends on the seed; `rule` always can. The numbers are in the receipts of the decisions chapter.

## Files

| File | What it does |
|---|---|
| `messages.txt`, `make_decisions.py` | 128 opening sentences, and the generator that turns them into grouped records |
| `decisions.py` | Reading records, encoding, softmax, temperature, threshold, scores |
| `decision_pointer.py` | The model; `train` and `predict` |
| `baselines.py` | Keyword classifier, letter scores, generated text, and one rule in ordinary code |
| `evaluate.py` | Temperature and threshold from the calibration split; report on calibration or test |

If you keep a copy of the model on disk, add `--local FOLDER`.

## Data

One JSON object per line: `id`, `group`, `state`, `question`, `options` (a list of `{"id", "text"}`), `label` (an option's `id`), and optionally `kind`, used to report results separately. Leave `label` out to predict. A group lives in one split; the scripts refuse data that breaks this.

A run folder holds the head, the tokenizer, the text format and, for `--mode full`, the changed backbone. All of them are needed to use it. A generic text-generation server cannot load it.
