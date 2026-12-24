# Small language model projects

Code for four chapters: adapters, domain knowledge, tool use, preferences and distillation. All data is invented and generated. No script runs a real tool or sends anything to a tracking service.

Run everything from this folder, inside the companion's environment (`companion/requirements.txt`). `Qwen/Qwen3-0.6B` (1.5 GB) is downloaded on first use at a fixed commit; `facts_in_weights.py` also needs `Qwen/Qwen3-0.6B-Base`. Training needs an NVIDIA GPU with BF16 support. The digit distillation and the tests run on a CPU.

```bash
python -m unittest test_llm        # seconds, no download
python make_data.py                # writes data/*.jsonl to read or replace
python inspect_model.py            # counts parameters from the configuration
```

## Train on your own file

```bash
python train_small_lm.py --train data/updates_train.jsonl --valid data/updates_valid.jsonl --out runs/look --inspect-only
python train_small_lm.py --train data/updates_train.jsonl --valid data/updates_valid.jsonl --out runs/lora
python generate_eval.py --input data/updates_test.jsonl --output tuned.jsonl --run runs/lora
```

Chat rows are `{"source_id", "messages", "tools"}`: the last message is the assistant turn to learn, `tools` is optional. Plain documents are `{"source_id", "text"}`. Other keys are ignored. `--mode` is `lora`, `full` or `qlora`.

## The experiments

| Command | Question |
|---|---|
| `compare_updates.py prompt\|lr\|methods\|fourbit\|size\|rank\|shortcut` | Does training beat prompting? LoRA or every weight? How much data? What does a lopsided set teach? |
| `facts_in_weights.py` | What happens to trained-in facts when they change? |
| `tool_loop.py` | Does a perfect score on recordings survive a live, failing tool? |
| `dpo_small.py` | Do preference pairs repair a bad habit better than the same examples alone? |
| `distill_digits.py` | What do a teacher's probabilities add to labels? |

Every command needs `--out` with a new folder. Scores use the validation split until you add `--final-test`. Each run writes `receipt.json` and its raw answers.

## Files

- `common.py`: checks, masks, the training loop, generation
- `updates.py`, `catalog.py`, `facts.py`: the three invented worlds, each with its own scorer
- `retention.py`: sixty unrelated questions, asked before and after training
- `blind_review.py`: a shuffled A/B sheet for human judgment
