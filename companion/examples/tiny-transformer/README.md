# Tiny byte transformer

A causal transformer small enough to read, trained from random weights on made-up text. It teaches four things: how attention works, that evidence outside the context cannot be used, how masks and token counts go wrong, and how to predict training memory.

Run everything from the companion's top folder, in the environment of `requirements.txt`.

```bash
python -m unittest discover -s examples/tiny-transformer                          # CPU, under a minute
python examples/tiny-transformer/attention_by_hand.py                             # CPU, instant
python examples/tiny-transformer/make_data.py --output data/tiny-text

python examples/tiny-transformer/train.py --output runs/byte --device cuda        # a minute or two on a GPU
python examples/tiny-transformer/score_answers.py runs/byte/checkpoint.pt         # validation
python examples/tiny-transformer/use_model.py runs/byte/checkpoint.pt

python examples/tiny-transformer/context_experiment.py --output runs/context --device cuda   # 15 models
python examples/tiny-transformer/masking_checks.py --output runs/masking          # CPU, a minute or two
python examples/tiny-transformer/measure_memory.py --output runs/memory           # needs a GPU
```

Expected: with a context of 96 or 128 the model answers every room question and guesses the colors. With 160 or 192 it answers both. The loss hardly shows the difference.

Score the test split once, at the end: `score_answers.py runs/byte/checkpoint.pt --final-test --output runs/byte-test`.

To resume, repeat the training command and add `--resume runs/byte/checkpoint.pt`. The script refuses if the data or a material setting changed.

| File | What it is |
|---|---|
| `model.py` | The transformer, under 100 lines |
| `make_data.py` | Records and questions, split by item number |
| `train.py` | Training loop; writes `checkpoint.pt`, `metrics.jsonl`, `run.json`, `receipt.json` |
| `score_answers.py` | Exact answers on unseen items, beside counting baselines |
| `use_model.py` | Text generation |
| `context_experiment.py` | The same training at five context lengths |
| `attention_by_hand.py` | The chapter's worked example |
| `masking_checks.py` | Five quiet mistakes, made on purpose |
| `measure_memory.py` | Predicted against measured peak memory |
| `test_tiny_transformer.py` | Fast tests of all the above |
