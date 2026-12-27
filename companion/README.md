# Companion to *Training Your Own Models on One 24 GB GPU*

The code for the second edition. Run these files, not snippets copied from a page.

## Start with nothing but Python

```bash
python examples/first-model/train.py --output runs/first
python examples/first-model/predict.py runs/first/model.json 0.8 -0.4
```

That trains a model with three parameters, saves it, and uses it on a new input.

## Follow the Experimental Workshop

Run `python examples/workshops/walk.py vision --pause` and predict what happens when you freeze the weights. The [walkthrough guide](examples/workshops/README.md) covers six investigations. All six work offline with standard Python.

## Then install one environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The top of `requirements.txt` says how to pick a PyTorch build for your card. The versions listed are the ones the book's runs used, on Linux with an NVIDIA card. Every command in the book starts from this folder.

## The projects

| Folder in `examples/` | Used for |
|---|---|
| `first-model` | Three parameters, standard library only |
| `foundations` | Backward pass by hand, XOR, one-batch check, learning rates, search budgets |
| `evidence` | Missing inputs, leaky splits, bootstrap intervals, broken runs, resume drill, rechecking a claim |
| `tiny-ml` | Sensor tables, image classification, boxes, masks and outlines |
| `tiny-transformer` | A byte-level language model from random weights, masks, memory measurements |
| `llm` | Adapting a pretrained language model, tools, preferences, distillation |
| `embeddings` | A tiny text encoder, then an adapted pretrained one |
| `decision_pointer` | A language model turned into a calibrated chooser |
| `asr` | Speech recognition for your own vocabulary |
| `diffusion` | Points, sounds and images from noise |
| `dynamics` | Models that run on their own predictions |
| `fluid-solver` | A learned pressure solver, and the formula it rediscovers |
| `studies` | Replay the comparison chapters without model downloads. See [the guide](examples/studies/README.md) |
| `architecture_lab` | Arithmetic for routing and memory in large models |
| `shared` | Environment check, memory budget, run receipts |

`templates/` has pages to copy: experiment plan, prediction contract, data card, model card, run card.

## Check your copy

```bash
python examples/shared/check_environment.py
python -m unittest discover examples/tiny-transformer
```

Each project has tests that run on a CPU in seconds. The book's appendix *What was run, and what was not* lists every measured run and its limits. Your numbers will differ a little from its receipts. The conclusions should not.

## Before you train on your own material

Use a new output folder for each run. Keep raw data apart from anything derived from it. Train only on material you have the right to use. Load only checkpoints you trust, because some file formats can run code. Let ordinary code decide what a model's suggestion is allowed to do.

No pretrained weights or outside datasets are included. Those have their own licenses.
