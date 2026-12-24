# Embeddings: teach a model which texts belong together

Two projects for the retrieval chapter.

1. `tiny_encoder.py` trains a 19,904-parameter encoder from random weights, in about a minute on a CPU. Questions and documents share no word, so keyword search cannot help. It also compares batch sizes, gradient accumulation and false negatives.
2. The help desk adapts Qwen3-Embedding-0.6B to nicknames it cannot know, and compares it with keyword search and with the untouched model. It needs a CUDA GPU for comfortable speed and downloads about 1.2 GB once.

Run everything from this folder, in the companion environment.

```bash
python -m unittest test_embeddings

python tiny_encoder.py --out runs/tiny
python tiny_encoder.py --out runs/tiny-sweep --sweep

python make_retrieval_data.py --out data/helpdesk
python lexical_baseline.py --data data/helpdesk
python train_embeddings.py --mode map  --epochs 20 --seeds 0 1 2 --out runs/map
python train_embeddings.py --mode lora --seeds 0 1 2 --out runs/lora
python train_embeddings.py --mode full --seeds 0 1 2 --out runs/full
python evaluate_saved.py --runs runs/map runs/lora runs/full --out runs/compare
python search.py runs/lora/seed-0 "Walter is burning up again"
```

When every choice is fixed, once: add `--final-test` to `tiny_encoder.py` and `evaluate_saved.py`.

Expected: the tiny encoder puts the right document first for nearly every validation question. On the help desk, keyword search wins on error codes, the adapted encoders win on nicknames, and nobody but the typed list handles a nickname that is not in the training pairs. The numbers are in the receipts of the retrieval chapter.

## Files

| File | What it does |
|---|---|
| `tiny_encoder.py` | Data, model, loss, training and the sweep of the first project |
| `make_retrieval_data.py` | Writes `corpus.jsonl`, `queries.jsonl`, `train_pairs.jsonl` |
| `retrieval_common.py` | Checks on the data, metrics, keyword search, rank fusion |
| `encoder.py` | Loads the pretrained model: query format, last-token pooling, normalisation |
| `train_embeddings.py` | Adapts it: `map`, `lora` or `full` |
| `evaluate_saved.py` | Compares all systems per kind of question |
| `lexical_baseline.py`, `search.py` | Keyword search alone; one question at a time |

If you keep a copy of the model on disk, add `--local FOLDER` to any script that loads it.

## Data

- `corpus.jsonl`: `doc_id`, `text`, `group`, `split`
- `queries.jsonl`: `query_id`, `text`, `relevant_doc_ids` (a list), `split`, and optionally `kind`, used to report results separately
- `train_pairs.jsonl`: `query`, `positive` (exactly the document's text), `doc_id`, `group`

A group lives in one split. Only `train` documents may appear in the pairs. The whole corpus is searched, including documents whose questions are held out.
