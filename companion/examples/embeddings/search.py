"""Ask one question of a saved encoder.

    python search.py runs/lora/seed-0 "Walter is burning up again" --data data/helpdesk
"""
import argparse

import torch

from encoder import load_adapted
from retrieval_common import fuse, keyword_scores, load_data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoder", help="a seed-N folder written by train_embeddings.py")
    ap.add_argument("question")
    ap.add_argument("--data", default="data/helpdesk")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--local", help="folder with a copy of the base model")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    corpus, _, _ = load_data(a.data)
    query = [{"text": a.question}]
    # Documents are encoded here every time. A real service stores their vectors, and rebuilds
    # that store whenever the encoder, the query format or the documents change.
    meaning = load_adapted(a.encoder, a.local, a.device).scores(corpus, query)
    words = keyword_scores(corpus, query)
    combined = fuse(meaning, words)[0]
    for i in sorted(range(len(corpus)), key=lambda i: -combined[i])[:a.k]:
        print(f"cosine {meaning[0, i]:.3f}  keyword {words[0, i]:.3f}  {corpus[i]['doc_id']}: {corpus[i]['text'][:70]}")


if __name__ == "__main__":
    main()
