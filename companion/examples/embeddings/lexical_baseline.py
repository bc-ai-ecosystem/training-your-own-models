"""Keyword search, the system a neural model has to beat.

    python lexical_baseline.py --data data/helpdesk                 # validation
    python lexical_baseline.py --data data/helpdesk --final-test    # once, at the end
"""
import argparse

from retrieval_common import keyword_scores, load_data, metrics_by_kind


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/helpdesk")
    ap.add_argument("--final-test", action="store_true")
    a = ap.parse_args()
    corpus, queries, _ = load_data(a.data)
    queries = [q for q in queries if q["split"] == ("test" if a.final_test else "val")]
    # The vocabulary comes from the documents being searched, never from the queries.
    for kind, m in metrics_by_kind(keyword_scores(corpus, queries), corpus, queries).items():
        print(f"{kind:12s} top-1 {m['top1']:.3f}  recall@5 {m['recall@5']:.3f}  ({m['queries']} queries)")


if __name__ == "__main__":
    main()
