"""Files, metrics, keyword search and fusion. No neural network in here."""
import json
from pathlib import Path

import numpy as np


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_data(root):
    """Read the three files and refuse the mistakes that quietly ruin a retrieval experiment."""
    corpus, queries, pairs = [read_jsonl(Path(root) / f"{n}.jsonl") for n in ("corpus", "queries", "train_pairs")]
    documents = {d["doc_id"]: d for d in corpus}
    if len(documents) != len(corpus):
        raise ValueError("doc_id values must be unique")
    splits = {}
    for d in corpus:
        splits.setdefault(d["group"], set()).add(d["split"])
    if any(len(s) > 1 for s in splits.values()):
        raise ValueError("a group occurs in more than one split")
    for q in queries:
        if not q["relevant_doc_ids"] or any(documents[i]["split"] != q["split"] for i in q["relevant_doc_ids"]):
            raise ValueError(f"{q['query_id']}: relevant documents must exist, in the query's split")
    for p in pairs:
        d = documents[p["doc_id"]]
        if d["split"] != "train" or d["text"] != p["positive"]:
            raise ValueError(f"training pair for {p['doc_id']} must match a training document exactly")
    return corpus, queries, pairs


def keyword_scores(corpus, queries):
    """TF-IDF over single words and neighbouring pairs of words."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    documents = vectorizer.fit_transform([d["text"] for d in corpus])
    return (vectorizer.transform([q["text"] for q in queries]) @ documents.T).toarray()


def ranks(scores):
    """Rank of every document for every query, 0 = best. Ties go to the earlier row."""
    order = np.argsort(-scores, axis=1, kind="stable")
    result = np.empty_like(order)
    np.put_along_axis(result, order, np.arange(scores.shape[1])[None], axis=1)
    return result


def fuse(*score_matrices, k=60):
    """Reciprocal rank fusion: add 1 / (k + rank). It never compares the two kinds of score directly.

    A document that a system scored zero gets nothing from it: a tie at zero is not a ranking.
    """
    return sum(np.where(s > 0, 1.0 / (k + 1 + ranks(s)), 0.0) for s in score_matrices)


def retrieval_metrics(scores, corpus, queries, k=5):
    if not queries or scores.shape != (len(queries), len(corpus)):
        raise ValueError("score matrix must be queries x corpus")
    ids = [d["doc_id"] for d in corpus]
    top1, recall, reciprocal, ndcg, found = [], [], [], [], []
    for q, order in zip(queries, np.argsort(-scores, axis=1, kind="stable")):
        relevant = set(q["relevant_doc_ids"])
        if not relevant or not relevant <= set(ids):
            raise ValueError("missing or unknown relevance judgments")
        top = [ids[i] for i in order[:k]]
        hits = np.array([d in relevant for d in top], dtype=float)
        first = np.flatnonzero(hits)
        discounts = 1 / np.log2(np.arange(len(top)) + 2)
        top1.append(hits[0])
        recall.append(hits.sum() / len(relevant))
        reciprocal.append(1 / (first[0] + 1) if len(first) else 0.0)
        ndcg.append((hits * discounts).sum() / discounts[:min(len(relevant), k)].sum())
        found.append({"query_id": q["query_id"], "text": q["text"], "relevant": sorted(relevant), "top_doc_ids": top})
    return {"top1": float(np.mean(top1)), f"recall@{k}": float(np.mean(recall)), f"mrr@{k}": float(np.mean(reciprocal)),
            f"ndcg@{k}": float(np.mean(ndcg)), "queries": len(queries)}, found


def metrics_by_kind(scores, corpus, queries):
    """An average over kinds of question hides which kind got worse, so report each."""
    result = {}
    for kind in dict.fromkeys(q.get("kind", "all") for q in queries):
        rows = [i for i, q in enumerate(queries) if q.get("kind", "all") == kind]
        result[kind] = retrieval_metrics(scores[rows], corpus, [queries[i] for i in rows])[0]
    return result
