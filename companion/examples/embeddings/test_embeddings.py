"""Fast CPU checks: python -m unittest test_embeddings"""
import math
import unittest

import numpy as np
import torch

import tiny_encoder as tiny
from make_retrieval_data import build
from retrieval_common import fuse, keyword_scores, metrics_by_kind, retrieval_metrics


class Embeddings(unittest.TestCase):
    def test_worked_example_from_the_chapter(self):
        q = torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
        d = torch.tensor([[0.8, 0.6], [1.0, 0.0], [0.0, 1.0]])
        rows = [-math.log(math.exp(5 * s[i]) / sum(math.exp(5 * v) for v in s)) for i, s in enumerate((q @ d.T).tolist())]
        self.assertAlmostEqual(tiny.contrastive_loss(q, d, scale=5.0).item(), sum(rows) / 3, places=5)

    def test_accumulation_is_not_a_larger_batch(self):
        torch.manual_seed(0)
        q, d = (torch.nn.functional.normalize(torch.randn(8, 16), dim=-1) for _ in range(2))
        whole = tiny.contrastive_loss(q, d)
        halves = (tiny.contrastive_loss(q[:4], d[:4]) + tiny.contrastive_loss(q[4:], d[4:])) / 2
        self.assertGreater((whole - halves).item(), 0.1)  # for an ordinary classifier these would be equal

    def test_one_pair_alone_teaches_nothing(self):
        q, d = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
        self.assertEqual(tiny.contrastive_loss(q, d).item(), 0.0)

    def test_no_word_is_shared_and_no_combination_leaks(self):
        data = tiny.split_meanings()
        self.assertEqual(tiny.keyword_overlaps(data["val"]), 0)
        self.assertFalse(set(data["train"]) & set(data["test"]))

    def test_tiny_encoder_learns_words_that_never_overlap(self):
        torch.set_num_threads(4)
        val = tiny.split_meanings()["val"]
        model, _, _ = tiny.train(seed=0, updates=150)
        self.assertGreater(tiny.evaluate(model, val), 0.8)

    def test_help_desk_nicknames_are_in_no_article(self):
        corpus, queries, pairs = build()
        text = " ".join(d["text"] for d in corpus).lower()
        for q in queries:
            if q["kind"].startswith("jargon"):
                name = next(w for w in q["text"].replace("?", "").split() if w[0].isupper() and w not in ("Can", "Any"))
                self.assertNotIn(name.lower(), text)
        new = {q["relevant_doc_ids"][0].split("/")[0] for q in queries if q["kind"] == "jargon-new"}
        self.assertFalse(new & {p["doc_id"].split("/")[0] for p in pairs})
        codes = [q for q in queries if q["kind"] == "code"]
        self.assertGreater(metrics_by_kind(keyword_scores(corpus, codes), corpus, codes)["code"]["top1"], 0.95)

    def test_metrics_and_fusion(self):
        corpus = [{"doc_id": c} for c in "abc"]
        query = [{"query_id": "q", "text": "?", "relevant_doc_ids": ["b"]}]
        m, _ = retrieval_metrics(np.array([[0.9, 0.5, 0.1]]), corpus, query, k=2)
        self.assertEqual((m["top1"], m["recall@2"], m["mrr@2"]), (0.0, 1.0, 0.5))
        fused = fuse(np.array([[0.9, 0.5, 0.1]]), np.array([[0.0, 0.7, 0.0]]))
        self.assertEqual(int(fused.argmax()), 1)


if __name__ == "__main__":
    unittest.main()
