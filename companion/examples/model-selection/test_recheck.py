import unittest

from recheck import LABELS, METHODS, summarize


class Replay(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(case=f"{label}-{i}", customer=label, truth=label,
                          **{m: label if m != "majority" else "access" for m in METHODS})
                     for label in LABELS for i in range(2)]

    def test_scores_and_pairs(self):
        self.rows[1]["tfidf"] = "invoice"
        scores = summarize(self.rows)
        self.assertEqual(scores["majority"], (0.1, 2, 1))
        self.assertEqual(scores["qwen"], (1, 8, 4))
        self.assertEqual(scores["tfidf"][1:], (7, 3))

    def test_broken_pair_or_repeated_case(self):
        for bad in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                summarize(bad)
