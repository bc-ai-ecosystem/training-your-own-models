"""Fast checks that need no download and no PyTorch: python -m unittest test_decisions"""
import math
import random
import unittest

import baselines
from decisions import choose_threshold, encode, fit_temperature, reorder, score, selective, softmax, target
from make_decisions import build

ROW = {"id": "a", "group": "g", "state": "My parcel is lost.", "question": "Which team?", "label": "delivery",
       "options": [{"id": "billing", "text": "Money"}, {"id": "delivery", "text": "Parcels"}, {"id": "access", "text": "Passwords"}]}


class WordTokenizer:
    def __init__(self):
        self.seen = {}

    def encode(self, text, add_special_tokens=False):
        return [self.seen.setdefault(w, len(self.seen)) for w in text.split()]


class Decisions(unittest.TestCase):
    def test_worked_example_from_the_chapter(self):
        p = softmax([z / math.sqrt(2) for z in (1, 0, -1)])
        for got, expected in zip(p, (0.5760, 0.2840, 0.1400)):
            self.assertAlmostEqual(got, expected, places=4)
        self.assertAlmostEqual(-math.log(p[1]), 1.2588, places=4)

    def test_shuffling_options_moves_the_label_with_them(self):
        for seed in range(20):
            shuffled = reorder(ROW, random.Random(seed))
            self.assertEqual(shuffled["options"][target(shuffled)]["text"], "Parcels")

    def test_option_positions_point_at_the_end_of_each_option(self):
        tokenizer = WordTokenizer()
        ids, ends, readout = encode(ROW, tokenizer)
        names = {v: k for k, v in tokenizer.seen.items()}
        self.assertEqual([names[ids[e]] for e in ends], ["Money", "Parcels", "Passwords"])
        self.assertEqual(readout, len(ids) - 1)
        with self.assertRaises(ValueError):
            encode(ROW, tokenizer, max_length=3)

    def test_branch_mask_lets_questions_read_the_state_but_not_each_other(self):
        branch = [0, 0, 0, 1, 1, 2, 2]  # state, question A, question B
        allowed = [[int(s <= r and branch[s] in (0, branch[r])) for s in range(7)] for r in range(7)]
        self.assertEqual(allowed[6], [1, 1, 1, 0, 0, 1, 1])
        self.assertEqual(allowed[4], [1, 1, 1, 1, 1, 0, 0])

    def test_temperature_softens_overconfidence_and_keeps_the_answers(self):
        rng = random.Random(0)  # claims 98% and is right 70% of the time
        rows = [{"group": str(i), "logits": [4.0, 0.0], "target": int(rng.random() > 0.7)} for i in range(500)]
        t = fit_temperature(rows)
        self.assertGreater(t, 2)
        self.assertLess(score(rows, t)["calibration_error"], 0.05)
        self.assertEqual(score(rows, t)["accuracy"], score(rows)["accuracy"])

    def test_threshold_respects_the_error_budget(self):
        rows = [{"group": str(i), "logits": [i / 10, 0.0], "target": int(i < 20)} for i in range(1, 101)]
        t = choose_threshold(rows, 1.0, 0.0)
        self.assertEqual(selective(rows, 1.0, t)["risk"], 0)
        self.assertAlmostEqual(selective(rows, 1.0, t)["coverage"], 0.81)

    def test_no_group_is_in_two_splits_and_labels_are_offered(self):
        owner = {}
        for name, rows in build().items():
            for r in rows:
                self.assertEqual(owner.setdefault(r["group"], name), name)
                self.assertIn(r["label"], [o["id"] for o in r["options"]])

    def test_ordinary_code_answers_every_refund_question(self):
        rows = [r for r in build()["dev"] if r["kind"] == "refund"]
        self.assertTrue(all(max(range(3), key=baselines.rule(r).__getitem__) == target(r) for r in rows))


if __name__ == "__main__":
    unittest.main()
