"""python -m unittest discover -s examples/tiny-transformer      (CPU, seconds)"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "shared")]
import train as trainer  # noqa: E402
from attention_by_hand import KEYS, QUERIES, VALUES, attention  # noqa: E402
from make_data import make_splits  # noqa: E402
from masking_checks import (IGNORE, accumulation_errors, change_in_the_past, everything, packing_errors,  # noqa: E402
                            padded_targets, small_model, truncation)
from memory_budget import activation_bytes, peak_bytes, state_bytes  # noqa: E402
from score_answers import Question, accuracy, questions  # noqa: E402

TEXT = make_splits(401)
IDS = torch.tensor(list(TEXT["validation"].encode()))


class Attention(unittest.TestCase):
    def test_hand_calculation_matches_pytorch(self):
        q, k, v = [torch.tensor(x)[None] for x in (QUERIES, KEYS, VALUES)]
        theirs = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)[0]
        np.testing.assert_allclose(attention(QUERIES, KEYS, VALUES)[2], theirs.numpy(), atol=1e-12)

    def test_the_future_is_hidden_only_by_the_mask(self):
        model = small_model().eval()
        self.assertEqual(change_in_the_past(model, IDS[None, :128]), 0)
        self.assertGreater(change_in_the_past(model, IDS[None, :128], everything(128)), 1e-3)


class Data(unittest.TestCase):
    def test_entities_stay_in_one_split(self):
        entities = [set(line.split()[1] for line in text.splitlines() if line.startswith("Record"))
                    for text in TEXT.values()]
        self.assertFalse(entities[0] & entities[1] | entities[0] & entities[2] | entities[1] & entities[2])

    def test_128_bytes_reach_the_room_and_never_the_color(self):
        for q in questions(TEXT["validation"]):
            evidence = q.prompt.encode()[-128:].decode()
            word = q.answer.removeprefix("the ").rstrip(".")
            if q.kind == "room":
                self.assertLessEqual(q.distance, 128)
            else:   # not even the last letter of the color is inside
                self.assertGreater(q.distance - len(word) + 1, 128)
                self.assertNotIn(f" {word} ", evidence)
                self.assertLessEqual(q.distance, 160)

    def test_only_the_whole_answer_counts(self):
        asked = [Question("color", "", "blue.", 0), Question("color", "", "black.", 0)]
        self.assertEqual(accuracy(asked, ["blue.", "blue."], "color"), 50)


class LossAccounting(unittest.TestCase):
    def test_accumulation_needs_the_shared_token_count(self):
        by_batch, by_token = accumulation_errors(small_model().double(), IDS)
        self.assertGreater(by_batch, 0.05)
        self.assertLess(by_token, 1e-9)

    def test_packed_documents_need_a_mask_and_their_own_positions(self):
        errors = packing_errors(small_model().eval(), IDS[:64], IDS[200:264])
        self.assertGreater(errors["causal mask only"], 1e-3)
        self.assertGreater(errors["document mask"], 1e-3)
        self.assertLess(errors["document mask and positions"], 1e-4)

    def test_real_end_tokens_survive_padding(self):
        self.assertEqual(int((padded_targets([b"on.", b"blue."], 0, False) == 0).sum()), 0)
        kept = padded_targets([b"on.", b"blue."], 0, True)
        self.assertEqual(int((kept == 0).sum()), 2)
        self.assertEqual(int((kept == IGNORE).sum()), 2)

    def test_truncation_loses_the_answer_or_the_evidence(self):
        cuts = truncation(TEXT["validation"], 128)
        self.assertEqual(cuts, {"cut the end": [0, 100], "cut the start": [100, 0]})


class Memory(unittest.TestCase):
    def test_worked_numbers(self):
        self.assertEqual(sum(state_bytes(10**9).values()), 16e9)
        self.assertEqual(activation_bytes(2, 8, 4, 3, 5), 4 * 16 * (4 * (48 + 2) + 10))
        state = state_bytes(100)
        self.assertEqual(peak_bytes(state, 10), 1600)       # small batch: the optimizer step is the peak
        self.assertEqual(peak_bytes(state, 1000), 2200)     # large batch: the activations are


class Training(unittest.TestCase):
    def options(self, folder, name, *more):
        return trainer.parser().parse_args([
            "--data", str(folder), "--output", str(folder / name), "--steps", "6", "--warmup", "2", "--eval-every", "3",
            "--context", "32", "--width", "16", "--layers", "1", "--heads", "2", "--batch-size", "2", *more])

    def test_a_resumed_run_ends_where_the_unbroken_one_does(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "train.txt").write_text(TEXT["train"][:4000])
            (folder / "validation.txt").write_text(TEXT["validation"][:300])
            whole, _, _ = trainer.train(self.options(folder, "whole"))
            trainer.train(self.options(folder, "broken"), stop_after=3)
            checkpoint = str(folder / "broken/checkpoint.pt")
            resumed, _, _ = trainer.train(self.options(folder, "broken", "--resume", checkpoint))
            for a, b in zip(whole.parameters(), resumed.parameters()):
                self.assertTrue(torch.equal(a, b))
            rows = [json.loads(line) for line in (folder / "broken/metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["step"] for r in rows], [3, 6])
            self.assertTrue(all(isinstance(v, (int, float)) for r in rows for v in r.values()))
            with self.assertRaisesRegex(ValueError, "learning_rate"):
                trainer.train(self.options(folder, "broken", "--resume", checkpoint, "--learning-rate", "0.1"))


if __name__ == "__main__":
    unittest.main()
