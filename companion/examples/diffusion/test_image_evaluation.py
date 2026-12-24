"""CPU tests of the noise recipe and the scoring: python -m unittest test_image_evaluation"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluate_image_grid import border, nearest
from tally_scores import tally
from train_image_lora import add_noise


class ImageTests(unittest.TestCase):
    def test_noise_recipe_keeps_the_total_power(self):
        torch.manual_seed(0)
        clean, noise = torch.randn(3, 4, 64, 64), torch.randn(3, 4, 64, 64)
        mixed = add_noise(clean, noise, torch.tensor([1.0, 0.5, 0.0]))
        torch.testing.assert_close(mixed[0], clean[0])
        torch.testing.assert_close(mixed[2], noise[2])
        self.assertAlmostEqual(float(mixed[1].var()), 1.0, delta=0.05)

    def test_a_copy_of_a_card_is_found(self):
        cards = np.random.default_rng(0).random((5, 64, 64, 3), dtype=np.float32)
        gap, index = nearest(cards[3].copy(), cards)
        self.assertEqual((gap, index), (0.0, 3))

    def test_border_ignores_the_middle(self):
        a, b = np.zeros((64, 64, 3)), np.zeros((64, 64, 3))
        b[20:40, 20:40] = 1
        self.assertTrue((border(a) == border(b)).all())

    def test_blind_scores_go_to_the_right_model_and_gaps_are_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "cases.csv").write_text("file,model,kind\na.png,base,new\nb.png,adapter,new\n")
            (folder / "blind_key.json").write_text(json.dumps(["b.png", "a.png"]))
            head = "number,prompt,object_right_0_or_1,paper_card_style_0_or_1\n"
            (folder / "blind.csv").write_text(head + "0,x,1,1\n1,x,1,0\n")
            self.assertEqual(tally(folder), {("adapter", "new"): [1, 1, 1], ("base", "new"): [1, 1, 0]})
            (folder / "blind.csv").write_text(head + "0,x,1,1\n1,x,,0\n")
            with self.assertRaises(ValueError):
                tally(folder)


if __name__ == "__main__":
    unittest.main()
