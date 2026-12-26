import unittest
import torch
from recall import batch, mask


class Reach(unittest.TestCase):
    def test_move_only_the_clue(self):
        for gap in (4, 24):
            rows, labels = batch(16, torch.Generator().manual_seed(1), gap)
            self.assertTrue(torch.equal(rows[:, 31-gap], labels))
            self.assertEqual(bool(mask(8)[0, 0, 31, 31-gap]), gap == 4)
            self.assertTrue(mask(32)[0, 0, 31, 31-gap])
        self.assertFalse(mask(8)[0, 0, 2, 3])
        self.assertEqual(mask(8)[0, 0, -1].sum(), 8)
