import unittest
import torch
from widths import sample


class Strings(unittest.TestCase):
    def test_independent_draws_and_copies(self):
        rows = sample(16, 1)
        self.assertEqual(rows.shape, (16, 17))
        self.assertTrue(torch.equal(rows[:, 1::2], rows[:, :-1:2]))
        self.assertFalse(torch.equal(rows, sample(16, 100)))
        self.assertTrue(torch.equal(rows, sample(16, 1)))
