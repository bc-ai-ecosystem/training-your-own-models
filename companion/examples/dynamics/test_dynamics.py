"""python -m unittest test_dynamics   (from this folder; CPU, a few seconds)"""
import unittest

import torch

import waves as w
from conserve import DyeNet, carry


class Dynamics(unittest.TestCase):
    def test_a_wave_moves_by_its_speed_and_fades(self):
        wave = w.waves(4, 8, 1.0, torch.Generator().manual_seed(0), humps=(1,))
        expected = wave[:, 0].roll(8, 1) * torch.exp(torch.tensor(-8 * w.FADE))
        self.assertLess((wave[:, 8] - expected).abs().max().item(), 1e-5)

    def test_small_state_error_can_hide_a_useless_change(self):
        """Predicting the wrong direction of travel looks 90% right and is worse than no change."""
        wave = w.waves(50, 1, 0.1, torch.Generator().manual_seed(0))
        now, new = wave[:, 0], wave[:, 1]
        backwards = 2 * now - new
        self.assertLess(w.scores(backwards, new)["error"].item(), 0.1)
        self.assertGreater(((backwards - new).norm(dim=1) / (new - now).norm(dim=1)).mean().item(), 1.9)

    def test_a_flat_line_beats_a_wave_in_the_wrong_place(self):
        wave = w.waves(1, 0, 0.0, torch.Generator().manual_seed(0), humps=(2,))[:, 0]
        misplaced, nearly_flat = wave.roll(w.CELLS // 8, 1), 0.01 * wave.roll(w.CELLS // 8, 1)  # a quarter of a hump away
        wrong, flat = w.scores(misplaced, wave), w.scores(nearly_flat, wave)
        self.assertAlmostEqual(wrong["error"].item(), 2**0.5, places=3)
        self.assertAlmostEqual(wrong["energy"].item(), 1, places=3)
        self.assertLess(flat["error"].item(), 1.001)
        self.assertLess(flat["energy"].item(), 0.001)

    def test_error_splits_into_size_and_direction(self):
        rng = torch.Generator().manual_seed(1)
        s = w.scores(torch.randn(1, 32, generator=rng), torch.randn(1, 32, generator=rng))
        q = s["energy"].item() ** 0.5
        self.assertAlmostEqual(s["error"].item() ** 2, (q - 1) ** 2 + 2 * q * (1 - s["direction"].item()), places=6)

    def test_both_training_modes_get_the_same_budget(self):
        calls = {}
        for own in (False, True):
            torch.manual_seed(0)
            model, count = w.Net(), [0]
            model.register_forward_hook(lambda *_: count.__setitem__(0, count[0] + 1))
            w.train(model, lambda: (w.waves(4, 5, 1.0, torch.Generator().manual_seed(0)), None), own, updates=2)
            calls[own] = count[0]
        self.assertEqual(calls, {False: 10, True: 10})

    def test_two_half_steps_are_not_one_step(self):
        pulse = torch.tensor([0.0, 1, 0, 0, 0], dtype=torch.float64)
        self.assertEqual(carry(carry(pulse, 0.25), 0.25).tolist(), [0, 0.5625, 0.375, 0.0625, 0])
        self.assertEqual(carry(pulse, 0.5).tolist(), [0, 0.5, 0.5, 0, 0])

    def test_flux_keeps_the_total_even_with_random_weights(self):
        torch.manual_seed(0)
        wave = 1 + w.waves(3, 0, 0.0, torch.Generator().manual_seed(0))[:, 0]
        with torch.no_grad():
            hard, free = DyeNet("flux")(wave), DyeNet("none")(wave)
        self.assertLess((hard.sum(1) - wave.sum(1)).abs().max().item(), 1e-4)
        self.assertGreater((free.sum(1) - wave.sum(1)).abs().max().item(), 1e-2)


if __name__ == "__main__":
    unittest.main()
