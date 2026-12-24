"""CPU tests in a few seconds: python -m unittest test_diffusion_2d"""
import unittest

import torch

import diffusion_2d as d

torch.set_num_threads(2)


class ContractTests(unittest.TestCase):
    def test_every_target_holds_the_same_information(self):
        torch.manual_seed(0)
        data, noise, t = torch.randn(64, 2), torch.randn(64, 2), torch.rand(64, 1) * .9 + .05
        for kind in ("line", "cosine"):
            x = d.mix(kind, data, noise, t)
            for name in d.TARGETS:
                back = d.read_prediction(name, kind, d.make_target(name, kind, data, noise, t), x, t)
                self.assertTrue(torch.allclose(back[0], data, atol=1e-4) and torch.allclose(back[1], noise, atol=1e-4))
            wrong = d.read_prediction("velocity", kind, noise, x, t)[0]
            self.assertGreater((wrong - data).abs().mean().item(), .3)

    def test_best_guess_matches_the_worked_example(self):
        points = torch.tensor([[-1.0, 0.0], [1.0, 0.0]])
        x, t = torch.tensor([[0.2, 0.0]]), torch.tensor([[0.5]])
        guess = d.best_guess(points, "line", x, t)
        self.assertAlmostEqual(guess[0, 0].item(), 0.380, places=3)
        self.assertAlmostEqual(d.read_prediction("data", "line", guess, x, t)[1][0, 0].item(), 0.020, places=3)

    def test_sampler_with_exact_averages_returns_the_originals(self):
        points, _ = d.moons(20, 0)
        samples = d.generate(lambda x, t, label: d.best_guess(points, "line", x, t), "line", "data", 100, 100, 1)
        self.assertLess(torch.cdist(samples, points).amin(1).median().item(), 1e-3)

    def test_short_training_beats_noise_and_mismatch(self):
        points, labels = d.moons(2000, 1)
        net, _ = d.train(points, labels, "line", "noise", 800, 0)
        right = d.off_moons(d.generate(net, "line", "noise", 1000, 32, 2))
        wrong = d.off_moons(d.generate(net, "line", "velocity", 1000, 32, 2))
        self.assertLess(right, d.off_moons(torch.randn(1000, 2)) - 20)
        self.assertLess(right, wrong - 20)


if __name__ == "__main__":
    unittest.main()
