"""python -m unittest test_pressure   (from this folder; CPU, a few seconds)"""
import unittest

import torch

import box
from local_network import make_network
from modal_pressure import fit_gains, predict

N = 8


class Pressure(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(0)
        self.basis, self.faces = box.cosines(N), box.open_faces(N)

    def fit(self, weight):
        fluid, faces = (weight > 0).double(), box.faces_from_fluid(weight)
        b = box.noise_sources(24, N, self.rng, fluid)
        p = box.level(box.conjugate_gradients(b, faces)[0], fluid)
        test = box.noise_sources(4, N, self.rng, fluid)
        truth = box.level(box.conjugate_gradients(test, faces)[0], fluid)
        gains = fit_gains(b, p, self.basis)
        return gains, box.relative(box.level(predict(test, gains, self.basis), fluid), truth)

    def test_pressure_does_not_care_about_a_constant(self):
        p = torch.randn(1, N, N, N, generator=self.rng)
        self.assertLess((box.apply_k(p + 5, self.faces) - box.apply_k(p, self.faces)).abs().max().item(), 1e-12)

    def test_the_fit_rediscovers_the_formula(self):
        gains, error = self.fit(torch.ones(N, N, N))
        gap = (gains.view(-1)[1:] / box.formula(N).view(-1)[1:] - 1).abs().max().item()
        self.assertLess(gap, 1e-7)
        self.assertLess(error, 1e-7)

    def test_a_solid_block_breaks_it(self):
        weight = torch.ones(N, N, N)
        weight[2:4, 2:4, 2:6] = 0
        self.assertGreater(self.fit(weight)[1], 0.01)

    def test_the_formula_still_helps_with_a_block_inside(self):
        weight = torch.ones(N, N, N)
        weight[2:4, 2:4, 2:6] = 0
        fluid, faces = (weight > 0).double(), box.faces_from_fluid(weight)
        b = box.noise_sources(2, N, self.rng, fluid)
        plain, steps = box.conjugate_gradients(b, faces, 1e-8)
        helped, fewer = box.conjugate_gradients(b, faces, 1e-8, lambda r: box.level(predict(r, box.formula(N), self.basis), fluid))
        self.assertLess(fewer, steps / 2)
        self.assertLess(box.relative(box.level(helped, fluid), box.level(plain, fluid)), 1e-6)

    def test_a_local_network_cannot_see_the_far_corner(self):
        torch.manual_seed(0)
        network, push = make_network(3), torch.zeros(1, 1, N, N, N, dtype=torch.float32)
        silence = network(push)
        push[0, 0, 1, 1, 1] = 1
        self.assertEqual((network(push) - silence)[0, 0, -1, -1, -1].item(), 0.0)
        self.assertNotEqual((network(push) - silence)[0, 0, 2, 2, 2].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
