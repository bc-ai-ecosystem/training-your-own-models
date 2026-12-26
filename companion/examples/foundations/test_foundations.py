"""python -m unittest discover -s examples/foundations     (CPU, under a minute)"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

EXAMPLES = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXAMPLES / name) for name in ("foundations", "first-model", "tiny-ml", "shared")]
import one_batch_check  # noqa: E402
import train_tabular  # noqa: E402
import xor_network  # noqa: E402
from backward_by_hand import backward, finite_difference, forward  # noqa: E402
from closed_form import ITEMS, MINUTES, gradient_descent, least_squares  # noqa: E402
from compare_tabular import grouped_bootstrap  # noqa: E402
from spirals import fit, make_spirals, network, rate_at, score  # noqa: E402


class ByHand(unittest.TestCase):
    def test_the_numbers_printed_in_the_chapter(self):
        self.assertEqual(forward(.5, 3, 2, 1), (1, 1, 3, 4))
        slopes = backward(.5, 3, 2, 1)
        self.assertEqual((slopes["w1"], slopes["w2"]), (24, 4))
        for name, value in finite_difference(.5, 3, 2, 1).items():
            self.assertAlmostEqual(value, slopes[name], places=6)
        t1, t2 = torch.tensor(.5, requires_grad=True), torch.tensor(3., requires_grad=True)
        ((t2 * torch.relu(t1 * 2) - 1) ** 2).backward()
        self.assertEqual((t1.grad.item(), t2.grad.item()), (24, 4))

    def test_descent_reaches_the_formula(self):
        self.assertEqual(least_squares(ITEMS, MINUTES), (1.5, 1.0))
        for found, exact in zip(gradient_descent(ITEMS, MINUTES, .1, 1000), (1.5, 1.0)):
            self.assertAlmostEqual(found, exact, places=3)


class Xor(unittest.TestCase):
    def test_four_chosen_units_are_exact(self):
        model = xor_network.network(4)
        with torch.no_grad():
            model[0].weight.copy_(torch.tensor([[1., -1.], [-1., 1.], [1., 1.], [-1., -1.]]))
            model[2].weight.copy_(torch.tensor([[1., 1., -1., -1.]]))
            model[0].bias.zero_(), model[2].bias.zero_()
        self.assertEqual(xor_network.accuracy(model, *xor_network.tensors("validation")), 1.0)

    def test_hidden_units_with_the_same_start_stay_the_same(self):
        model = xor_network.same_start(xor_network.network(8), .5)
        xor_network.fit(model, *xor_network.tensors("train"), 50, .5)
        rows = model[0].weight
        self.assertTrue(torch.allclose(rows, rows[:1].expand_as(rows)))

    def test_the_bend_makes_the_difference(self):
        x, y = xor_network.tensors("train")
        scores = {}
        for name, activation in (("bent", torch.nn.ReLU), ("straight", None)):
            torch.manual_seed(0)
            model = xor_network.network(8, activation)
            xor_network.fit(model, x, y, 1500, .5)
            scores[name] = xor_network.accuracy(model, *xor_network.tensors("validation"))
        self.assertGreater(scores["bent"], .9)
        self.assertLess(scores["straight"], .7)


class Loop(unittest.TestCase):
    def test_one_batch_check_separates_healthy_from_broken(self):
        x, y = make_spirals(32, seed=1)
        final = {v: one_batch_check.train(x, y, v, 400, None, .01, 0)[1][-1][1] for v in ("healthy", "double_softmax")}
        self.assertLess(final["healthy"], .05)
        self.assertGreater(final["double_softmax"], math.log(1 + 2 / math.e) - 1e-6)

    def test_a_middling_rate_beats_both_ends(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)  # Match learning_rate_sweep.py on the unstable high-rate run.
        x, y = make_spirals(600, seed=1)
        result = {}
        for lr in (1e-5, 1e-2, 3.0):
            model = network(0)
            fit(model, x, y, lr, steps=300)
            result[lr] = score(model, x, y)["accuracy"]
        self.assertGreater(result[1e-2], max(result[1e-5], result[3.0]) + .2)

    def test_cosine_climbs_then_falls_to_zero(self):
        rates = [rate_at(s, 100, 1.0, "cosine") for s in range(101)]
        self.assertLess(rates[0], .3)
        self.assertEqual(max(rates), 1.0)
        self.assertAlmostEqual(rates[-1], 0)


class Sensor(unittest.TestCase):
    def test_no_machine_is_in_two_sets(self):
        _, _, group, split = train_tabular.load_data({"task": "classification", "seed": 0, "machines": 200})
        sets = [set(group[rows]) for rows in split.values()]
        self.assertEqual(sum(map(len, sets)), 200)
        self.assertEqual(len(set.union(*sets)), 200)

    def test_bootstrap_of_a_model_against_itself_is_zero(self):
        rng = np.random.default_rng(0)
        y, p = rng.integers(0, 2, 50), rng.random(50)
        gaps = grouped_bootstrap(y, {"boosting": p, "logistic": p}, np.repeat(range(10), 5), 50, rng)
        self.assertTrue((gaps == 0).all())


if __name__ == "__main__":
    unittest.main()
