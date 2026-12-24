"""python -m unittest discover -s examples/first-model"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import make_data, measure, train  # noqa: E402


def fit(rule, steps=400):
    weights, bias, history = train(make_data("train", rule), make_data("validation", rule), steps, 0.5)
    return history


class FirstModel(unittest.TestCase):
    def test_a_line_is_learned(self):
        history = fit("line")
        self.assertLess(history[-1]["validation"]["loss"], 0.2)
        self.assertGreater(history[-1]["validation"]["accuracy"], 0.9)

    def test_xor_is_not_learned_and_more_steps_do_not_help(self):
        short, long = fit("xor", 400), fit("xor", 3000)
        self.assertLess(short[-1]["validation"]["accuracy"], 0.7)
        self.assertAlmostEqual(short[-1]["train"]["loss"], long[-1]["train"]["loss"], places=3)

    def test_the_gradient_matches_a_finite_difference(self):
        rows, h = make_data("train"), 1e-5
        weights, _, _ = train(rows, rows, 1, 1.0)  # one step from zero at rate 1: the weights are minus the gradient
        slope = (measure(rows, [h, 0.0], 0.0)["loss"] - measure(rows, [-h, 0.0], 0.0)["loss"]) / (2 * h)
        self.assertAlmostEqual(-weights[0], slope, places=6)

    def test_scripts_finish_on_xor_and_test_only_once(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "xor"
            call = lambda *a: subprocess.run([sys.executable, *map(str, a)], capture_output=True, text=True)
            first = call(HERE / "train.py", "--labels", "xor", "--output", out)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertNotIn("test", first.stdout)
            self.assertNotEqual(call(HERE / "train.py", "--output", out).returncode, 0)  # no overwriting
            self.assertEqual(call(HERE / "evaluate.py", out).returncode, 0)
            self.assertNotEqual(call(HERE / "evaluate.py", out).returncode, 0)


if __name__ == "__main__":
    unittest.main()
