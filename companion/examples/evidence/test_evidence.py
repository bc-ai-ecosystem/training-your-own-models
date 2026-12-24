"""python -m unittest discover -s examples/evidence"""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bootstrap_compare  # noqa: E402
import broken_runs  # noqa: E402
import leaky_split  # noqa: E402
import missing_input  # noqa: E402
import resume_drill  # noqa: E402


class MissingInput(unittest.TestCase):
    def test_same_start_needs_the_viscosity(self):
        thin, thick = missing_input.simulate(0.00125, 4, 32), missing_input.simulate(0.01, 4, 32)
        self.assertTrue(np.array_equal(thin[0], thick[0]))
        floor = missing_input.unavoidable_error(thin[-1], thick[-1])
        self.assertGreater(floor, 0.8)
        for share in np.linspace(0, 1, 21):  # no single answer beats the floor on both
            guess = share * thin[-1] + (1 - share) * thick[-1]
            errors = [np.linalg.norm(guess - e) / np.linalg.norm(e) for e in (thin[-1], thick[-1])]
            self.assertGreaterEqual(max(errors), floor - 1e-9)

    def test_the_fit_finds_the_physics(self):
        rows = [(v, w, missing_input.decay_rate(missing_input.simulate(v, w, 32))) for v in (0.0025, 0.01) for w in (1, 2, 3)]
        law = missing_input.fit(rows, True)
        self.assertAlmostEqual(law[2], 1, places=2)
        self.assertAlmostEqual(law[1], 2, places=1)


class LeakySplit(unittest.TestCase):
    def test_random_rows_flatter_the_memoriser(self):
        rng = np.random.default_rng(0)
        x, y, group = leaky_split.make_machines(80, rng)
        score = {}
        for name, choose in leaky_split.SPLITS.items():
            test = choose(group, rng)
            score[name] = (leaky_split.nearest(x[~test], y[~test], x[test]) == y[test]).mean()
            shared = set(group[test]) & set(group[~test])
            self.assertEqual(bool(shared), name == "random rows")
        self.assertGreater(score["random rows"], score["whole machines"] + 0.15)


class Bootstrap(unittest.TestCase):
    def test_related_rows_make_a_false_narrow_interval(self):
        difference = np.repeat([1.0, 1.0, 1.0, 0.0, 0.0, -1.0], 20)  # six groups, twenty copies each
        group = np.repeat(np.arange(6), 20)
        _, low, high = bootstrap_compare.interval(difference, group)
        _, row_low, row_high = bootstrap_compare.interval(difference, np.arange(120))
        self.assertGreater(high - low, 3 * (row_high - row_low))
        self.assertTrue(low < 0 < row_low)

    def test_three_outcomes(self):
        self.assertEqual(bootstrap_compare.decide(0.10, 0.06, 0.14, 0.05), "adopt the candidate")
        self.assertEqual(bootstrap_compare.decide(0.02, 0.01, 0.03, 0.05), "keep the baseline")  # real, too small to matter
        self.assertEqual(bootstrap_compare.decide(0.10, -0.02, 0.20, 0.05), "inconclusive")


class BrokenRuns(unittest.TestCase):
    def test_each_test_finds_its_own_fault_and_no_other(self):
        for fault in broken_runs.FAULTS:
            run = broken_runs.train(fault, seed=0, steps=200)
            alarms = [name for name, (test, _, ok) in broken_runs.TESTS.items() if not ok(test(run))]
            self.assertEqual(alarms, [name for name, (_, aimed, _) in broken_runs.TESTS.items() if aimed == fault], fault)


class Resume(unittest.TestCase):
    def resumed_gap(self, leave_out):
        with tempfile.TemporaryDirectory() as folder:
            half, straight, resumed = (Path(folder) / n for n in ("half.pt", "straight.pt", "resumed.pt"))
            run = resume_drill.build(40)
            resume_drill.advance(run, 20)
            resume_drill.save(run, half, leave_out)
            resume_drill.advance(run, 40)
            resume_drill.save(run, straight)
            again = resume_drill.build(40)
            resume_drill.load(again, half)
            resume_drill.advance(again, 40)
            resume_drill.save(again, resumed)
            return resume_drill.distance(straight, resumed)

    def test_a_complete_checkpoint_continues_the_same_run(self):
        self.assertEqual(self.resumed_gap(()), 0)
        for missing in (("random", "order"), ("optimizer",)):
            self.assertGreater(self.resumed_gap(missing), 0, missing)


class Recheck(unittest.TestCase):
    def check(self, *arguments):
        return subprocess.run([sys.executable, HERE / "recheck.py", *map(str, arguments)], capture_output=True, text=True)

    def test_a_doctored_summary_and_swapped_cases_are_caught(self):
        with tempfile.TemporaryDirectory() as folder:
            run, other = Path(folder) / "run", Path(folder) / "other"
            script = [sys.executable, HERE / "leaky_split.py", "--seeds", "1", "--machines", "40", "--out"]
            subprocess.run([*script, run], check=True, capture_output=True)
            self.assertEqual(self.check(run).returncode, 0)
            self.assertNotEqual(subprocess.run([*script, run], capture_output=True).returncode, 0)  # no overwriting

            other.mkdir()
            rows = list(csv.reader((run / "predictions.csv").read_text().splitlines()))
            for row in rows[1:]:
                row[0] = str(int(row[0]) + 1)  # same number of cases, different cases
            with (other / "predictions.csv").open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            summary = json.loads((run / "summary.json").read_text())
            (other / "summary.json").write_text(json.dumps(summary))
            self.assertIn("in common", self.check(run, "--same-cases-as", other).stdout)
            self.assertIn("not the cases", self.check(other).stdout)

            summary["models"]["line"] += 0.03
            (run / "summary.json").write_text(json.dumps(summary))
            doctored = self.check(run)
            self.assertEqual(doctored.returncode, 1)
            self.assertIn("the claim does not hold", doctored.stdout)


if __name__ == "__main__":
    unittest.main()
