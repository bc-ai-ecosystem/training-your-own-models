"""Run charts must survive the curves real training produces. python3 -m unittest discover tests"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from runs import curve_svg, ticks  # noqa: E402


def curve(series, **extra):
    return {"title": "T", "x_label": "Step", "y_label": "Loss", "series": [{"name": n, "points": p} for n, p in series], **extra}


class Charts(unittest.TestCase):
    def test_ticks_are_round_and_inside(self):
        self.assertEqual([label for _, label in ticks(0, 443, False)], ["0", "200", "400"])
        self.assertEqual([label for _, label in ticks(0, 1, False)], ["0.00", "0.25", "0.50", "0.75", "1.00"])
        self.assertEqual([label for _, label in ticks(-3, 1, True)], ["0.001", "0.01", "0.1", "1", "10"])

    def test_seeds_share_a_color_and_a_legend_entry(self):
        svg = curve_svg(curve([(f"context {c}, seed {s}", [[0, 1], [1, c]]) for c in (128, 192) for s in (1, 2, 3)]))
        self.assertIn("context 128 (3 runs)", svg)
        self.assertEqual(svg.count("<li>"), 2)

    def test_more_than_four_groups_become_panels(self):
        svg = curve_svg(curve([(f"rank {r}", [[0, 1], [1, r]]) for r in range(6)]))
        self.assertEqual(svg.count('class="curve-panel"'), 6)

    def test_zero_on_a_log_axis_is_left_out_not_crashed_on(self):
        svg = curve_svg(curve([("a", [[0, 0], [1, 0.1], [2, 0.001]])], y_log=True))
        self.assertNotIn("nan", svg)

    def test_flat_single_point_and_missing_values(self):
        for points in ([[0, 1], [5, 1]], [[3, 0.2]], [[0, None], [1, 2], [2, float("nan")]]):
            self.assertIn("<svg", curve_svg(curve([("a", points)])))

    def test_every_coordinate_is_inside_the_drawing(self):
        svg = curve_svg(curve([("a", [[i, (i - 20) ** 2 / 7] for i in range(60)])]))
        pairs = re.search(r'points="([^"]+)"', svg)[1].split()
        self.assertEqual(len(pairs), 60)
        for x, y in (p.split(",") for p in pairs):
            self.assertTrue(0 <= float(x) <= 680 and 0 <= float(y) <= 320)


if __name__ == "__main__":
    unittest.main()
