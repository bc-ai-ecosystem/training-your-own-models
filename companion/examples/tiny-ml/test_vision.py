"""python -m unittest test_vision   (CPU, a few seconds, no downloads)"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # these tests must not need, or disturb, a GPU

import numpy as np
import torch
from PIL import Image

from contours import outlines
from detector_common import box_from_mask, detection_metrics, iou
from mask_metrics import mask_scores
from train_detector import Detector
from train_image_classifier import TinyCNN, build, loss_fn, scores, trainable
from train_segmenter import TinyUNet
from vision_common import fit, flip_and_turn

HERE = Path(__file__).resolve().parent


def script(name, *options):
    return subprocess.run([sys.executable, HERE / name, *map(str, options)], capture_output=True, text=True)


class Geometry(unittest.TestCase):
    def test_box_edges_are_exclusive(self):
        mask = np.zeros((10, 20), np.uint8)
        mask[2:6, 4:14] = 255
        self.assertEqual(box_from_mask(mask), (1.0, [.2, .2, .7, .6]))
        self.assertEqual(box_from_mask(np.ones((8, 8)))[1], [0, 0, 1, 1])
        self.assertEqual(box_from_mask(np.zeros((8, 8)))[0], 0)

    def test_confident_box_in_the_wrong_place_is_a_mistake(self):
        self.assertAlmostEqual(iou([0, 0, 2, 2], [1, 0, 3, 2]), 1 / 3)
        wrong = {"present": 1, "probability": .99, "box": [0, 0, .1, .1], "target_box": [.5, .5, .9, .9]}
        result = detection_metrics([wrong, {**wrong, "present": 0, "probability": .2}])
        self.assertEqual((result["precision_at_iou_50"], result["recall_at_iou_50"], result["false_alarm_rate"]), (0, 0, 0))

    def test_one_pixel_shift(self):
        square = np.zeros((128, 128), bool)
        square[16:112, 16:112] = True
        moved = np.roll(square, 1, 1)
        self.assertAlmostEqual(mask_scores(moved, square, 0)["iou"], 95 / 97)
        self.assertAlmostEqual(mask_scores(moved, square, 0)["boundary_f1"], .5)
        self.assertEqual(mask_scores(moved, square, 1)["boundary_f1"], 1)

    def test_outline_area_is_the_pixel_count_and_holes_survive(self):
        mask = np.random.default_rng(0).random((40, 30)) > .4
        found = outlines(mask)
        self.assertEqual(sum(c["area_px"] * (-1 if c["hole"] else 1) for c in found), mask.sum())
        ring = np.ones((9, 9), bool)
        ring[3:6, 3:6] = False
        self.assertEqual([(c["hole"], c["area_px"], len(c["xy"])) for c in outlines(ring, 1.0)],
                         [(False, 81, 4), (True, 9, 4)])


class Networks(unittest.TestCase):
    def test_average_pooling_forgets_position_and_a_grid_keeps_it(self):
        torch.manual_seed(0)
        here, there = torch.zeros(2, 1, 3, 96, 96, dtype=torch.uint8)
        here[..., 24:40, 24:40] = there[..., 56:72, 48:64] = 255
        cnn = TinyCNN(3, stages=3).eval()
        torch.testing.assert_close(cnn(here), cnn(there), atol=1e-5, rtol=0)
        self.assertGreater(float((Detector(4)(here)[1] - Detector(4)(there)[1]).detach().abs().max()), 1e-3)

    def test_mask_moves_with_the_image(self):
        y = (torch.rand(3, 16, 16) > .5).float()
        x = y[:, None].repeat(1, 3, 1, 1)
        for seed in range(8):
            torch.manual_seed(seed)
            moved, mask = flip_and_turn(x, y)
            self.assertTrue(torch.equal(moved[:, 0], mask))

    def test_segmenter_answers_every_pixel_and_uses_its_skips(self):
        x = torch.randint(0, 255, (2, 3, 31, 45), dtype=torch.uint8)
        model = TinyUNet(4)
        self.assertEqual(model(x).shape, (2, 31, 45))
        before = model(x)
        model.skips = False
        self.assertFalse(torch.equal(before, model(x)))

    def test_frozen_layers_stay_frozen(self):
        config = {"backbone": "mobilenet", "classes": ["a", "b"]}
        model = build(config)
        groups, hook = trainable(model, "head", .01)
        before = {k: v.clone() for k, v in model.net.features.state_dict().items()}
        x, y = torch.randint(0, 255, (4, 3, 64, 64), dtype=torch.uint8), torch.tensor([0, 1, 0, 1])
        fit(model, groups, (x, y), lambda m: {"loss": 0.}, loss_fn, 1, 4, before_batch=hook, log=None)
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.net.features.state_dict().items()))

    def test_scores_by_hand(self):
        logits = torch.eye(3)[[0, 0, 1, 1]]  # the truth is 0 1 1 2
        result = scores(logits, torch.tensor([0, 1, 1, 2]), ["a", "b", "c"])
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["recall"], {"a": 1., "b": .5, "c": 0.})
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 1 / 2 + 0) / 3)


class Pipeline(unittest.TestCase):
    def test_overfit_eight_then_predict_and_score_once(self):
        with tempfile.TemporaryDirectory() as folder:
            data, run = Path(folder) / "parts", Path(folder) / "run"
            made = script("make_classification_data.py", "--out", data, "--kind", "parts", "--train", 4, "--val", 2, "--test", 2)
            self.assertEqual(made.returncode, 0, made.stderr)
            (data / "test").rename(data / "hidden")  # training must not need the test folder
            options = ("--data", data, "--out", run, "--overfit", 8, "--epochs", 60, "--size", 48, "--device", "cpu")
            trained = script("train_image_classifier.py", *options)
            self.assertEqual(trained.returncode, 0, trained.stderr)
            self.assertIn('"accuracy": 1.0', trained.stdout)
            self.assertNotEqual(script("train_image_classifier.py", *options).returncode, 0, "overwrote a run")
            (data / "hidden").rename(data / "test")
            first = script("final_test.py", run, "--data", data, "--device", "cpu")
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertIn("already scored", script("final_test.py", run, "--data", data).stdout)
            answer = script("predict_image_classifier.py", run, data / "fresh-scratched.png", "--device", "cpu")
            self.assertIn("predicted_class", answer.stdout, answer.stderr)

    def test_detector_and_segmenter_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            script("make_shapes.py", "--out", root / "one", "--train", 8, "--val", 4, "--test", 4, "--max-objects", 1, "--size", 64)
            for name, out in (("detector", "box"), ("segmenter", "mask")):
                trained = script(f"train_{name}.py", "--data", root / "one", "--out", root / out, "--epochs", 1, "--device", "cpu")
                self.assertEqual(trained.returncode, 0, trained.stderr)
                tested = script("final_test.py", root / out, "--data", root / "one", "--device", "cpu")
                self.assertEqual(tested.returncode, 0, tested.stderr)
            image = root / "one/test/images/00000.png"
            self.assertIn("probability", script("predict_detector.py", root / "box", image, "--device", "cpu").stdout)
            script("predict_segmenter.py", root / "mask", image, "--out", root / "p", "--device", "cpu")
            with Image.open(root / "p/mask.png") as mask:
                self.assertEqual(mask.size, (64, 64))


if __name__ == "__main__":
    unittest.main()
