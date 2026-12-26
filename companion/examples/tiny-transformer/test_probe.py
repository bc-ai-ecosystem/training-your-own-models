import unittest
from unittest.mock import patch

import torch

import score_answers
from masking_checks import IGNORE, gradient, small_model


class Probes(unittest.TestCase):
    def test_room_probe_does_not_depend_on_question_order(self):
        original = score_answers.record
        expected = score_answers.two_record_questions()

        def swapped(*args):
            fact, room, color, *rest = original(*args).split("\n")
            return "\n".join([fact, color, room, *rest])

        with patch.object(score_answers, "record", swapped):
            self.assertEqual(expected, score_answers.two_record_questions())
        self.assertEqual(len(expected), 156)
        self.assertTrue(all("Where is" in q.prompt for q, _ in expected))

    def test_empty_update(self):
        x = torch.tensor([[1, 2, 3]])
        with self.assertRaisesRegex(ValueError, "no graded"):
            gradient(small_model(), [(x, torch.full_like(x, IGNORE))], lambda n: n)
