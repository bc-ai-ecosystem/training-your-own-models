import unittest
from queue_time import accept, fit


class Gate(unittest.TestCase):
    def test_guardrail(self):
        self.assertEqual(fit([(1, 6), (3, 10)]), [4, 2])
        self.assertFalse(accept(3, 1, 2, 1.26))
        self.assertTrue(accept(3, 1, 2, 1.25))
