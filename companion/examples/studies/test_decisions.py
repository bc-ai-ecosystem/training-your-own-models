import hashlib
import json
import unittest

import decisions


class Decisions(unittest.TestCase):
    def test_replay(self):
        for key in decisions.CHECKS:
            result = decisions.replay(key)
            self.assertTrue(result)
            path = decisions.ROOT.parents[2] / f"evidence/receipts/audit-{key}.json"
            if path.exists():
                receipt = json.loads(path.read_bytes())
                raw = (decisions.ROOT / f"{key}.json").read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), receipt["study"]["replay_sha256"])
                for m in receipt["metrics"]:
                    self.assertAlmostEqual(m["value"], result[m["key"]])

    def test_broken_vector(self):
        panel = json.loads((decisions.ROOT / "embedding.json").read_bytes())
        panel["cases"][0]["served"][0] += .1
        with self.assertRaises(ValueError):
            decisions.embedding(panel)
