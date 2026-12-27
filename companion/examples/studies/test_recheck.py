import hashlib
import json
import unittest

import recheck


class Evidence(unittest.TestCase):
    def test_replay(self):
        for study, receipt in [("cutouts", "paper-panel"),
                               ("reports", "washer-reports"), ("search", "help-search"),
                               ("vision", "washer-features"), ("notes", "work-orders")]:
            result = recheck.replay(study)
            self.assertTrue(result)
            path = recheck.ROOT.parents[2] / "evidence/receipts" / (receipt + ".json")
            if path.exists():
                data = json.loads(path.read_bytes())
                metrics = {m["key"]: m["value"] for m in data["metrics"]}
                checksum = hashlib.sha256((recheck.ROOT / (study + ".json")).read_bytes()).hexdigest()
                self.assertEqual(checksum, data["study"]["replay_sha256"])
                for key, value in result.items():
                    self.assertAlmostEqual(value, metrics[key])

    def test_missing_case(self):
        with self.assertRaises(ValueError):
            recheck.paired(["a", "b"], {"b": 2})

    def test_wrong_control(self):
        data = json.loads((recheck.ROOT / "reports.json").read_bytes())
        row = next(iter(data["runs"]["s7"]["swapped"]))
        data["runs"]["s7"]["swapped"][row]["image"] = row
        with self.assertRaises(ValueError):
            recheck.reports(data)
