"""Standard-library tests: python -m unittest test_image_run_manifest"""
import json
import tempfile
import unittest
from pathlib import Path

from image_run_manifest import WEIGHTS, base_identity, check_adapter, dataset_identity


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for name in ("one", "two"):
            path = self.root / name / WEIGHTS
            path.parent.mkdir(parents=True)
            path.write_bytes(name.encode() * 100)
        self.adapter = self.root / "run" / "step-0100"
        self.adapter.mkdir(parents=True)
        (self.root / "run/run.json").write_text(json.dumps({"base": base_identity(self.root / "one")}))
        self.data = self.root / "data"
        self.data.mkdir()
        (self.data / "a.png").write_bytes(b"picture")
        self.caption("a red mug")

    def tearDown(self):
        self.temp.cleanup()

    def caption(self, text, file_name="a.png"):
        (self.data / "metadata.jsonl").write_text(json.dumps({"file_name": file_name, "text": text}) + "\n")

    def test_adapter_only_loads_on_its_own_base(self):
        check_adapter(self.adapter, self.root / "one")
        with self.assertRaises(ValueError):
            check_adapter(self.adapter, self.root / "two")

    def test_changed_caption_or_picture_changes_the_identity(self):
        before = dataset_identity(self.data)
        self.caption("a blue mug")
        relabelled = dataset_identity(self.data)
        self.assertNotEqual(before, relabelled)
        (self.data / "a.png").write_bytes(b"other picture")
        self.assertNotEqual(relabelled, dataset_identity(self.data))

    def test_picture_outside_the_folder_is_refused(self):
        self.caption("a red mug", "../one/" + WEIGHTS)
        with self.assertRaises(ValueError):
            dataset_identity(self.data)


if __name__ == "__main__":
    unittest.main()
