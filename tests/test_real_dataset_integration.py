"""Kiem thu tich hop voi ViHSD that; chi chay khi dat VIHSD_RUN_INTEGRATION=1."""

import os
import unittest
from pathlib import Path

from vihsd.experiment import load_official_frames
from vihsd.preprocessing import normalize_text
from vihsd.quality import cross_split_duplicate_audit

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("VIHSD_RUN_INTEGRATION") == "1",
                     "Dat VIHSD_RUN_INTEGRATION=1 khi da co du lieu ViHSD cuc bo")
class RealDatasetIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = load_official_frames(
            PROJECT_ROOT / "data" / "raw" / "uitnlp_vihsd",
            PROJECT_ROOT / "data" / "raw" / "uitnlp_vihsd_provenance.json",
        )

    def test_official_split_sizes_and_labels(self):
        self.assertEqual({k: len(v) for k, v in self.frames.items()},
                         {"train": 24048, "validation": 2672, "test": 6680})
        counts = self.frames["train"]["label_id"].value_counts().to_dict()
        self.assertEqual(counts, {0: 19886, 2: 2556, 1: 1606})

    def test_train_test_overlap_audit_on_raw_text(self):
        names = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
        before = cross_split_duplicate_audit(self.frames["train"], self.frames["test"],
                                             "free_text", "label_id", names, "before").iloc[0]
        self.assertEqual(before["shared_unique_texts"], 792)
        self.assertEqual(before["conflicting_unique_texts"], 80)
        after = cross_split_duplicate_audit(self.frames["train"], self.frames["test"],
                                            "free_text", "label_id", names, "after",
                                            text_transform=normalize_text).iloc[0]
        # Chuan hoa chi co the gop them van ban, khong tach ra
        self.assertGreaterEqual(after["shared_unique_texts"], before["shared_unique_texts"])


if __name__ == "__main__":
    unittest.main()
