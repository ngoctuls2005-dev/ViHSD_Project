"""Kiem thu chat luong va tien xu ly bang du lieu nho cho ky thuat."""

import unittest
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from vihsd.preprocessing import (
    compare_text_versions,
    normalize_series,
    normalize_text,
    preprocessing_summary,
    rule_hit_counts,
)
from vihsd.quality import (
    class_balance_summary,
    cross_split_duplicate_audit,
    cross_split_duplicate_summary,
    quality_issue_table,
)


VALID_LABELS = ("CLEAN", "OFFENSIVE", "HATE")


class QualityAndPreprocessingTests(unittest.TestCase):
    def test_quality_counts_missing_blank_duplicates_conflicts_and_invalid_labels(self):
        frame = pd.DataFrame(
            {
                "body": ["Xin   chào", "xin chào", "   ", None, "kooooo!!!"],
                "target": ["CLEAN", "HATE", "OFFENSIVE", "UNKNOWN", "INVALID"],
            }
        )
        issues = quality_issue_table(frame, "body", "target", VALID_LABELS)
        counts = issues.set_index("issue")["count"]
        self.assertEqual(int(counts["missing_text"]), 1)
        self.assertEqual(int(counts["blank_text"]), 1)
        self.assertEqual(int(counts["duplicate_text_excess_rows"]), 1)
        self.assertEqual(int(counts["conflicting_duplicate_rows"]), 2)
        self.assertEqual(int(counts["invalid_label"]), 2)
        self.assertFalse(issues["safe_example"].str.contains("Xin", case=False).any())

    def test_class_balance_reports_all_requested_labels_and_ratio(self):
        frame = pd.DataFrame({"target": ["CLEAN", "CLEAN", "OFFENSIVE", "HATE"]})
        distribution, ratio = class_balance_summary(frame, "target", VALID_LABELS)
        self.assertEqual(distribution["sample_count"].tolist(), [2, 1, 1])
        self.assertEqual(ratio, 2.0)

    def test_cross_split_overlap_normalizes_case_and_whitespace_without_text_output(self):
        splits = {
            "train": pd.DataFrame({"body": ["Xin  chào", "không sao"]}),
            "test": pd.DataFrame({"body": ["xin chào", "khác"]}),
            "validation": pd.DataFrame({"body": ["Không sao"]}),
        }
        overlap = cross_split_duplicate_summary(splits, "body")
        self.assertEqual(int(overlap["shared_unique_texts"].sum()), 2)
        self.assertNotIn("body", overlap.columns)

    def test_cross_split_audit_counts_affected_rows_and_label_conflicts(self):
        train = pd.DataFrame(
            {"body": ["same text", "ko", "ko"], "target": ["CLEAN", "HATE", "OFFENSIVE"]}
        )
        test = pd.DataFrame(
            {"body": ["same   text", "không"], "target": ["OFFENSIVE", "CLEAN"]}
        )
        before = cross_split_duplicate_audit(
            train, test, "body", "target", {label: label for label in VALID_LABELS}, "before"
        ).iloc[0]
        after = cross_split_duplicate_audit(
            train,
            test,
            "body",
            "target",
            {label: label for label in VALID_LABELS},
            "after",
            text_transform=normalize_text,
        ).iloc[0]
        self.assertEqual(before["shared_unique_texts"], 1)
        self.assertEqual(before["split_a_rows_affected"], 1)
        self.assertEqual(before["conflicting_unique_texts"], 1)
        self.assertEqual(before["differing_label_row_pairs"], 1)
        self.assertEqual(before["conflicting_texts_CLEAN_to_OFFENSIVE"], 1)
        self.assertEqual(after["shared_unique_texts"], 2)
        self.assertEqual(after["split_a_rows_affected"], 3)
        self.assertEqual(after["split_b_rows_affected"], 2)
        self.assertEqual(after["conflicting_unique_texts"], 2)
        self.assertEqual(after["differing_label_row_pairs"], 3)
        self.assertEqual(after["differing_label_pairs_HATE_to_CLEAN"], 1)
        self.assertEqual(after["differing_label_pairs_OFFENSIVE_to_CLEAN"], 1)
        self.assertNotIn("body", before.index)

    def test_unicode_whitespace_and_controlled_abbreviations(self):
        raw = "  Ko   muo\u0302\u0301n!!! 😀  "
        self.assertEqual(normalize_text(raw), "không muốn!!! 😀")

    def test_negation_punctuation_emoji_and_unlisted_words_are_preserved(self):
        self.assertEqual(normalize_text("không phải không!!! 😀"), "không phải không!!! 😀")
        self.assertEqual(normalize_text("book ko!"), "book không!")
        self.assertEqual(normalize_text("nhe nhe", {"nhe": "nhé"}), "nhé nhé")

    def test_obfuscation_elongation_laughter_and_urls(self):
        self.assertEqual(normalize_text("Đ.M nguuuuu kkkk"), "đm ngu haha")
        self.assertEqual(normalize_text("ng*u v-l"), "ngu vl")
        self.assertEqual(normalize_text("xem www.abc.com hahaha"), "xem url haha")
        # So thap phan va so co don vi khong bi noi/doi
        self.assertEqual(normalize_text("3k 1.000 đồng"), "3k 1.000 đồng")

    def test_profanity_variants_share_one_canonical_token(self):
        variants = {normalize_text(v) for v in ("dm", "đmm", "dcm", "đ.m")}
        self.assertEqual(variants, {"đm"})

    def test_censorship_evasion_variants_normalization(self):
        # Kiem thu cac bien the ne kiem duyet moi duoc bo sung boi Tai
        self.assertEqual(normalize_text("nói clg thế"), "nói cl thế")
        self.assertEqual(normalize_text("gắt vđ luôn"), "gắt vcl luôn")
        self.assertEqual(normalize_text("dell hiểu gì"), "đéo hiểu gì")
        self.assertEqual(normalize_text("đồ ml md"), "đồ mặt lồn mất dạy")
        self.assertEqual(normalize_text("bắn chetme luôn"), "bắn chết mẹ luôn")
        self.assertEqual(normalize_text("đuỹ mọe mày"), "đĩ mẹ mày")
        # Ho "Bùi" va tu nhap nhang "đb" khong bi doi thanh tu tuc
        self.assertEqual(normalize_text("Bùi Thắng đb"), "bùi thắng đb")
        self.assertEqual(normalize_text("hack bằng loz"), "hack bằng lồn")
        self.assertEqual(normalize_text("mấy ông già 3///"), "mấy ông già 3 que")
        # Tu nhap nhang nhu lol hoac ba ga duoc giu nguyen de tranh false positive
        self.assertEqual(normalize_text("chơi lol"), "chơi lol")
        self.assertEqual(normalize_text("ba gà"), "ba gà")

    def test_rule_hit_counts_report_counts_without_text(self):
        counts = rule_hit_counts(["kkkk", "ko", None, "bình thường"])
        self.assertEqual(counts["laugh"], 1)
        self.assertEqual(counts["teencode"], 1)
        self.assertTrue(all(isinstance(v, int) for v in counts.values()))

    def test_series_processing_does_not_mutate_original_and_summarizes_changes(self):
        original = pd.Series(["ko vui", "không sao", None])
        processed = normalize_series(original)
        comparison = compare_text_versions(original)
        summary = preprocessing_summary(original, processed)
        self.assertEqual(original.iloc[0], "ko vui")
        self.assertEqual(processed.iloc[0], "không vui")
        self.assertEqual(summary["changed_row_count"], 1)
        self.assertEqual(len(comparison), 3)

    def test_quality_command_writes_safe_tables_and_cross_split_counts(self):
        project_root = Path(__file__).resolve().parents[1]
        train = pd.DataFrame(
            {"body": ["Same text", "kooooo!!!"], "target": ["CLEAN", "HATE"]}
        )
        test = pd.DataFrame({"body": ["same   text"], "target": ["OFFENSIVE"]})
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            train_path = temporary_path / "train.csv"
            test_path = temporary_path / "test.csv"
            output_path = temporary_path / "audit"
            train.to_csv(train_path, index=False, encoding="utf-8-sig")
            test.to_csv(test_path, index=False, encoding="utf-8-sig")
            command = [
                sys.executable,
                str(project_root / "scripts" / "audit_quality.py"),
                "--split",
                f"train={train_path}",
                "--split",
                f"test={test_path}",
                "--text-column",
                "body",
                "--label-column",
                "target",
                "--allowed-label",
                "CLEAN",
                "--allowed-label",
                "OFFENSIVE",
                "--allowed-label",
                "HATE",
                "--output-dir",
                str(output_path),
            ]
            completed = subprocess.run(
                command,
                cwd=project_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            overlap = pd.read_csv(output_path / "cross_split_overlap.csv")
            self.assertEqual(int(overlap.loc[0, "shared_unique_texts"]), 1)
            issues = pd.read_csv(output_path / "quality_issues.csv")
            self.assertNotIn("Same text", " ".join(issues["safe_example"].astype(str)))


if __name__ == "__main__":
    unittest.main()
