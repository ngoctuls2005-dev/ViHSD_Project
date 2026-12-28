"""Kiem thu script doi chieu cong thuc ly thuyet (le SVM, bo phieu, trong so lop, kiem dinh)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "doi_chieu_ly_thuyet.py"
spec = importlib.util.spec_from_file_location("doi_chieu_ly_thuyet", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


class TheoryCheckTests(unittest.TestCase):
    def test_majority_accuracy_matches_binomial_formula(self):
        # T = 3, p = 0,7: 3 * 0,7^2 * 0,3 + 0,7^3 = 0,784
        self.assertAlmostEqual(script.majority_accuracy_if_independent([0.7] * 3), 0.784)
        self.assertAlmostEqual(script.majority_accuracy_if_independent([0.5] * 3), 0.5)

    def test_margin_table_follows_soft_margin_theory(self):
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1, 2], 40)
        x = csr_matrix(rng.normal(size=(120, 6)) + np.eye(3, 6)[y])
        table = script.margin_table(x, y, (0.001, 1.0))
        self.assertEqual(len(table), 6)
        np.testing.assert_allclose(table["margin_width"], 2 / table["norm_w"])
        self.assertTrue((table["share_slack_gt_1"] <= table["share_slack_gt_0"]).all())
        self.assertTrue(table["share_slack_gt_0"].between(0, 1).all())
        width = table.pivot(index="label", columns="C", values="margin_width")
        self.assertTrue((width[0.001] > width[1.0]).all())

    def test_corrected_ttest_reduces_to_paired_ttest_without_overlap(self):
        first, second = [0.66, 0.65, 0.67, 0.64], [0.65, 0.65, 0.64, 0.65]
        plain = script.corrected_paired_ttest(first, second, 0.0)
        expected = stats.ttest_rel(first, second)
        self.assertAlmostEqual(plain["t"], expected.statistic)
        self.assertAlmostEqual(plain["p_value"], expected.pvalue)
        self.assertEqual(plain["wins"], 2)
        # Hieu chinh lam phuong sai lon hon nen kho bac bo gia thuyet khong hon
        self.assertGreater(script.corrected_paired_ttest(first, second, 0.5)["p_value"], plain["p_value"])

    def test_svc_variant_switches_each_component(self):
        plain = script.svc_variant(0.3, False, False)
        self.assertIsNone(plain.class_weight)
        self.assertEqual(plain.C, 0.3)
        self.assertEqual(script.svc_variant(0.3, True, False).class_weight, "balanced")
        both = script.svc_variant(0.3, True, True)
        self.assertIsInstance(both, script.ThresholdAdjustedClassifier)
        self.assertEqual(both.estimator.class_weight, "balanced")

    def test_class_weight_folds_reuses_stability_rows(self):
        rng = np.random.default_rng(0)
        words = np.array([["tot", "dep", "vui"], ["te", "do", "chan"], ["xau", "ghet", "toi"]])
        y = np.repeat([0, 1, 2], (60, 24, 24))
        texts = [" ".join(rng.choice(words[label], 3)) + f" so{index}" for index, label in enumerate(y)]
        columns = [f"cv_{name}" for name in script.WEIGHT_METRICS]
        stability = pd.DataFrame([{"model": model, "seed": 0, "fold": fold, **dict.fromkeys(columns, 0.5)}
                                  for model in ("linear_svc", "linear_svc+threshold", "khac")
                                  for fold in (1, 2, 3)])
        table = script.class_weight_folds(texts, y, 0.3, stability)
        self.assertEqual(table["variant"].value_counts().to_dict(),
                         dict.fromkeys(script.WEIGHT_VARIANTS.values(), 3))
        self.assertTrue((table.loc[table["variant"] == "trong_so", columns] == 0.5).all().all())
        self.assertTrue(table[columns].apply(lambda c: c.between(0, 1)).all().all())


if __name__ == "__main__":
    unittest.main()
