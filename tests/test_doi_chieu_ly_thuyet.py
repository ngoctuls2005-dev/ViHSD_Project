"""Kiem thu script doi chieu cong thuc ly thuyet (le SVM, bo phieu da so)."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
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


if __name__ == "__main__":
    unittest.main()
