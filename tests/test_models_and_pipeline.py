"""Kiem thu mo hinh, dieu chinh nguong va quy trinh thuc nghiem tren fixture nho."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from vihsd.experiment import mask_term, run_pipeline
from vihsd.model_evaluation import (
    classification_metrics,
    confusion_matrix_rows,
    duplicate_group_ids,
    duplicate_group_summary,
)
from vihsd.models import (
    NumpyMultinomialNB,
    ThresholdAdjustedClassifier,
    build_text_pipeline,
    fit_class_offsets,
    make_text_transformer,
)


def fixture_frame(prefix: str, repeats: int, seed: int) -> pd.DataFrame:
    """Du lieu ky thuat tong hop: moi lop co tu dac trung rieng + nhieu chung."""
    rng = np.random.default_rng(seed)
    words = {0: ["hay", "đẹp", "vui"], 1: ["ngu", "dở", "xàm"], 2: ["cút", "bọn", "ghét"]}
    filler = ["anh", "chị", "phim", "hôm", "nay", "xem", "bài"]
    rows = []
    for label, count in ((0, repeats * 4), (1, repeats), (2, repeats)):
        for i in range(count):
            tokens = list(rng.choice(filler, 4)) + list(rng.choice(words[label], 2))
            rows.append({"free_text": f"{prefix} " + " ".join(tokens) + f" {i % 7}", "label_id": label})
    return pd.DataFrame(rows)


class NaiveBayesTests(unittest.TestCase):
    def test_numpy_naive_bayes_matches_sklearn_on_sparse_data(self):
        matrix = csr_matrix(np.asarray([[2.0, 0, 1, 0], [1, 1, 0, 0], [0, 2, 0, 1],
                                        [0, 1, 0, 2], [1, 0, 1, 0], [0, 0, 1, 2]]))
        labels = np.asarray([0, 0, 1, 1, 0, 2])
        for alpha in (0.1, 1.0):
            expected = MultinomialNB(alpha=alpha).fit(matrix, labels)
            actual = NumpyMultinomialNB(alpha=alpha).fit(matrix, labels)
            np.testing.assert_allclose(actual.feature_log_prob_, expected.feature_log_prob_, atol=1e-12)
            np.testing.assert_allclose(actual.predict_log_proba(matrix),
                                       expected.predict_log_proba(matrix), atol=1e-12)
            np.testing.assert_array_equal(actual.predict(matrix), expected.predict(matrix))

    def test_numpy_naive_bayes_rejects_negative_values_and_bad_alpha(self):
        with self.assertRaisesRegex(ValueError, "khong am"):
            NumpyMultinomialNB().fit(csr_matrix([[1.0, -0.1], [0.0, 1.0]]), [0, 1])
        for alpha in (0, -1, np.nan, np.inf):
            with self.subTest(alpha=alpha), self.assertRaisesRegex(ValueError, "alpha"):
                NumpyMultinomialNB(alpha=alpha).fit(csr_matrix([[1.0], [0.0]]), [0, 1])

    def test_zero_vectors_fall_back_to_class_priors(self):
        model = NumpyMultinomialNB().fit(csr_matrix((3, 4)), [0, 0, 1])
        np.testing.assert_allclose(model.predict_proba(csr_matrix((2, 4))), [[2 / 3, 1 / 3]] * 2)


class ThresholdTests(unittest.TestCase):
    def test_offsets_never_decrease_macro_f1_on_fitted_scores(self):
        rng = np.random.default_rng(0)
        y = np.repeat([0, 1, 2], [80, 10, 10])
        scores = rng.normal(size=(100, 3))
        scores[:, 0] += 1.0  # lop da so luon duoc uu tien
        baseline = classification_metrics(y, scores.argmax(1))["macro_f1"]
        offsets, best = fit_class_offsets(scores, y, np.array([0, 1, 2]))
        self.assertEqual(offsets[0], 0.0)
        self.assertGreaterEqual(best, baseline)

    def test_wrapper_learns_offsets_only_from_fit_data(self):
        frame = fixture_frame("a", 12, 1)
        pipeline = build_text_pipeline(ThresholdAdjustedClassifier(LinearSVC(C=0.5)), "char")
        pipeline.fit(frame["free_text"], frame["label_id"])
        classifier = pipeline.named_steps["classifier"]
        self.assertEqual(classifier.offsets_.shape, (3,))
        self.assertTrue(set(pipeline.predict(frame["free_text"])) <= {0, 1, 2})


class PipelineTests(unittest.TestCase):
    def test_vocabulary_is_learned_from_fit_texts_only(self):
        transformer = make_text_transformer("char")
        transformer.fit(["phim hay", "phim dở", "phim vui"])
        vocabulary = transformer.named_steps["tfidf"].vocabulary_
        self.assertIn("phim", vocabulary)
        self.assertNotIn("xyz", vocabulary)

    def test_missing_text_becomes_empty_without_mutating_input(self):
        values = pd.Series(["ko thich", "ko vui", None])
        matrix = make_text_transformer("char").fit_transform(values)
        self.assertEqual(matrix.shape[0], 3)
        self.assertTrue(pd.isna(values.iloc[2]))

    def test_duplicate_groups_and_metrics(self):
        texts = ["Xin   chào", "xin chào", "ko thích", None]
        groups = duplicate_group_ids(texts)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(duplicate_group_summary(texts, [0, 1, 1, 2])["conflicting_label_groups"], 1)
        metrics = classification_metrics([0, 0, 1], [0, 0, 0])
        self.assertEqual(metrics["f1_hate"], 0.0)
        self.assertEqual(len(confusion_matrix_rows([0, 1, 2], [0, 0, 2], "m", "s")), 9)

    def test_mask_term_hides_inner_letters(self):
        self.assertEqual(mask_term("word:thằng ngu"), "word:t***g n*u")


class EndToEndTests(unittest.TestCase):
    def test_pipeline_runs_all_stages_on_fixture_without_text_in_public_outputs(self):
        frames = {"train": fixture_frame("tr", 15, 1), "validation": fixture_frame("va", 6, 2),
                  "test": fixture_frame("te", 6, 3)}
        with tempfile.TemporaryDirectory() as directory:
            output, local = Path(directory) / "results", Path(directory) / "local"
            result = run_pipeline(frames, output, local, n_splits=2,
                                  feature_modes=("char",), log=lambda _: None)
            manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["test_evaluated"])
            self.assertTrue(manifest["selection"]["locked_before_test"])
            self.assertIn(result["selection"]["model"],
                          set(pd.read_csv(output / "stage3_model_validation.csv")["model"]))
            folds = pd.read_csv(output / "stage3_model_cv_folds.csv")
            grouped = folds[folds["scheme"] == "stratified_group"]
            self.assertEqual(int(grouped["duplicate_groups_crossing_fold"].sum()), 0)
            # Cac bang cong khai khong chua van ban goc
            public_text = " ".join(path.read_text(encoding="utf-8-sig") for path in output.glob("*.csv"))
            self.assertNotIn(frames["test"]["free_text"].iloc[0], public_text)
            for name in ("stage4_ablation.csv", "stage4_learning_curve.csv", "stage4_stability_summary.csv"):
                self.assertTrue((output / name).exists(), name)
            ablation = pd.read_csv(output / "stage4_ablation.csv")
            self.assertTrue(ablation["step"].str.contains("tinh chỉnh").any())
            self.assertTrue((local / "final_model.joblib").exists())
            self.assertTrue((local / "test_errors_for_manual_review.csv").exists()
                            or result["test_metrics"]["macro_f1"].iloc[0] == 1.0)

    def test_skip_test_never_needs_test_split(self):
        frames = {"train": fixture_frame("tr", 15, 1), "validation": fixture_frame("va", 6, 2)}
        with tempfile.TemporaryDirectory() as directory:
            result = run_pipeline(frames, Path(directory) / "r", Path(directory) / "l", n_splits=2,
                                  feature_modes=("char",), evaluate_test=False, log=lambda _: None)
            self.assertFalse(result["manifest"]["test_evaluated"])


if __name__ == "__main__":
    unittest.main()
