"""Bieu dien TF-IDF va cac bo phan loai cho bai toan ViHSD."""

from __future__ import annotations

import unicodedata
import re
from functools import lru_cache
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from vihsd.preparation import vietnamese_word_tokenize
from vihsd.preprocessing import normalize_text


LABEL_IDS = (0, 1, 2)
LABEL_NAMES = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
RANDOM_STATE = 42
FEATURE_MODES = ("word_basic", "word", "char", "combined")


# ---------------------------------------------------------------------------
# Multinomial Naive Bayes cai dat bang NumPy
# ---------------------------------------------------------------------------
class NumpyMultinomialNB(ClassifierMixin, BaseEstimator):
    """Multinomial Naive Bayes tu cai dat, ho tro ma tran sparse.

    P(c | x) ~ P(c) * prod_j P(w_j | c)^x_j
    P(w_j | c) = (N_cj + alpha) / (N_c + alpha * |V|)   (lam tron Laplace/Lidstone)
    Tinh trong khong gian log de tranh tran so.
    """

    def __init__(self, alpha: float = 1.0, fit_prior: bool = True):
        self.alpha = alpha
        self.fit_prior = fit_prior

    @staticmethod
    def _check_non_negative(X) -> None:
        values = X.data if sparse.issparse(X) else X
        if np.any(values < 0):
            raise ValueError("MultinomialNB yeu cau dac trung khong am")

    def fit(self, X, y):
        try:
            alpha = float(self.alpha)
        except (TypeError, ValueError) as error:
            raise ValueError("alpha phai la so huu han lon hon 0") from error
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha phai la so huu han lon hon 0")
        X, y = check_X_y(X, y, accept_sparse="csr", dtype=np.float64)
        self._check_non_negative(X)

        self.classes_, class_index = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        self.n_features_in_ = int(X.shape[1])
        self.class_count_ = np.bincount(class_index, minlength=n_classes).astype(np.float64)
        # Ma tran chi bao one-hot (n_lop x n_mau) nhan voi X -> tong dac trung theo lop.
        indicator = sparse.csr_matrix(
            (np.ones(len(y)), (class_index, np.arange(len(y)))), shape=(n_classes, len(y))
        )
        self.feature_count_ = np.asarray((indicator @ X).todense()) if sparse.issparse(X) \
            else indicator @ X

        smoothed = self.feature_count_ + alpha
        self.feature_log_prob_ = np.log(smoothed) - np.log(smoothed.sum(axis=1))[:, None]
        if self.fit_prior:
            self.class_log_prior_ = np.log(self.class_count_ / self.class_count_.sum())
        else:
            self.class_log_prior_ = np.full(n_classes, -np.log(n_classes))
        return self

    def _joint_log_likelihood(self, X):
        check_is_fitted(self, ("classes_", "feature_log_prob_", "class_log_prior_"))
        X = check_array(X, accept_sparse="csr", dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("So chieu dac trung khong khop voi luc fit")
        self._check_non_negative(X)
        return np.asarray(X @ self.feature_log_prob_.T) + self.class_log_prior_

    def predict_log_proba(self, X):
        joint = self._joint_log_likelihood(X)
        return joint - logsumexp(joint, axis=1)[:, None]

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]


# ---------------------------------------------------------------------------
# Dieu chinh nguong quyet dinh
# ---------------------------------------------------------------------------
def _decision_scores(model, X) -> np.ndarray:
    """Diem quyet dinh: log-xac-suat voi Naive Bayes, decision_function voi model tuyen tinh."""
    if hasattr(model, "predict_log_proba") and not hasattr(model, "decision_function"):
        return np.asarray(model.predict_log_proba(X))
    return np.asarray(model.decision_function(X))


def fit_class_offsets(scores: np.ndarray, y, classes, n_grid: int = 61, rounds: int = 3):
    """Tim do lech cong vao diem tung lop de toi da F1 macro (lop dau giu 0).

    Do lech duong cho mot lop thieu so tuong duong ha nguong de du doan lop do.
    Dung coordinate search tren luoi deu, quy mo theo do lech chuan cua diem.
    """
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y)
    classes = np.asarray(classes)
    offsets = np.zeros(scores.shape[1])
    best = f1_score(y, classes[np.argmax(scores, axis=1)], average="macro", zero_division=0)
    span = 1.5 * float(np.std(scores)) or 1.0
    grid = np.linspace(-span, span, n_grid)
    for _ in range(rounds):
        improved = False
        for k in range(1, scores.shape[1]):
            for value in grid:
                trial = offsets.copy()
                trial[k] = value
                pred = classes[np.argmax(scores + trial, axis=1)]
                score = f1_score(y, pred, average="macro", zero_division=0)
                if score > best + 1e-9:
                    best, offsets, improved = score, trial, True
        if not improved:
            break
    return offsets, float(best)


class ThresholdAdjustedClassifier(ClassifierMixin, BaseEstimator):
    """Boc mot classifier va hoc do lech nguong tu du doan out-of-fold tren Train.

    Buoc fit: (1) cross-validation noi bo tren du lieu fit de lay diem out-of-fold,
    (2) tim do lech toi uu F1 macro tren diem do, (3) fit lai classifier tren toan
    bo du lieu fit. Vi vay nguong khong bao gio duoc hoc tu Validation/Test.
    """

    def __init__(self, estimator=None, inner_cv: int = 3, random_state: int = RANDOM_STATE):
        self.estimator = estimator
        self.inner_cv = inner_cv
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        splitter = StratifiedKFold(self.inner_cv, shuffle=True, random_state=self.random_state)
        oof = np.zeros((X.shape[0], len(self.classes_)))
        for train_index, valid_index in splitter.split(np.zeros(len(y)), y):
            model = clone(self.estimator).fit(X[train_index], y[train_index])
            oof[valid_index] = _decision_scores(model, X[valid_index])
        self.offsets_, self.oof_macro_f1_ = fit_class_offsets(oof, y, self.classes_)
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def decision_function(self, X):
        check_is_fitted(self, "estimator_")
        return _decision_scores(self.estimator_, X) + self.offsets_

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


# ---------------------------------------------------------------------------
# Chuan hoa va TF-IDF
# ---------------------------------------------------------------------------
_BASIC_WHITESPACE = re.compile(r"\s+")


def basic_normalize(text: str) -> str:
    """Chuan hoa toi thieu (NFC + khoang trang) dung cho thi nghiem doi chung."""
    return _BASIC_WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def _to_strings(texts: Iterable[object], function) -> np.ndarray:
    result = []
    for value in texts:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            result.append("")
        elif isinstance(value, str):
            result.append(str(function(value)))
        else:
            raise TypeError("Moi van ban phai la chuoi hoac gia tri thieu")
    return np.asarray(result, dtype=object)


def normalize_texts(texts: Iterable[object]) -> np.ndarray:
    """Chuan hoa day du (teencode, tu ne kiem duyet); gia tri thieu -> chuoi rong."""
    return _to_strings(texts, normalize_text)


def basic_normalize_texts(texts: Iterable[object]) -> np.ndarray:
    return _to_strings(texts, basic_normalize)


@lru_cache(maxsize=200_000)
def cached_word_tokenize(text: str) -> tuple[str, ...]:
    """Tach tu PyVi co bo nho dem: tach tu khong hoc tu du lieu nen dung chung giua cac fold."""
    return tuple(vietnamese_word_tokenize(text))


def _tokenize(text: str) -> list[str]:
    return list(cached_word_tokenize(text))


def _word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=_tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


def _char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        lowercase=False,
        ngram_range=(2, 5),
        min_df=2,
        sublinear_tf=True,
    )


def make_text_transformer(feature_mode: str = "combined") -> Pipeline:
    """Pipeline chuan hoa + TF-IDF; duoc fit lai rieng trong tung fold.

    word_basic: chuan hoa toi thieu + n-gram tu (doi chung cho buoc teencode)
    word:       chuan hoa day du + n-gram tu (PyVi, 1-2)
    char:       chuan hoa day du + n-gram ky tu (2-5, trong ranh gioi tu)
    combined:   ghep word va char
    """
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"feature_mode phai thuoc {FEATURE_MODES}")
    normalizer = basic_normalize_texts if feature_mode == "word_basic" else normalize_texts
    if feature_mode in ("word", "word_basic"):
        vectorizer = _word_vectorizer()
    elif feature_mode == "char":
        vectorizer = _char_vectorizer()
    else:
        vectorizer = FeatureUnion([("word", _word_vectorizer()), ("char", _char_vectorizer())])
    return Pipeline(
        [
            ("normalize", FunctionTransformer(normalizer, validate=False)),
            ("tfidf", vectorizer),
        ]
    )


def build_text_pipeline(estimator, feature_mode: str = "combined") -> Pipeline:
    """Noi chuan hoa -> TF-IDF -> classifier thanh mot Pipeline duy nhat."""
    transformer = make_text_transformer(feature_mode)
    return Pipeline(transformer.steps + [("classifier", estimator)])


def feature_names(pipeline: Pipeline) -> np.ndarray:
    """Ten dac trung theo dung thu tu cot cua ma tran TF-IDF."""
    tfidf = pipeline.named_steps["tfidf"]
    if isinstance(tfidf, FeatureUnion):
        names = []
        for prefix, part in tfidf.transformer_list:
            names.extend(f"{prefix}:{name}" for name in part.get_feature_names_out())
        return np.asarray(names, dtype=object)
    return np.asarray([f"word:{name}" for name in tfidf.get_feature_names_out()], dtype=object)


# ---------------------------------------------------------------------------
# Danh sach mo hinh
# ---------------------------------------------------------------------------
def make_estimators(random_state: int = RANDOM_STATE) -> dict[str, BaseEstimator]:
    """Cau hinh mac dinh cua tung ho mo hinh (truoc khi tinh chinh)."""
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "multinomial_nb_numpy": NumpyMultinomialNB(alpha=0.1),
        "multinomial_nb_sklearn": MultinomialNB(alpha=0.1),
        "complement_nb": ComplementNB(alpha=0.3),
        "bernoulli_nb": BernoulliNB(alpha=0.1, binarize=0.0),
        "logistic_regression": LogisticRegression(
            C=4.0, class_weight="balanced", max_iter=2000, random_state=random_state
        ),
        "linear_svc": LinearSVC(C=0.5, class_weight="balanced", random_state=random_state),
    }


# Luoi sieu tham so nho cho tung ho (tinh chinh bang grouped CV tren Train).
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "multinomial_nb_numpy": {"alpha": [0.01, 0.03, 0.1, 0.3, 1.0]},
    "complement_nb": {"alpha": [0.03, 0.1, 0.3, 1.0]},
    "bernoulli_nb": {"alpha": [0.01, 0.03, 0.1, 0.3]},
    "logistic_regression": {"C": [1.0, 4.0, 16.0]},
    "linear_svc": {"C": [0.1, 0.3, 1.0]},
}

# Cac ho duoc thu them phien ban dieu chinh nguong.
THRESHOLD_FAMILIES = ("multinomial_nb_numpy", "complement_nb", "logistic_regression", "linear_svc")
