"""Chi so danh gia, ma tran nham lan va nhom van ban trung."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from vihsd.preprocessing import normalize_text
from vihsd.quality import normalize_for_duplicate_check

LABEL_IDS = (0, 1, 2)
LABEL_NAMES = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}


def classification_metrics(y_true, y_pred) -> dict[str, float | int]:
    """Tao chi so tong hop va theo lop, khong kem mau van ban."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(LABEL_IDS),
        zero_division=0,
    )
    result: dict[str, float | int] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=list(LABEL_IDS), average="macro", zero_division=0
        )),
    }
    for index, label_id in enumerate(LABEL_IDS):
        label = LABEL_NAMES[label_id].lower()
        result[f"precision_{label}"] = float(precision[index])
        result[f"recall_{label}"] = float(recall[index])
        result[f"f1_{label}"] = float(f1[index])
        result[f"support_{label}"] = int(support[index])
    return result


def confusion_matrix_rows(y_true, y_pred, model: str, split: str) -> list[dict[str, int | str]]:
    """Tao cac o ma tran nham lan theo thu tu nhan co dinh."""
    matrix = confusion_matrix(y_true, y_pred, labels=list(LABEL_IDS))
    return [
        {
            "split": split,
            "model": model,
            "true_label": LABEL_NAMES[true_id],
            "predicted_label": LABEL_NAMES[predicted_id],
            "count": int(matrix[row, column]),
        }
        for row, true_id in enumerate(LABEL_IDS)
        for column, predicted_id in enumerate(LABEL_IDS)
    ]


def duplicate_group_ids(texts: Iterable[object]) -> np.ndarray:
    """Gom van ban trung theo khoa da chuan hoa, khong tra noi dung ra ngoai."""
    keys = []
    for index, value in enumerate(texts):
        if pd.isna(value):
            keys.append(("missing", index))
            continue
        normalized = normalize_text(value)
        key = normalize_for_duplicate_check(normalized)
        keys.append(("text", key))
    lookup: dict[tuple[str, object], int] = {}
    group_ids = np.empty(len(keys), dtype=np.int64)
    for index, key in enumerate(keys):
        if key not in lookup:
            lookup[key] = len(lookup)
        group_ids[index] = lookup[key]
    return group_ids


def duplicate_group_summary(texts: Iterable[object], labels) -> dict[str, int]:
    """Dem nhom van ban duy nhat va nhom co nhieu nhan."""
    group_ids = duplicate_group_ids(texts)
    y = np.asarray(labels)
    if len(group_ids) != len(y):
        raise ValueError("So van ban va nhan khong khop")
    label_sets: dict[int, set[object]] = defaultdict(set)
    for group_id, label in zip(group_ids, y):
        label_sets[int(group_id)].add(label.item() if hasattr(label, "item") else label)
    return {
        "rows": int(len(group_ids)),
        "unique_text_groups": int(len(label_sets)),
        "duplicate_excess_rows": int(len(group_ids) - len(label_sets)),
        "conflicting_label_groups": int(sum(len(values) > 1 for values in label_sets.values())),
    }


def make_cv_schemes(n_splits: int = 3, random_state: int = 42):
    """Tao stratified split va grouped split co seed co dinh."""
    if n_splits < 2:
        raise ValueError("n_splits phai tu 2 tro len")
    return {
        "stratified": StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        ),
        "stratified_group": StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        ),
    }
