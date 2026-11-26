"""Quy trinh thuc nghiem ViHSD tu dau den cuoi.

Giai doan (chi giai doan 5 duoc doc nhan Test):
  1. So sanh bieu dien dac trung bang CV tren Train.
  2. Tinh chinh sieu tham so nho bang StratifiedGroupKFold tren Train.
  3. So sanh mo hinh (co/khong dieu chinh nguong): CV tren Train + Validation.
  4. Khoa cau hinh co Validation Macro F1 cao nhat.
  5. Fit lai tren Train+Validation, danh gia Test mot lan.
  6. Phan tich loi va dac trung quan trong.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split

from vihsd.data import validate_schema
from vihsd.model_evaluation import (
    classification_metrics,
    confusion_matrix_rows,
    duplicate_group_ids,
    duplicate_group_summary,
    make_cv_schemes,
)
from vihsd.models import (
    FEATURE_MODES,
    LABEL_IDS,
    LABEL_NAMES,
    PARAM_GRIDS,
    RANDOM_STATE,
    THRESHOLD_FAMILIES,
    ThresholdAdjustedClassifier,
    build_text_pipeline,
    feature_names,
    make_estimators,
    make_text_transformer,
)


DATASET_ID = "uitnlp/vihsd"
DATASET_REVISION = "88e81b36ca376867640dad9df295e0f7d499ab80"
TEXT_COLUMN = "free_text"
LABEL_COLUMN = "label_id"
EXPECTED_ROWS = {"train": 24048, "validation": 2672, "test": 6680}
FEATURE_STAGE_MODELS = ("dummy_most_frequent", "multinomial_nb_numpy", "logistic_regression", "linear_svc")


# ---------------------------------------------------------------------------
# Tai du lieu
# ---------------------------------------------------------------------------
def load_official_frames(
    raw_data_path: str | Path,
    provenance_path: str | Path,
    splits: Iterable[str] = ("train", "validation", "test"),
    check_counts: bool = True,
) -> dict[str, pd.DataFrame]:
    """Doc cac split chinh thuc da luu bang datasets.save_to_disk (hoac tai tu Hugging Face)."""
    from datasets import load_dataset, load_from_disk

    requested = tuple(splits)
    raw_path = Path(raw_data_path)
    if raw_path.exists():
        provenance = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
        if provenance.get("revision") != DATASET_REVISION:
            raise ValueError("Revision du lieu cuc bo khong khop revision du an")
        dataset = load_from_disk(str(raw_path))
        objects = {name: dataset[name] for name in requested}
    else:
        loaded = load_dataset(DATASET_ID, revision=DATASET_REVISION, split=list(requested))
        objects = dict(zip(requested, loaded))

    frames = {}
    for name in requested:
        frame = objects[name].to_pandas()
        validate_schema(frame, TEXT_COLUMN, LABEL_COLUMN)
        if check_counts and len(frame) != EXPECTED_ROWS[name]:
            raise ValueError(f"So dong bat ngo o {name}: {len(frame)}")
        if set(frame[LABEL_COLUMN].unique()) != set(LABEL_IDS):
            raise ValueError(f"Ma nhan bat ngo o {name}")
        frames[name] = frame.reset_index(drop=True)
    return frames


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _save(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Ma tran theo fold (fit TF-IDF rieng trong moi fold, dung chung cho nhieu model)
# ---------------------------------------------------------------------------
@dataclass
class FoldData:
    fold: int
    x_train: Any
    y_train: np.ndarray
    x_valid: Any
    y_valid: np.ndarray
    groups_crossing: int


def build_fold_matrices(texts, y, groups, splitter, feature_mode: str) -> list[FoldData]:
    texts = np.asarray(list(texts), dtype=object)
    y = np.asarray(y)
    groups = np.asarray(groups)
    use_groups = type(splitter).__name__ == "StratifiedGroupKFold"
    folds = []
    for index, (tr, va) in enumerate(
        splitter.split(texts, y, groups=groups if use_groups else None), start=1
    ):
        transformer = make_text_transformer(feature_mode)
        x_train = transformer.fit_transform(texts[tr])  # chi fit tren phan train cua fold
        x_valid = transformer.transform(texts[va])
        crossing = len(set(groups[tr]) & set(groups[va]))
        folds.append(FoldData(index, x_train, y[tr], x_valid, y[va], crossing))
    return folds


def evaluate_on_folds(folds: list[FoldData], estimator, **labels) -> list[dict]:
    rows = []
    for fold in folds:
        start = perf_counter()
        model = clone(estimator).fit(fold.x_train, fold.y_train)
        fit_seconds = perf_counter() - start
        row = {**labels, "fold": fold.fold, "duplicate_groups_crossing_fold": fold.groups_crossing,
               "fit_seconds": fit_seconds}
        row.update({f"train_{k}": v for k, v in
                    classification_metrics(fold.y_train, model.predict(fold.x_train)).items()})
        row.update({f"cv_{k}": v for k, v in
                    classification_metrics(fold.y_valid, model.predict(fold.x_valid)).items()})
        rows.append(row)
    return rows


def summarize(rows: list[dict], keys: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    metrics = ["cv_macro_f1", "cv_f1_clean", "cv_f1_offensive", "cv_f1_hate", "train_macro_f1", "fit_seconds"]
    summary = frame.groupby(keys, sort=False)[metrics].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns]
    return summary


def fit_and_score(estimator, feature_mode, x_fit, y_fit, x_eval, y_eval):
    pipeline = build_text_pipeline(clone(estimator), feature_mode)
    start = perf_counter()
    pipeline.fit(x_fit, y_fit)
    fit_seconds = perf_counter() - start
    fit_pred = pipeline.predict(x_fit)
    eval_pred = pipeline.predict(x_eval)
    return pipeline, fit_pred, eval_pred, fit_seconds


# ---------------------------------------------------------------------------
# Quy trinh chinh
# ---------------------------------------------------------------------------
def run_pipeline(
    frames: Mapping[str, pd.DataFrame],
    output_dir: str | Path,
    local_dir: str | Path,
    n_splits: int = 3,
    feature_modes: Iterable[str] = FEATURE_MODES,
    evaluate_test: bool = True,
    random_state: int = RANDOM_STATE,
    log=print,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    local = Path(local_dir)
    local.mkdir(parents=True, exist_ok=True)

    train, validation = frames["train"], frames["validation"]
    x_train = train[TEXT_COLUMN].tolist()
    y_train = train[LABEL_COLUMN].to_numpy()
    x_val = validation[TEXT_COLUMN].tolist()
    y_val = validation[LABEL_COLUMN].to_numpy()
    groups = duplicate_group_ids(x_train)
    schemes = make_cv_schemes(n_splits, random_state)
    base = make_estimators(random_state)
    manifest: dict[str, Any] = {
        "dataset": DATASET_ID, "revision": DATASET_REVISION, "random_state": random_state,
        "cv_folds": n_splits, "rows": {k: int(len(v)) for k, v in frames.items()},
        "train_duplicate_groups": duplicate_group_summary(x_train, y_train),
    }

    # ---- Giai doan 1: so sanh dac trung -----------------------------------
    log("[1/6] So sanh bieu dien dac trung")
    feature_rows, feature_val_rows = [], []
    fold_cache: dict[tuple[str, str], list[FoldData]] = {}
    for mode in feature_modes:
        for scheme_name, splitter in schemes.items():
            folds = build_fold_matrices(x_train, y_train, groups, splitter, mode)
            fold_cache[(mode, scheme_name)] = folds
            for name in FEATURE_STAGE_MODELS:
                feature_rows += evaluate_on_folds(folds, base[name], feature_mode=mode,
                                                  scheme=scheme_name, model=name)
        for name in FEATURE_STAGE_MODELS:
            _, _, pred, _ = fit_and_score(base[name], mode, x_train, y_train, x_val, y_val)
            feature_val_rows.append({"feature_mode": mode, "model": name,
                                     **{f"validation_{k}": v for k, v in
                                        classification_metrics(y_val, pred).items()}})
        log(f"    xong {mode}")
    feature_summary = summarize(feature_rows, ["feature_mode", "scheme", "model"])
    _save(pd.DataFrame(feature_rows), output / "stage1_feature_cv_folds.csv")
    _save(feature_summary, output / "stage1_feature_cv_summary.csv")
    _save(pd.DataFrame(feature_val_rows), output / "stage1_feature_validation.csv")

    grouped = feature_summary[feature_summary["scheme"] == "stratified_group"]
    best_by_mode = grouped.groupby("feature_mode")["cv_macro_f1_mean"].max()
    chosen_mode = str(best_by_mode.idxmax())
    manifest["chosen_feature_mode"] = chosen_mode
    manifest["feature_choice_rule"] = "grouped CV Macro F1 cao nhat tren Train (khong dung Validation)"
    log(f"    chon dac trung: {chosen_mode}")

    # Bo nho dem chi giu dac trung da chon de giam RAM
    fold_cache = {k: v for k, v in fold_cache.items() if k[0] == chosen_mode}
    if not fold_cache:
        for scheme_name, splitter in schemes.items():
            fold_cache[(chosen_mode, scheme_name)] = build_fold_matrices(
                x_train, y_train, groups, splitter, chosen_mode)

    # ---- Giai doan 2: tinh chinh sieu tham so -----------------------------
    log("[2/6] Tinh chinh sieu tham so (grouped CV)")
    tuning_rows = []
    grouped_folds = fold_cache[(chosen_mode, "stratified_group")]
    for family, grid in PARAM_GRIDS.items():
        (param, values), = grid.items()
        for value in values:
            estimator = clone(base[family]).set_params(**{param: value})
            tuning_rows += evaluate_on_folds(grouped_folds, estimator, model=family,
                                             param=param, value=value)
    tuning = summarize(tuning_rows, ["model", "param", "value"])
    _save(tuning, output / "stage2_tuning.csv")
    tuned = {name: clone(est) for name, est in base.items()}
    best_params = {}
    for family in PARAM_GRIDS:
        part = tuning[tuning["model"] == family]
        best = part.loc[part["cv_macro_f1_mean"].idxmax()]
        value = float(best["value"])
        tuned[family].set_params(**{best["param"]: value})
        best_params[family] = {best["param"]: value}
    # sklearn NB dung cung alpha voi ban NumPy de doi chieu
    tuned["multinomial_nb_sklearn"].set_params(alpha=best_params["multinomial_nb_numpy"]["alpha"])
    best_params["multinomial_nb_sklearn"] = dict(best_params["multinomial_nb_numpy"])
    manifest["tuned_parameters"] = best_params

    candidates = dict(tuned)
    # Phuong phap to hop: bo phieu da so giua 3 ho mo hinh khac nhau
    candidates["voting_lr_svc_nb"] = VotingClassifier(
        [("lr", clone(tuned["logistic_regression"])), ("svc", clone(tuned["linear_svc"])),
         ("nb", clone(tuned["multinomial_nb_numpy"]))], voting="hard")
    for family in THRESHOLD_FAMILIES:
        candidates[f"{family}+threshold"] = ThresholdAdjustedClassifier(
            clone(tuned[family]), inner_cv=3, random_state=random_state)

    # ---- Giai doan 3: so sanh mo hinh -------------------------------------
    log("[3/6] So sanh mo hinh: CV tren Train + Validation")
    model_rows, val_rows, val_confusion = [], [], []
    for name, estimator in candidates.items():
        for scheme_name in schemes:
            model_rows += evaluate_on_folds(fold_cache[(chosen_mode, scheme_name)], estimator,
                                            scheme=scheme_name, model=name)
        pipeline, fit_pred, pred, seconds = fit_and_score(estimator, chosen_mode,
                                                          x_train, y_train, x_val, y_val)
        row = {"model": name, "feature_mode": chosen_mode, "fit_seconds": seconds}
        row.update({f"train_{k}": v for k, v in classification_metrics(y_train, fit_pred).items()})
        row.update({f"validation_{k}": v for k, v in classification_metrics(y_val, pred).items()})
        if hasattr(pipeline.named_steps["classifier"], "offsets_"):
            row["threshold_offsets"] = json.dumps(
                np.round(pipeline.named_steps["classifier"].offsets_, 4).tolist())
        val_rows.append(row)
        val_confusion += confusion_matrix_rows(y_val, pred, name, "validation")
        log(f"    {name}: Validation Macro F1 = {row['validation_macro_f1']:.4f}")
    model_summary = summarize(model_rows, ["scheme", "model"])
    validation_table = pd.DataFrame(val_rows)
    _save(pd.DataFrame(model_rows), output / "stage3_model_cv_folds.csv")
    _save(model_summary, output / "stage3_model_cv_summary.csv")
    _save(validation_table, output / "stage3_model_validation.csv")
    _save(pd.DataFrame(val_confusion), output / "stage3_validation_confusion.csv")

    # ---- Giai doan 4: khoa cau hinh ---------------------------------------
    best_row = validation_table.loc[validation_table["validation_macro_f1"].idxmax()]
    selected_name = str(best_row["model"])
    selection = {
        "model": selected_name,
        "feature_mode": chosen_mode,
        "parameters": {k: v for k, v in candidates[selected_name].get_params(deep=False).items()
                       if k != "estimator"},
        "base_parameters": best_params.get(selected_name.replace("+threshold", "")),
        "selection_metric": "validation_macro_f1",
        "selection_value": float(best_row["validation_macro_f1"]),
        "locked_before_test": True,
    }
    write_json(output / "selection.json", selection)
    manifest["selection"] = selection
    log(f"[4/6] Khoa cau hinh: {selected_name} ({chosen_mode})")

    # ---- Phan tich bo sung tren Train/Validation (khong dung Test) ---------
    log("    ablation, duong cong hoc tap, do on dinh qua seed")
    family = selected_name.replace("+threshold", "")
    if family not in FEATURE_STAGE_MODELS:
        family = "linear_svc"
    ablation = build_ablation(feature_summary, pd.DataFrame(feature_val_rows), model_summary,
                              validation_table, family, chosen_mode, selected_name)
    _save(ablation, output / "stage4_ablation.csv")
    learning = learning_curve_rows(x_train, y_train, groups, schemes["stratified_group"],
                                   chosen_mode, candidates[selected_name], random_state)
    _save(learning, output / "stage4_learning_curve.csv")
    stability_rows = []
    for seed in (0, 1, 2, 3, 4):
        splitter = make_cv_schemes(n_splits, seed)["stratified_group"]
        folds = build_fold_matrices(x_train, y_train, groups, splitter, chosen_mode)
        for name in dict.fromkeys([selected_name, "linear_svc", "logistic_regression"]):
            stability_rows += evaluate_on_folds(folds, candidates[name], model=name, seed=seed)
    stability = pd.DataFrame(stability_rows)
    _save(stability, output / "stage4_stability_folds.csv")
    _save(stability.groupby("model", sort=False)["cv_macro_f1"].agg(["mean", "std", "min", "max", "count"])
          .reset_index(), output / "stage4_stability_summary.csv")

    result: dict[str, Any] = {"selection": selection, "manifest": manifest,
                              "chosen_feature_mode": chosen_mode}
    if not evaluate_test:
        manifest["test_evaluated"] = False
        write_json(output / "run_manifest.json", manifest)
        return result

    # ---- Giai doan 5: danh gia Test mot lan -------------------------------
    log("[5/6] Fit lai tren Train+Validation, danh gia Test")
    test = frames["test"]
    x_fit = x_train + x_val
    y_fit = np.concatenate([y_train, y_val])
    x_test = test[TEXT_COLUMN].tolist()
    y_test = test[LABEL_COLUMN].to_numpy()
    final_pipeline, _, test_pred, seconds = fit_and_score(
        candidates[selected_name], chosen_mode, x_fit, y_fit, x_test, y_test)

    all_groups = duplicate_group_ids(x_fit + x_test)
    fit_groups = set(all_groups[: len(x_fit)])
    test_groups = all_groups[len(x_fit):]
    unseen = np.asarray([g not in fit_groups for g in test_groups])
    test_rows = [
        {"evaluation": "official_test", "rows": int(len(y_test)),
         **classification_metrics(y_test, test_pred)},
        {"evaluation": "test_without_train_duplicates", "rows": int(unseen.sum()),
         **classification_metrics(y_test[unseen], test_pred[unseen])},
    ]
    _save(pd.DataFrame(test_rows), output / "stage5_test_metrics.csv")
    import joblib

    joblib.dump(final_pipeline, local / "final_model.joblib")  # dung cho scripts/demo.py
    confusion = confusion_matrix_rows(y_test, test_pred, selected_name, "official_test")
    confusion += confusion_matrix_rows(y_test[unseen], test_pred[unseen], selected_name,
                                       "test_without_train_duplicates")
    _save(pd.DataFrame(confusion), output / "stage5_test_confusion.csv")
    manifest["test_evaluated"] = True
    manifest["final_fit_rows"] = int(len(y_fit))
    log(f"    Test Macro F1 = {test_rows[0]['macro_f1']:.4f}")

    # ---- Giai doan 6: phan tich -------------------------------------------
    log("[6/6] Phan tich loi va dac trung")
    analysis = analyze_errors(x_fit, y_fit, x_test, y_test, test_pred, all_groups, len(x_fit))
    _save(analysis, output / "stage6_error_breakdown.csv")
    top = top_features(final_pipeline, n=25)
    if not top.empty:
        _save(top, local / "top_features_raw.csv")  # chi luu cuc bo
        _save(mask_top_features(top), output / "stage6_top_features_masked.csv")
    errors = test.assign(predicted=test_pred).loc[test_pred != y_test]
    _save(errors.assign(true_label=errors[LABEL_COLUMN].map(LABEL_NAMES),
                        predicted_label=errors["predicted"].map(LABEL_NAMES))
          [[TEXT_COLUMN, "true_label", "predicted_label"]],
          local / "test_errors_for_manual_review.csv")  # chi luu cuc bo
    write_json(output / "run_manifest.json", manifest)
    result.update({"test_metrics": pd.DataFrame(test_rows), "error_breakdown": analysis})
    return result


# ---------------------------------------------------------------------------
# Ablation, duong cong hoc tap
# ---------------------------------------------------------------------------
def build_ablation(feature_summary, feature_validation, model_summary, validation_table,
                   family: str, chosen_mode: str, selected_name: str | None = None) -> pd.DataFrame:
    """Them tung thay doi mot, cung split/CV/chi so, de do dong gop cua moi buoc."""
    def stage1(mode, model):
        if mode not in set(feature_summary["feature_mode"]):
            return None, None
        cv = feature_summary[(feature_summary["feature_mode"] == mode)
                             & (feature_summary["scheme"] == "stratified_group")
                             & (feature_summary["model"] == model)].iloc[0]
        val = feature_validation[(feature_validation["feature_mode"] == mode)
                                 & (feature_validation["model"] == model)].iloc[0]
        return cv, val

    def stage3(model):
        cv = model_summary[(model_summary["scheme"] == "stratified_group")
                           & (model_summary["model"] == model)].iloc[0]
        val = validation_table[validation_table["model"] == model].iloc[0]
        return cv, val

    steps = [("0. Baseline lớp đa số", *stage1("word_basic", "dummy_most_frequent")),
             (f"1. {family}, chuẩn hóa tối thiểu, n-gram từ", *stage1("word_basic", family)),
             ("2. + chuẩn hóa teencode/né kiểm duyệt", *stage1("word", family))]
    if chosen_mode in ("combined", "char"):
        steps.append((f"3. + n-gram ký tự ({chosen_mode})", *stage1(chosen_mode, family)))
    steps.append(("4. + tinh chỉnh siêu tham số", *stage3(family)))
    if f"{family}+threshold" in set(validation_table["model"]):
        steps.append(("5. + điều chỉnh ngưỡng", *stage3(f"{family}+threshold")))
    if selected_name and selected_name not in (family, f"{family}+threshold"):
        steps.append((f"6. Mô hình được chọn: {selected_name}", *stage3(selected_name)))
    rows = []
    previous = None
    for name, cv, val in steps:
        if cv is None:
            continue
        value = float(val["validation_macro_f1"])
        rows.append({"step": name,
                     "grouped_cv_macro_f1_mean": float(cv["cv_macro_f1_mean"]),
                     "grouped_cv_macro_f1_std": float(cv["cv_macro_f1_std"]),
                     "validation_macro_f1": value,
                     "validation_f1_offensive": float(val["validation_f1_offensive"]),
                     "validation_f1_hate": float(val["validation_f1_hate"]),
                     "delta_validation_vs_previous": None if previous is None else value - previous})
        previous = value
    return pd.DataFrame(rows)


def learning_curve_rows(texts, y, groups, splitter, feature_mode, estimator, random_state,
                        fractions=(0.1, 0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    """Train/CV Macro F1 khi tang dan luong du lieu huan luyen (TF-IDF fit lai moi lan)."""
    texts = np.asarray(list(texts), dtype=object)
    y = np.asarray(y)
    rows = []
    for fold, (tr, va) in enumerate(splitter.split(texts, y, groups=groups), start=1):
        for fraction in fractions:
            subset = tr if fraction >= 1 else train_test_split(
                tr, train_size=fraction, stratify=y[tr], random_state=random_state + fold)[0]
            pipeline = build_text_pipeline(clone(estimator), feature_mode).fit(texts[subset], y[subset])
            rows.append({"fold": fold, "fraction": fraction, "train_rows": int(len(subset)),
                         "train_macro_f1": classification_metrics(
                             y[subset], pipeline.predict(texts[subset]))["macro_f1"],
                         "cv_macro_f1": classification_metrics(
                             y[va], pipeline.predict(texts[va]))["macro_f1"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Phan tich
# ---------------------------------------------------------------------------
def analyze_errors(x_fit, y_fit, x_test, y_test, y_pred, all_groups, n_fit) -> pd.DataFrame:
    """Ty le loi theo nhom: do dai, trung voi Train (cung/khac nhan), cap nham lan."""
    from vihsd.preprocessing import normalize_text

    test_groups = all_groups[n_fit:]
    fit_labels: dict[int, set] = {}
    for g, label in zip(all_groups[:n_fit], y_fit):
        fit_labels.setdefault(int(g), set()).add(int(label))
    lengths = np.asarray([len(str(normalize_text(t)).split()) if isinstance(t, str) else 0
                          for t in x_test])
    bins = pd.cut(lengths, [-1, 5, 10, 20, 40, 10_000],
                  labels=["0-5 tu", "6-10 tu", "11-20 tu", "21-40 tu", ">40 tu"])
    overlap = []
    for g, label in zip(test_groups, y_test):
        seen = fit_labels.get(int(g))
        if seen is None:
            overlap.append("khong trung Train")
        elif seen == {int(label)}:
            overlap.append("trung Train, cung nhan")
        else:
            overlap.append("trung Train, khac nhan")
    frame = pd.DataFrame({"length": bins.astype(str), "overlap": overlap,
                          "true": y_test, "pred": y_pred})
    frame["error"] = frame["true"] != frame["pred"]
    rows = []
    for column, title in (("length", "do_dai"), ("overlap", "trung_lap")):
        for value, part in frame.groupby(column, sort=False):
            rows.append({"group_type": title, "group": value, "rows": len(part),
                         "error_rate": float(part["error"].mean())})
    for true_id in LABEL_IDS:
        part = frame[frame["true"] == true_id]
        for pred_id in LABEL_IDS:
            if pred_id != true_id:
                rows.append({"group_type": "nham_lan", "group":
                             f"{LABEL_NAMES[true_id]}->{LABEL_NAMES[pred_id]}",
                             "rows": int((part["pred"] == pred_id).sum()),
                             "error_rate": float((part["pred"] == pred_id).mean())})
    return pd.DataFrame(rows)


def _class_weights(classifier) -> np.ndarray | None:
    model = getattr(classifier, "estimator_", classifier)
    if hasattr(model, "coef_"):
        return np.asarray(model.coef_)
    if hasattr(model, "feature_log_prob_"):
        log_prob = np.asarray(model.feature_log_prob_)
        # Do noi bat cua tu voi lop c: log P(w|c) - trung binh log P(w|lop khac)
        return np.vstack([log_prob[k] - np.delete(log_prob, k, axis=0).mean(axis=0)
                          for k in range(log_prob.shape[0])])
    return None


def top_features(pipeline, n: int = 25) -> pd.DataFrame:
    weights = _class_weights(pipeline.named_steps["classifier"])
    if weights is None:
        return pd.DataFrame()
    names = feature_names(pipeline)
    rows = []
    for k, label_id in enumerate(LABEL_IDS):
        for rank, index in enumerate(np.argsort(weights[k])[::-1][:n], start=1):
            rows.append({"label": LABEL_NAMES[label_id], "rank": rank,
                         "feature": names[index], "weight": float(weights[k, index])})
    return pd.DataFrame(rows)


def mask_term(term: str) -> str:
    """Che bot ky tu giua cua moi tu: giu chu dau va cuoi."""
    prefix, _, body = term.partition(":")
    def mask_word(word: str) -> str:
        return word if len(word) <= 2 else word[0] + "*" * (len(word) - 2) + word[-1]
    return f"{prefix}:" + " ".join(mask_word(w) for w in body.split(" "))


def mask_top_features(top: pd.DataFrame) -> pd.DataFrame:
    masked = top.copy()
    harmful = masked["label"] != "CLEAN"
    masked.loc[harmful, "feature"] = masked.loc[harmful, "feature"].map(mask_term)
    return masked
