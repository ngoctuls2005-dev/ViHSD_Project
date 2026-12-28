"""Doi chieu cong thuc ly thuyet voi mo hinh da huan luyen (Chuong 1 va Chuong 3).

1. SVM le mem: chuan ||w_c||, do rong le 2/||w_c|| va ty le mau co bien noi long
   xi > 0 (trong le hoac sai) va xi > 1 (sai phia) theo C.
2. Bo phieu da so: do chinh xac neu cac thanh vien sai doc lap so voi do chinh
   xac do duoc, va muc trung lap loi giua tung cap thanh vien.
3. Trong so lop va dieu chinh nguong: bat/tat rieng tung thanh phan cua Linear SVC
   tren cac fold cua buoc kiem tra on dinh (nhieu seed) va tren Validation.
4. Kiem dinh t bat cap co hieu chinh phuong sai (Nadeau va Bengio, 2003) cho cac
   hieu so Macro F1 theo fold.

Chi dung Train va Validation; khong doc Test.

    python scripts/doi_chieu_ly_thuyet.py
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations, product
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.base import clone  # noqa: E402

from vihsd.experiment import (  # noqa: E402
    LABEL_COLUMN, TEXT_COLUMN, build_fold_matrices, evaluate_on_folds, load_official_frames,
)
from vihsd.model_evaluation import (  # noqa: E402
    classification_metrics, duplicate_group_ids, make_cv_schemes,
)
from vihsd.models import (  # noqa: E402
    LABEL_NAMES, PARAM_GRIDS, ThresholdAdjustedClassifier, make_estimators, make_text_transformer,
)

N_SPLITS = 3
# Bon bien the: (trong so lop, dieu chinh nguong) -> ten
WEIGHT_VARIANTS = {
    (False, False): "khong_trong_so",
    (True, False): "trong_so",
    (False, True): "nguong",
    (True, True): "trong_so+nguong",
}
WEIGHT_METRICS = ("macro_f1", "f1_clean", "f1_offensive", "f1_hate", "recall_offensive", "precision_offensive")


def margin_table(x, y, c_values) -> pd.DataFrame:
    """Do rong le va ty le mau vi pham le cua tung bo phan loai mot-chong-con-lai."""
    y = np.asarray(y)
    rows = []
    for c_value in c_values:
        model = clone(make_estimators()["linear_svc"]).set_params(C=c_value).fit(x, y)
        scores = model.decision_function(x)
        for k, label in enumerate(model.classes_):
            sign = np.where(y == label, 1.0, -1.0)
            slack = np.maximum(0.0, 1.0 - sign * scores[:, k])
            norm = float(np.linalg.norm(model.coef_[k]))
            rows.append({"C": c_value, "label": LABEL_NAMES[int(label)], "norm_w": norm, "margin_width": 2.0 / norm,
                         "share_slack_gt_0": float(np.mean(slack > 0)),
                         "share_slack_gt_1": float(np.mean(slack > 1))})
    return pd.DataFrame(rows)


def majority_accuracy_if_independent(accuracies) -> float:
    """P(qua nua so thanh vien dung) khi cac thanh vien dung/sai doc lap."""
    total = 0.0
    for outcome in product((0, 1), repeat=len(accuracies)):
        if sum(outcome) > len(accuracies) / 2:
            total += float(np.prod([p if hit else 1 - p for p, hit in zip(accuracies, outcome)]))
    return total


def voting_table(x, y, x_eval, y_eval, best_params) -> pd.DataFrame:
    """Do chinh xac tung thanh vien, cua bo phieu, va muc trung lap loi tung cap."""
    y_eval = np.asarray(y_eval)
    predictions, correct, rows = {}, {}, []
    for name, params in best_params.items():
        model = clone(make_estimators()[name]).set_params(**params).fit(x, y)
        predictions[name] = model.predict(x_eval)
        correct[name] = predictions[name] == y_eval
        rows.append({"kind": "thanh_vien", "name": name, "accuracy": float(correct[name].mean()),
                     "macro_f1": classification_metrics(y_eval, predictions[name])["macro_f1"]})
    votes = np.stack(list(predictions.values()))
    # Hoa phieu: lay nhan nho nhat, giong VotingClassifier(voting="hard")
    majority = np.array([np.bincount(column).argmax() for column in votes.T])
    rows.append({"kind": "bo_phieu", "name": "do_duoc", "accuracy": float(np.mean(majority == y_eval)),
                 "macro_f1": classification_metrics(y_eval, majority)["macro_f1"]})
    rows.append({"kind": "bo_phieu", "name": "neu_doc_lap",
                 "accuracy": majority_accuracy_if_independent([c.mean() for c in correct.values()])})
    for first, second in combinations(correct, 2):
        rows.append({"kind": "cung_sai", "name": f"{first} & {second}",
                     "both_wrong": float(np.mean(~correct[first] & ~correct[second])),
                     "both_wrong_if_independent":
                         float((~correct[first]).mean() * (~correct[second]).mean())})
    return pd.DataFrame(rows)


def svc_variant(c_value: float, weighted: bool, threshold: bool):
    """Linear SVC voi trong so lop va/hoac dieu chinh nguong duoc bat, tat rieng."""
    model = clone(make_estimators()["linear_svc"]).set_params(
        C=c_value, class_weight="balanced" if weighted else None)
    return ThresholdAdjustedClassifier(model) if threshold else model


def class_weight_folds(texts, y, c_value, stability) -> pd.DataFrame:
    """Diem theo seed va fold cua bon bien the.

    Hai bien the co trong so da duoc do o buoc on dinh (stage4_stability_folds.csv);
    o day chi huan luyen them hai bien the khong trong so tren dung cac fold do.
    """
    columns = [f"cv_{name}" for name in WEIGHT_METRICS]
    known = {"linear_svc": WEIGHT_VARIANTS[True, False], "linear_svc+threshold": WEIGHT_VARIANTS[True, True]}
    done = stability[stability["model"].isin(known)]
    parts = [done.assign(variant=done["model"].map(known))]
    groups = duplicate_group_ids(texts)
    for seed in sorted(int(value) for value in done["seed"].unique()):
        folds = build_fold_matrices(texts, y, groups, make_cv_schemes(N_SPLITS, seed)["stratified_group"],
                                    "combined")
        for threshold in (False, True):
            name = WEIGHT_VARIANTS[False, threshold]
            parts.append(pd.DataFrame(evaluate_on_folds(
                folds, svc_variant(c_value, False, threshold), variant=name, seed=seed)))
    table = pd.concat(parts, ignore_index=True)[["variant", "seed", "fold", *columns]]
    order = {name: index for index, name in enumerate(WEIGHT_VARIANTS.values())}
    return table.sort_values(["variant", "seed", "fold"],
                             key=lambda c: c.map(order) if c.name == "variant" else c, ignore_index=True)


def class_weight_summary(folds, x, y, x_eval, y_eval, c_value) -> pd.DataFrame:
    """Trung binh, do lech chuan tren cac fold va diem Validation cua bon bien the."""
    rows = []
    for (weighted, threshold), name in WEIGHT_VARIANTS.items():
        part = folds[folds["variant"] == name]
        row = {"variant": name, "class_weight": weighted, "threshold": threshold, "n_folds": len(part)}
        for metric in WEIGHT_METRICS:
            row[f"cv_{metric}_mean"] = part[f"cv_{metric}"].mean()
            row[f"cv_{metric}_std"] = part[f"cv_{metric}"].std()
        model = svc_variant(c_value, weighted, threshold).fit(x, y)
        scores = classification_metrics(y_eval, model.predict(x_eval))
        row.update({f"validation_{metric}": scores[metric] for metric in WEIGHT_METRICS})
        rows.append(row)
    return pd.DataFrame(rows)


def corrected_paired_ttest(first, second, test_train_ratio: float) -> dict:
    """Kiem dinh t bat cap, phuong sai hieu chinh cho cac tap huan luyen chong lan nhau.

    t = d_tb / sqrt((1/n + n_test/n_train) * s_d^2), n - 1 bac tu do (Nadeau va Bengio, 2003).
    """
    diff = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    n = len(diff)
    t_value = float(diff.mean() / np.sqrt((1 / n + test_train_ratio) * diff.var(ddof=1)))
    return {"n": n, "mean_diff": float(diff.mean()), "wins": int((diff > 0).sum()), "t": t_value,
            "p_value": float(2 * stats.t.sf(abs(t_value), n - 1))}


def paired_tests(stability, weight_folds) -> pd.DataFrame:
    """Cac cap so sanh dung trong bao cao; moi fold danh gia bang 1/(k-1) phan huan luyen."""
    models = stability.pivot(index=["seed", "fold"], columns="model", values="cv_macro_f1")
    variants = weight_folds.pivot(index=["seed", "fold"], columns="variant", values="cv_macro_f1")
    pairs = [(models, "linear_svc+threshold", other) for other in models if other != "linear_svc+threshold"]
    pairs += [(variants, "trong_so", "khong_trong_so"), (variants, "nguong", "khong_trong_so"),
              (variants, "nguong", "trong_so"), (variants, "trong_so+nguong", "nguong")]
    return pd.DataFrame([{"first": a, "second": b,
                          **corrected_paired_ttest(table[a], table[b], 1 / (N_SPLITS - 1))}
                         for table, a, b in pairs])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-data", type=Path, default=PROJECT_ROOT / "data" / "raw" / "uitnlp_vihsd")
    parser.add_argument("--provenance", type=Path,
                        default=PROJECT_ROOT / "data" / "raw" / "uitnlp_vihsd_provenance.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "results")
    args = parser.parse_args(argv)

    frames = load_official_frames(args.raw_data, args.provenance, splits=("train", "validation"))
    y_train = frames["train"][LABEL_COLUMN].to_numpy()
    y_val = frames["validation"][LABEL_COLUMN].to_numpy()
    transformer = make_text_transformer("combined")
    x_train = transformer.fit_transform(frames["train"][TEXT_COLUMN].tolist())
    x_val = transformer.transform(frames["validation"][TEXT_COLUMN].tolist())

    # Tham so da chon bang grouped CV (stage2_tuning.csv)
    tuning = pd.read_csv(args.output_dir / "stage2_tuning.csv")
    best_params = {}
    for name in ("logistic_regression", "linear_svc", "multinomial_nb_numpy"):
        part = tuning[tuning["model"] == name]
        best = part.loc[part["cv_macro_f1_mean"].idxmax()]
        best_params[name] = {best["param"]: float(best["value"])}

    margins = margin_table(x_train, y_train, PARAM_GRIDS["linear_svc"]["C"])
    voting = voting_table(x_train, y_train, x_val, y_val, best_params)
    margins.to_csv(args.output_dir / "stage8_svm_margin.csv", index=False, encoding="utf-8-sig")
    voting.to_csv(args.output_dir / "stage8_voting_errors.csv", index=False, encoding="utf-8-sig")

    c_value = best_params["linear_svc"]["C"]
    stability = pd.read_csv(args.output_dir / "stage4_stability_folds.csv")
    weight_folds = class_weight_folds(frames["train"][TEXT_COLUMN].tolist(), y_train, c_value, stability)
    weights = class_weight_summary(weight_folds, x_train, y_train, x_val, y_val, c_value)
    tests = paired_tests(stability, weight_folds)
    weight_folds.to_csv(args.output_dir / "stage8_class_weight_folds.csv", index=False, encoding="utf-8-sig")
    weights.to_csv(args.output_dir / "stage8_class_weight_summary.csv", index=False, encoding="utf-8-sig")
    tests.to_csv(args.output_dir / "stage8_paired_tests.csv", index=False, encoding="utf-8-sig")
    for table in (margins, voting, weights, tests):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
