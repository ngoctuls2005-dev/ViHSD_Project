"""Doi chieu cong thuc ly thuyet voi mo hinh da huan luyen (Chuong 1 va Chuong 3).

1. SVM le mem: chuan ||w_c||, do rong le 2/||w_c|| va ty le mau co bien noi long
   xi > 0 (trong le hoac sai) va xi > 1 (sai phia) theo C.
2. Bo phieu da so: do chinh xac neu cac thanh vien sai doc lap so voi do chinh
   xac do duoc, va muc trung lap loi giua tung cap thanh vien.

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
from sklearn.base import clone  # noqa: E402

from vihsd.experiment import LABEL_COLUMN, TEXT_COLUMN, load_official_frames  # noqa: E402
from vihsd.model_evaluation import classification_metrics  # noqa: E402
from vihsd.models import LABEL_NAMES, PARAM_GRIDS, make_estimators, make_text_transformer  # noqa: E402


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
    print(margins.to_string(index=False))
    print(voting.to_string(index=False))


if __name__ == "__main__":
    main()
