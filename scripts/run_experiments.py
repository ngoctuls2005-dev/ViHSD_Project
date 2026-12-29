"""Chay toan bo thuc nghiem ViHSD va ve bieu do.

Vi du (Windows PowerShell, tai thu muc goc du an):
    python scripts/run_experiments.py              # day du, ket thuc bang Test
    python scripts/run_experiments.py --skip-test  # chi Train/CV/Validation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd  # noqa: E402

from vihsd.experiment import load_official_frames, run_pipeline  # noqa: E402
from vihsd.models import FEATURE_MODES  # noqa: E402
from vihsd import plots  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-data", type=Path, default=PROJECT_ROOT / "data" / "raw" / "uitnlp_vihsd")
    parser.add_argument("--provenance", type=Path,
                        default=PROJECT_ROOT / "data" / "raw" / "uitnlp_vihsd_provenance.json")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "results")
    parser.add_argument("--local-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "local_only",
                        help="Noi luu bang co van ban (bi Git bo qua).")
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--features", nargs="+", choices=FEATURE_MODES, default=list(FEATURE_MODES))
    parser.add_argument("--skip-test", action="store_true", help="Khong doc va khong danh gia Test.")
    return parser.parse_args(argv)


def make_figures(output: Path, test_evaluated: bool) -> None:
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    feature_summary = pd.read_csv(output / "stage1_feature_cv_summary.csv")
    plots.plot_feature_comparison(feature_summary, figures / "feature_comparison.png")
    model_summary = pd.read_csv(output / "stage3_model_cv_summary.csv")
    validation = pd.read_csv(output / "stage3_model_validation.csv")
    plots.plot_model_comparison(model_summary, validation, figures / "model_comparison.png")
    selection = pd.read_json(output / "selection.json", typ="series")

    # "Truoc": cau hinh ban dau (chuan hoa toi thieu + n-gram tu, tham so mac dinh)
    stage1 = pd.read_csv(output / "stage1_feature_validation.csv")
    before = stage1[stage1["feature_mode"] == stage1["feature_mode"].iloc[0]].copy()
    before["model"] = before["model"] + " (ban đầu)"
    final = validation[validation["model"] == selection["model"]].copy()
    final["model"] = final["model"] + " (chọn)"
    table = pd.concat([before, final], ignore_index=True)
    plots.plot_before_after(table, [m for m in before["model"] if "dummy" not in m],
                            final["model"].iloc[0], figures / "before_after_validation.png")

    plots.plot_ablation(pd.read_csv(output / "stage4_ablation.csv"), figures / "ablation.png")
    plots.plot_learning_curve(pd.read_csv(output / "stage4_learning_curve.csv"),
                              figures / "learning_curve.png", selection["model"])
    plots.plot_stability(pd.read_csv(output / "stage4_stability_folds.csv"), figures / "stability.png")

    val_confusion = pd.read_csv(output / "stage3_validation_confusion.csv")
    val_confusion = val_confusion[val_confusion["model"] == selection["model"]]
    plots.plot_confusion(val_confusion, "validation", figures / "confusion_validation.png",
                         f"Tập kiểm định – {plots.display_name(selection['model'])}")
    if test_evaluated:
        test_confusion = pd.read_csv(output / "stage5_test_confusion.csv")
        plots.plot_confusion(test_confusion, "official_test", figures / "confusion_test.png",
                             f"Tập kiểm tra – {plots.display_name(selection['model'])}")


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = parse_args(argv)
    start = perf_counter()
    splits = ("train", "validation") if args.skip_test else ("train", "validation", "test")
    frames = load_official_frames(args.raw_data, args.provenance, splits=splits)
    print("Đã đọc:", {name: len(frame) for name, frame in frames.items()})

    def log(message: str) -> None:
        print(f"[{perf_counter() - start:7.1f}s] {message}", flush=True)

    result = run_pipeline(frames, args.output_dir, args.local_dir, n_splits=args.cv_folds,
                          feature_modes=args.features, evaluate_test=not args.skip_test, log=log)
    make_figures(args.output_dir, test_evaluated=not args.skip_test)
    print("\nCấu hình đã khóa:", result["selection"]["model"], "|", result["selection"]["feature_mode"],
          f"| Validation Macro F1 = {result['selection']['selection_value']:.4f}")
    if "test_metrics" in result:
        print(result["test_metrics"][["evaluation", "rows", "macro_f1", "accuracy",
                                      "f1_clean", "f1_offensive", "f1_hate"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nKết quả tổng hợp: {args.output_dir}")
    print(f"Bảng có văn bản (chỉ lưu cục bộ): {args.local_dir}")


if __name__ == "__main__":
    main()
