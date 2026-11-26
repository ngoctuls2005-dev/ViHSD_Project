"""Demo: phan loai binh luan nhap tu ban phim bang mo hinh cuoi da luu.

Can chay scripts/run_experiments.py truoc de tao artifacts/local_only/final_model.joblib.
    python scripts/demo.py                       # nhap tung cau, Enter trong de thoat
    python scripts/demo.py "cau 1" "cau 2"       # phan loai cac cau truyen vao
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from vihsd.models import LABEL_NAMES  # noqa: E402
from vihsd.preprocessing import normalize_text  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "artifacts" / "local_only" / "final_model.joblib"


def explain(pipeline, text: str) -> str:
    """In nhan du doan va diem quyet dinh cua tung lop."""
    classifier = pipeline.named_steps["classifier"]
    label = int(pipeline.predict([text])[0])
    scores = ""
    if hasattr(classifier, "decision_function"):
        features = pipeline[:-1].transform([text])
        values = np.asarray(classifier.decision_function(features))[0]
        scores = "  | diem: " + ", ".join(
            f"{LABEL_NAMES[int(c)]}={v:+.2f}" for c, v in zip(classifier.classes_, values))
    return f"{LABEL_NAMES[label]:<9}{scores}\n  sau chuan hoa: {normalize_text(text)}"


def main(argv: list[str]) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")
    if not MODEL_PATH.exists():
        sys.exit("Chua co mo hinh. Hay chay: python scripts/run_experiments.py")
    pipeline = joblib.load(MODEL_PATH)
    if argv:
        for text in argv:
            print(f"> {text}\n  {explain(pipeline, text)}")
        return
    print("Nhap binh luan (Enter trong de thoat):")
    while True:
        text = input("> ").strip()
        if not text:
            break
        print("  " + explain(pipeline, text))


if __name__ == "__main__":
    main(sys.argv[1:])
