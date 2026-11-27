"""Tinh do dong thuan giua nhan cua Tai va nhan lan 1 tren 100 loi mau (muc 8.4).

Cach dung:
  1. Mo artifacts/local_only/sample_blind_for_tai.csv, dien cot `tai_label`
     bang mot trong 8 ma: M C N T A V B K (theo dinh nghia o muc 8.4 bao cao).
  2. Chay: python scripts/tinh_kappa.py            (mau 2, mac dinh)
          python scripts/tinh_kappa.py --sample 1 (mau 1)
Script ghi cot `tai_pass` vao reports/results/stage7_error_sample_check.csv
(chi chua id va ma loai, khong chua van ban).
"""

from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "1" if "--sample" in sys.argv and sys.argv[-1] == "1" else "2"
SUFFIX = "" if SAMPLE == "1" else "_v2"
BLIND = ROOT / "artifacts" / "local_only" / f"sample_blind_for_tai{SUFFIX}.csv"
CHECK = ROOT / "reports" / "results" / f"stage7_error_sample_check{SUFFIX}.csv"
CODES = set("MCNTAVBK")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    blind = pd.read_csv(BLIND, encoding="utf-8-sig")
    labels = blind["tai_label"].fillna("").astype(str).str.strip().str.upper()
    bad = blind.loc[~labels.isin(CODES), "id"].tolist()
    if bad:
        sys.exit(f"Con {len(bad)} dong chua dien hoac sai ma (id: {bad[:10]}...). Ma hop le: M C N T A V B K")

    check = pd.read_csv(CHECK, encoding="utf-8-sig")
    check["tai_pass"] = check["id"].map(dict(zip(blind["id"], labels)))
    check.to_csv(CHECK, index=False, encoding="utf-8-sig")

    same = int((check["first_pass"] == check["tai_pass"]).sum())
    kappa = cohen_kappa_score(check["first_pass"], check["tai_pass"])
    print(f"Mau {SAMPLE} | Lan 1 vs Tai: khop {same}/{len(check)}, Cohen's kappa = {kappa:.3f}")
    print("\nMa tran (hang = lan 1, cot = Tai):")
    print(pd.crosstab(check["first_pass"], check["tai_pass"]))
    diff = check[check["first_pass"] != check["tai_pass"]]
    print("\nCac dong bat dong:")
    print(diff[["id", "pair", "first_pass", "tai_pass"]].to_string(index=False))


if __name__ == "__main__":
    main()
