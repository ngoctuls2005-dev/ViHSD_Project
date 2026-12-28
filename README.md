# ViHSD – Phát hiện ngôn từ xúc phạm và thù ghét trong bình luận tiếng Việt

Dự án môn Học máy (HK1 2026–2027). Nhóm 15: **Hoàng Ngọc Tú**, **Lê Quang Tài**.

Bài toán: phân loại mỗi bình luận mạng xã hội tiếng Việt vào một trong ba lớp `CLEAN` (sạch), `OFFENSIVE` (xúc phạm), `HATE` (thù ghét), dùng bộ dữ liệu ViHSD của UIT. Chỉ số chính là **Macro F1**, vì dữ liệu lệch lớp mạnh (khoảng 83% CLEAN).

Báo cáo đầy đủ: [`docs/latex/BaoCao.pdf`](docs/latex/BaoCao.pdf) (mã nguồn LaTeX trong `docs/latex/`). Nhật ký công việc: [`docs/NhatKy.md`](docs/NhatKy.md). Bản Markdown [`docs/BaoCao.md`](docs/BaoCao.md) là bản cũ, giữ lại để đối chiếu.

## Kết quả

Mô hình cuối: Linear SVM trên TF-IDF n-gram từ và ký tự, có trọng số lớp và điều chỉnh ngưỡng. Kết quả trên Test chính thức (6.680 bình luận):

| | Precision | Recall | F1 |
|---|---:|---:|---:|
| `CLEAN` | 0,951 | 0,912 | 0,931 |
| `OFFENSIVE` | 0,436 | 0,480 | 0,457 |
| `HATE` | 0,527 | 0,669 | 0,589 |
| **Macro** | 0,638 | 0,687 | **0,659** |

Accuracy 0,858. Mô hình luôn đoán lớp đa số chỉ đạt Macro F1 khoảng 0,30. `OFFENSIVE` là lớp khó nhất, nên mô hình phù hợp để xếp thứ tự ưu tiên cho người kiểm duyệt, chưa phù hợp để tự động xóa bình luận.

![Ma trận nhầm lẫn trên Test](reports/results/figures/confusion_test.png)

## Cấu trúc

```
src/vihsd/
  data.py, eda.py, quality.py   khảo sát và kiểm tra chất lượng dữ liệu
  preprocessing.py              chuẩn hóa Unicode, teencode, từ cố ý viết sai
  preparation.py                tách từ tiếng Việt (PyVi), TF-IDF fit trên Train
  models.py                     Pipeline TF-IDF; Naive Bayes NumPy; điều chỉnh ngưỡng
  model_evaluation.py           Macro F1, ma trận nhầm lẫn, nhóm văn bản trùng
  experiment.py                 quy trình: đặc trưng → tinh chỉnh → so sánh → khóa → ablation/đường cong học tập → Test → phân tích
  plots.py                      biểu đồ kết quả
scripts/
  run_real_dataset_analysis.py  EDA và kiểm tra chất lượng trên dữ liệu thật
  run_experiments.py            huấn luyện, đánh giá và vẽ biểu đồ
  demo.py                       phân loại bình luận nhập từ bàn phím bằng mô hình cuối
  audit_quality.py              thống kê lỗi chất lượng và trùng lặp cho các split dạng CSV
  tinh_kappa.py                 tính Cohen's kappa cho hai mẫu kiểm tra phân loại lỗi
  doi_chieu_ly_thuyet.py        đo lề SVM theo C, lỗi chung khi bỏ phiếu, đóng góp của trọng số lớp; kiểm định t
notebooks/
  exam1_practice.ipynb          thực hành khảo sát dữ liệu
  thuc_hanh_mo_hinh.ipynb       thực hành mô hình (chỉ Train/Validation)
tests/                          kiểm thử đơn vị và tích hợp
reports/results/                kết quả tổng hợp (CSV, JSON, hình)
docs/latex/                     báo cáo LaTeX và bản PDF
```

## Cài đặt

Yêu cầu Python 3.10 trở lên. Trên Windows PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install -r requirements-data.txt -r requirements-dev.txt
```

## Dữ liệu

Nguồn: [`uitnlp/vihsd`](https://huggingface.co/datasets/uitnlp/vihsd), revision `88e81b36ca376867640dad9df295e0f7d499ab80`. Cần đăng nhập Hugging Face (`hf auth login`) và chấp thuận điều kiện truy cập. Tác giả cho phép dùng dữ liệu cho mục đích nghiên cứu, nên dữ liệu gốc và bình luận thật **không** được đưa lên Git: `data/raw/` và `artifacts/` nằm trong `.gitignore`.

Lần chạy đầu, `scripts/run_real_dataset_analysis.py` tải dữ liệu về `data/raw/uitnlp_vihsd/`.

## Chạy lại toàn bộ

```powershell
python scripts/run_real_dataset_analysis.py   # EDA, bảng chất lượng, hình phân bố
python scripts/run_experiments.py             # mô hình: khoảng 15–30 phút tùy máy
python scripts/demo.py                        # demo: gõ bình luận, xem nhãn dự đoán
python scripts/doi_chieu_ly_thuyet.py         # lề SVM, bỏ phiếu, trọng số lớp, kiểm định t (khoảng 3 phút)
python -m pytest -q tests                     # kiểm thử đơn vị
$env:VIHSD_RUN_INTEGRATION = "1"; python -m pytest -q tests   # thêm kiểm thử trên dữ liệu thật
```

`run_experiments.py --skip-test` chỉ chạy Train/CV/Validation và không đọc Test.

## Nguyên tắc đánh giá

- Giữ nguyên ba split chính thức: Train 24.048, Validation 2.672, Test 6.680 dòng.
- Chuẩn hóa và TF-IDF nằm trong Pipeline; TF-IDF được fit lại trong phần train của từng fold.
- Báo cáo cả `StratifiedKFold` và `StratifiedGroupKFold`. Cách thứ hai gom các bình luận trùng nội dung vào cùng fold, vì ViHSD có văn bản trùng.
- Chọn đặc trưng và siêu tham số bằng CV trên Train. Chọn mô hình bằng Validation và khóa cấu hình trước khi chấm Test.
- Trong mỗi lượt chạy, Test chỉ được chấm ở bước cuối, sau khi đã khóa cấu hình. Cả dự án có ba lượt chấm Test: 0,602 (10/11), 0,661 và 0,659 (27/11). Từ điển chuẩn hóa của lượt cuối được mở rộng sau khi đọc lỗi trên Test, nên điểm 0,659 không độc lập hoàn toàn với Test.
- Các bảng có văn bản (lỗi dự đoán để đọc tay, đặc trưng chưa che) chỉ lưu trong `artifacts/local_only/`.
