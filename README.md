# ViHSD – Phát hiện ngôn từ xúc phạm và thù ghét trong bình luận tiếng Việt

Dự án môn Học máy (HK1 2026–2027). Nhóm: **Hoàng Ngọc Tú**, **Lê Quang Tài**.

Bài toán: phân loại mỗi bình luận mạng xã hội tiếng Việt vào một trong ba lớp `CLEAN` (sạch), `OFFENSIVE` (xúc phạm), `HATE` (thù ghét), dùng bộ dữ liệu ViHSD của UIT. Chỉ số chính là **Macro F1**, vì dữ liệu lệch lớp mạnh (khoảng 83% CLEAN).

Báo cáo đầy đủ: [`docs/BaoCao.md`](docs/BaoCao.md). Nhật ký công việc: [`docs/NhatKy.md`](docs/NhatKy.md).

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
notebooks/
  exam1_practice.ipynb          thực hành khảo sát dữ liệu
  thuc_hanh_mo_hinh.ipynb       thực hành mô hình (chỉ Train/Validation)
tests/                          kiểm thử đơn vị và tích hợp
reports/results/                kết quả tổng hợp (CSV, JSON, hình)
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
python -m pytest -q tests                     # kiểm thử đơn vị
$env:VIHSD_RUN_INTEGRATION = "1"; python -m pytest -q tests   # thêm kiểm thử trên dữ liệu thật
```

`run_experiments.py --skip-test` chỉ chạy Train/CV/Validation và không đọc Test.

## Nguyên tắc đánh giá

- Giữ nguyên ba split chính thức: Train 24.048, Validation 2.672, Test 6.680 dòng.
- Chuẩn hóa và TF-IDF nằm trong Pipeline; TF-IDF được fit lại trong phần train của từng fold.
- Báo cáo cả `StratifiedKFold` và `StratifiedGroupKFold`. Cách thứ hai gom các bình luận trùng nội dung vào cùng fold, vì ViHSD có văn bản trùng.
- Chọn đặc trưng và siêu tham số bằng CV trên Train. Chọn mô hình bằng Validation và khóa cấu hình trước khi chạm vào Test.
- Test chỉ được chấm một lần, sau khi đã khóa cấu hình.
- Các bảng có văn bản (lỗi dự đoán để đọc tay, đặc trưng chưa che) chỉ lưu trong `artifacts/local_only/`.
