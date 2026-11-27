# Nhiệm vụ của Lê Quang Tài (hoàn thiện trước buổi bảo vệ)

Phần việc của Tài theo phân công: pipeline tiền xử lý, TF-IDF, Logistic Regression/Linear SVM, cross-validation, script thực nghiệm. Hiện chưa có commit nào từ tài khoản riêng của Tài. Theo mục V.4 của bộ tiêu chí, thiếu minh chứng thì các tiêu chí [N] của Tài tối đa chỉ được 0,5.

Các việc dưới đây phải do **chính Tài** thực hiện và commit từ **tài khoản GitHub của Tài**.

## 0. Chuẩn bị (khoảng 10 phút)

1. Tú vào GitHub → repo `ViHSD_Project` → Settings → Collaborators → mời tài khoản của Tài.
2. Trên máy của Tài:
   ```powershell
   git clone https://github.com/ngoctuls2005-dev/ViHSD_Project.git
   cd ViHSD_Project
   git config user.name "Lê Quang Tài"
   git config user.email "<email GitHub của Tài>"
   python -m pip install -e . ; python -m pip install -r requirements-dev.txt
   ```
3. Chép thư mục `data/raw/` từ máy Tú sang máy Tài, hoặc chạy `python scripts/run_real_dataset_analysis.py` để tải (cần tài khoản Hugging Face đã được cấp quyền).

## 1. Cải tiến tiền xử lý từ kết quả phân tích lỗi (khoảng 1–2 giờ)

Mục 8.4 của báo cáo cho thấy 90 lỗi Test (9,8%) do các biến thể chưa được chuẩn hóa. Đây là phần thuộc trách nhiệm của Tài.

1. Mở `src/vihsd/preprocessing.py`. Xem xét bổ sung vào `TEENCODE` các biến thể đã gặp khi đọc lỗi:
   - Viết tắt: `clg`, `cl`, `vđ`, `vcđ`, `dell`, `del`, `đíu`, `md`, `ml`.
   - Biến thể của từ tục: `mọe`, `mie`, `loz`, `lìn`, `đuỹ`, `trym`, `đuma`, `duma`, `chetme`.
   - Mã chỉ nhóm người: `3/`, `ba gà`.

   Mỗi mục phải tự quyết định có nên gộp hay không. Ví dụ `lol` vừa là tiếng Anh "cười to" vừa là biến thể từ tục, nên Tài cần giải thích lựa chọn của mình.
2. (Tùy chọn) Thêm biểu diễn n-gram ký tự trên văn bản **đã bỏ dấu**, để bắt các câu viết không dấu.
3. Viết kiểm thử cho các quy tắc mới trong `tests/test_quality_preprocessing.py`, rồi chạy `python -m pytest -q tests`.
4. Chạy lại `python scripts/run_experiments.py`. So sánh Macro F1 của grouped CV, Validation và Test với kết quả cũ (0,652 / 0,662 / 0,661).
5. Thêm một dòng vào bảng ablation (mục 7.4) và cập nhật mục 8.4, **kể cả khi kết quả không tăng** (bộ tiêu chí BKT3 chấm theo phương pháp, không theo độ lớn của chỉ số).
6. Commit:
   ```powershell
   git add -A
   git commit -m "Mo rong chuan hoa bien the ne kiem duyet theo ket qua phan tich loi"
   git push
   ```

## 2. Kiểm tra độc lập kết quả phân loại lỗi (khoảng 1 giờ)

Hiện việc phân loại lỗi mới chỉ được kiểm tra bởi cùng một người gán nhãn.

1. Mở `artifacts/local_only/error_annotation.csv` (chỉ có trên máy Tú; chép sang máy Tài, **không commit**).
2. Lấy các `id` trong `reports/results/stage7_error_sample_check.csv`. **Che cột `category`** rồi tự gán một trong 8 loại (M, C, N, T, A, V, B, K) cho từng dòng, theo định nghĩa ở mục 8.4.
3. Tính Cohen's kappa giữa nhãn của Tài và cột `first_pass`, ví dụ bằng `sklearn.metrics.cohen_kappa_score`.
4. Ghi kappa và các trường hợp bất đồng đáng chú ý vào mục 8.4, rồi commit.

## 3. Thực hành cá nhân (khoảng 30 phút, ghi vào `docs/NhatKy.md`)

Trên `notebooks/thuc_hanh_mo_hinh.ipynb`:
- Mục 2: đổi `C` của Linear SVC, so sánh `train_macro_f1_mean` với `cv_macro_f1_mean`.
- Mục 4: mở rộng `C_VALUES` tới 10 và vẽ lại đường cong kiểm định.
- Ghi ngày, thao tác, kết quả và nhận xét vào bảng "Thực hành cá nhân" trong `docs/NhatKy.md`, rồi commit.

## 4. Chuẩn bị vấn đáp phần của mình

Tài cần tự trả lời được, không đọc tài liệu:
- Vì sao TF-IDF phải được `fit` trong từng fold? Nếu `fit` trên toàn bộ Train trước khi chia fold thì sai ở đâu?
- `StratifiedGroupKFold` khác `StratifiedKFold` thế nào? Vì sao grouped CV thấp hơn khoảng 0,01?
- Vai trò của `C` trong Logistic Regression và Linear SVM. Vì sao `C = 0,3` tốt hơn `C = 1`?
- `class_weight="balanced"` tính trọng số thế nào? Nó tác động lên lớp OFFENSIVE ra sao?
- Điều chỉnh ngưỡng được học từ đâu? Vì sao không học từ Validation?
- Vì sao n-gram ký tự giúp Naive Bayes nhiều hơn giúp Linear SVC?
- Giải thích được cả phần của Tú: Multinomial NB và làm trơn α, vì sao α = 1 làm NB sập về baseline.
