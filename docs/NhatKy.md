# Nhật ký công việc – Dự án ViHSD

Ngày lấy từ lịch sử commit Git (giờ Việt Nam). Nhóm có dùng công cụ AI hỗ trợ (xem mục 12 báo cáo).

| Ngày | Mốc | Công việc | Người thực hiện | Minh chứng |
|---|---|---|---|---|
| 2026-10-23 | BKT1 | Khởi tạo dự án, kế hoạch; công cụ EDA, xác minh nguồn ViHSD | Hoàng Ngọc Tú | Commit Git |
| 2026-10-23 | BKT1 | Kiểm tra chất lượng, tiền xử lý văn bản; chuẩn bị split và TF-IDF; notebook thực hành | Hoàng Ngọc Tú | Commit Git |
| 2026-10-29 | BKT1 | Phân tích ViHSD thật; kiểm toán văn bản trùng giữa các split; hoàn thiện báo cáo BKT1 | Hoàng Ngọc Tú | Commit Git |
| 2026-10-29 | BKT1 | Phân công thành viên, hướng dẫn thực hành | Hoàng Ngọc Tú | Commit Git |
| 2026-10-29 | BKT1 | Thực hành cá nhân BKT1 (tự báo cáo) | Hoàng Ngọc Tú | Commit "ghi nhan tu bao cao hoan thanh thuc hanh" |
| 2026-10-29 | BKT1 | Thực hành cá nhân BKT1 (tự báo cáo) | Lê Quang Tài | Commit "ghi nhan bao cao thuc hanh cua tai" |
| 2026-11-10 | BKT2 | Mô hình tuần 6: Dummy, Naive Bayes NumPy, Logistic Regression, Linear SVM; CV stratified và grouped | Hoàng Ngọc Tú | Commit Git |
| 2026-11-10 | BKT2 | Tách quy trình Development và đánh giá Test cuối | Hoàng Ngọc Tú | Commit Git |
| 2026-11-11 | BKT2 | Thực hành cá nhân tuần 6 (tự báo cáo): Tú với NB `alpha`, baseline, confusion matrix; Tài với Pipeline, grouped CV, `C`/`class_weight` | Hoàng Ngọc Tú, Lê Quang Tài | Commit "record exam2 individual practice self-reports" |
| 2026-11-12 | BKT2 | Viết lại README | Hoàng Ngọc Tú | Commit trên GitHub |
| 2026-11-27 | BKT3 / Cuối kỳ | Làm lại tiền xử lý (teencode, từ né kiểm duyệt); thêm Complement/Bernoulli NB, n-gram ký tự, điều chỉnh ngưỡng, Voting; tìm kiếm lưới; ablation, đường cong học tập, độ ổn định 5 seed; đánh giá Test; demo; đọc và phân loại 923 lỗi Test; viết lại báo cáo | Hoàng Ngọc Tú (có AI hỗ trợ) | Commit Git |
| 2026-11-27 | BKT3 / Cuối kỳ | Mở rộng từ điển chuẩn hóa theo kết quả đọc lỗi (loại bỏ `bùi`, `đb`, `concard`, `mie`) và viết kiểm thử; chạy lại thực nghiệm; gán nhãn độc lập 100 lỗi mẫu 2 (khớp 83/100, kappa 0,801) | Lê Quang Tài | Commit ngày 2026-11-27 |

## Thực hành cá nhân

Mỗi thành viên ghi lại các lần tự thực hành trên notebook `notebooks/thuc_hanh_mo_hinh.ipynb`: ngày, thao tác (ví dụ đổi `ALPHA`, đổi `C_VALUES`), kết quả đọc được và giải thích.

| Ngày | Thành viên | Thao tác | Kết quả và nhận xét |
|---|---|---|---|
| 2026-11-27 | Hoàng Ngọc Tú | **Mục 1 & 3:** Đổi `ALPHA` của Multinomial NB từ 0,03 sang 1,0 và 0,01; kiểm tra ma trận nhầm lẫn Validation trước và sau khi chỉnh ngưỡng. | Với `ALPHA = 1.0`, Macro F1 sập từ 0,604 xuống 0,319 do làm trơn quá mức làm phẳng phân bố xác suất có điều kiện, mô hình bị lấn át bởi tiên nghiệm lớp đa số (CLEAN). Ở Mục 3, chỉnh ngưỡng giúp F1 OFFENSIVE tăng từ 0,425 lên 0,469 (recall OFF tăng từ 35% lên 47%), đánh đổi precision để hạn chế tối đa bỏ sót bình luận độc hại. |
| 2026-11-27 | Lê Quang Tài | **Mục 2 & 4:** Đổi `C` của Linear SVC ($C \in \{0.1, 0.3, 1.0\}$); mở rộng `C_VALUES` lên 3.0 và 10.0, vẽ lại đường cong kiểm định và so sánh `train_macro_f1_mean` với `cv_macro_f1_mean`. | - C = 0,1: Train 0,932; CV 0,645 ± 0,011 (hơi underfit).<br>- C = 0,3: Train 0,975; CV cao nhất, **0,649 ± 0,011**.<br>- C = 1,0: Train 0,984; CV giảm còn 0,641 ± 0,009.<br>- C = 3,0 và 10,0: Train dừng ở khoảng 0,985, CV chỉ còn 0,634 và 0,630 (với C = 10, thuật toán chưa hội tụ trong số vòng lặp tối đa; số liệu hai giá trị này đính chính ngày 2026-12-29 sau khi chạy lại trên đúng mã nguồn sáng 27/11).<br>C càng lớn thì mô hình càng cố khớp từng điểm trên Train, kể cả nhiễu, nên overfit; khoảng cách Train–CV tăng từ 0,33 (C = 0,3) lên 0,35 (C = 10). Vì vậy giữ C = 0,3. |
