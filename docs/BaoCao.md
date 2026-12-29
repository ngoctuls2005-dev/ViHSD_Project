# BÁO CÁO DỰ ÁN HỌC MÁY

> **Bản cũ.** Báo cáo chính thức là [`latex/BaoCao.pdf`](latex/BaoCao.pdf). Tệp này được giữ lại để đối chiếu; nếu nội dung hai bản khác nhau thì theo bản PDF.

## Phát hiện ngôn từ xúc phạm và thù ghét trong bình luận mạng xã hội tiếng Việt (ViHSD)

**Học phần:** Học máy – HK1 năm học 2026–2027
**Nhóm:** Hoàng Ngọc Tú, Lê Quang Tài
**Mã nguồn:** https://github.com/ngoctuls2005-dev/ViHSD_Project

Mọi số liệu trong báo cáo được sinh bằng hai lệnh `python scripts/run_real_dataset_analysis.py` và `python scripts/run_experiments.py` (cố định `random_state = 42`). Với cùng mã nguồn, hai lần chạy độc lập trên máy của nhóm cho kết quả trùng khớp đến 4 chữ số thập phân. Số liệu trong báo cáo là của lần chạy cuối ngày 27/11/2026, sau khi mở rộng từ điển (mục 7.8). Bảng gốc nằm trong `reports/results/` (kết quả mô hình) và `artifacts/real_vihsd/` (khảo sát dữ liệu, chỉ lưu cục bộ).

**Bảng đối chiếu tiêu chí – mục báo cáo**

| Mốc | Tiêu chí | Mục |
|---|---|---|
| BKT1 | 1–2 Bài toán, mục tiêu, chỉ số | 1 |
| BKT1 | 3–6 Dữ liệu, khảo sát, quan hệ đặc trưng – nhãn, chất lượng | 2 |
| BKT1 | 7–8 Xử lý chất lượng, chuẩn bị dữ liệu | 3 |
| BKT1 | 9 Chiến lược đánh giá | 4 |
| BKT2 | 1, 8 Lựa chọn và nguyên lý thuật toán | 5 |
| BKT2 | 2–6 Baseline, Pipeline, CV, chỉ số | 4, 6.1–6.3 |
| BKT2 | 7 Phân tích lỗi, quá khớp | 6.3, 8 |
| BKT3 | 1–2 Hạn chế và giải pháp | 7.1 |
| BKT3 | 3–6 Cải tiến, thuật toán khác, siêu tham số, ablation | 7.2–7.4, 7.8 |
| BKT3 | 7–8 Tổng quát hóa, trực quan hóa | 7.5–7.6, 6.4 |
| BKT2 | 7 Phân tích lỗi theo nguyên nhân (đọc thủ công) | 8.4 |
| Cuối kỳ | Tái lập, hạn chế, phân công, AI | 9–12 |

---

## 1. Phát biểu bài toán và mục tiêu

### 1.1 Bài toán học máy

| Thành phần | Mô tả cụ thể với dữ liệu ViHSD |
|---|---|
| Loại bài toán | Phân loại văn bản có giám sát, đa lớp (3 lớp, mỗi mẫu đúng một nhãn) |
| Đơn vị mẫu | Một bình luận Facebook/YouTube tiếng Việt |
| Đầu vào | Chuỗi `free_text`: văn bản thô có teencode, viết tắt, từ cố ý viết sai, emoji |
| Đặc trưng | TF-IDF của n-gram từ (sau tách từ PyVi) và n-gram ký tự, học từ Train |
| Đầu ra | `label_id`: 0 = `CLEAN`, 1 = `OFFENSIVE`, 2 = `HATE` |

Định nghĩa nhãn theo nhóm tác giả ViHSD [1]:
- `OFFENSIVE`: bình luận có từ ngữ thô tục hoặc xúc phạm nhưng không nhắm vào một đối tượng cụ thể.
- `HATE`: bình luận công kích, miệt thị một cá nhân hoặc nhóm người (theo giới, vùng miền, tôn giáo…).

### 1.2 Mục tiêu và chỉ số

| Mục tiêu thực tế | Mục tiêu học máy | Chỉ số chính | Mức tham chiếu |
|---|---|---|---|
| Hỗ trợ người kiểm duyệt sàng lọc bình luận độc hại | Gán đúng nhãn cho bình luận mới, đặc biệt không bỏ sót hai lớp độc hại | **Macro F1** trên Test chính thức | Dummy (luôn đoán CLEAN): 0,30. Mục tiêu: vượt rõ mức này và đạt ít nhất 0,60 |
| Hiểu mô hình sai ở đâu | Precision/Recall từng lớp, ma trận nhầm lẫn | F1 OFFENSIVE, F1 HATE | — |

Lý do chọn Macro F1:
- Dữ liệu lệch mạnh: CLEAN chiếm 83%. Một mô hình luôn đoán CLEAN có Accuracy 82–83% nhưng không phát hiện được câu độc hại nào.
- Macro F1 lấy trung bình đều F1 của ba lớp, nên lớp OFFENSIVE (6,7%) được tính ngang với CLEAN.
- F1 cân bằng giữa precision (không chặn nhầm bình luận sạch) và recall (không bỏ sót bình luận độc hại).

ROC-AUC không được chọn vì nó đo khả năng xếp hạng chứ không đo chất lượng của quyết định cuối cùng tại ngưỡng được dùng.

---

## 2. Dữ liệu

### 2.1 Nguồn, điều kiện sử dụng, từ điển dữ liệu

- **Nguồn:** [`uitnlp/vihsd`](https://huggingface.co/datasets/uitnlp/vihsd) trên Hugging Face [1], revision `88e81b36ca376867640dad9df295e0f7d499ab80`.
- **Điều kiện:** phải đăng nhập Hugging Face và chấp thuận điều kiện truy cập; tác giả giới hạn dữ liệu cho mục đích nghiên cứu. Vì vậy dữ liệu gốc không được đưa lên GitHub (`data/raw/` nằm trong `.gitignore`), và báo cáo không trích nguyên văn bình luận nào.
- **Kích thước:** 33.400 mẫu, gồm 1 đặc trưng đầu vào dạng văn bản và 1 nhãn.

| Cột | Kiểu | Ý nghĩa | Giá trị |
|---|---|---|---|
| `free_text` | string | Nội dung bình luận gốc | Văn bản tự do; 2 giá trị thiếu ở Train |
| `label_id` | int64 | Nhãn do người gán | 0 CLEAN, 1 OFFENSIVE, 2 HATE |

### 2.2 Thống kê mô tả và phân bố nhãn

| Split | Số dòng | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|---:|
| Train | 24.048 | 19.886 (82,7%) | 1.606 (6,7%) | 2.556 (10,6%) |
| Validation | 2.672 | 2.190 (82,0%) | 212 (7,9%) | 270 (10,1%) |
| Test | 6.680 | 5.548 (83,1%) | 444 (6,6%) | 688 (10,3%) |

![Hình 1. Phân bố nhãn](../reports/figures/vihsd_label_distribution.png)

*Hình 1.* Ba split chính thức có tỷ lệ nhãn gần như nhau (chênh dưới 1,3 điểm phần trăm). Vì vậy Validation là đại diện tốt cho Test khi chọn mô hình. CLEAN nhiều gấp khoảng 12 lần OFFENSIVE, nên mô hình cần trọng số lớp hoặc điều chỉnh ngưỡng, nếu không sẽ nghiêng về CLEAN.

### 2.3 Quan hệ giữa đặc trưng văn bản và nhãn

| Nhãn | Số mẫu | Ký tự TB | Trung vị ký tự | Số từ TB | Có từ phủ định | Có emoji |
|---|---:|---:|---:|---:|---:|---:|
| CLEAN | 27.624 | 44,8 | 31 | 10,5 | 9,4% | 15,5% |
| OFFENSIVE | 2.262 | 44,1 | 31 | 10,7 | 8,0% | 10,8% |
| HATE | 3.514 | 84,2 | 59 | 20,1 | 16,9% | 6,6% |

(Cột "Có từ phủ định" và "Có emoji" tính trên Train; các cột khác tính trên cả ba split.)

![Hình 2. Độ dài theo nhãn](../reports/figures/vihsd_comment_length_by_label.png)

*Hình 2.* Phân bố độ dài bình luận theo nhãn.

Tương quan hạng Spearman giữa đặc trưng bề mặt và từng lớp (Train, mỗi lớp mã hóa thành biến 0/1):

| Đặc trưng | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| Số ký tự | −0,161 | −0,032 | 0,223 |
| Số từ | −0,168 | −0,025 | 0,226 |
| Tỷ lệ chữ viết hoa | 0,101 | −0,024 | −0,105 |
| Có từ phủ định | −0,051 | −0,019 | 0,078 |
| Có emoji | 0,079 | −0,026 | −0,075 |
| Có ký tự lặp | −0,009 | −0,002 | 0,012 |
| Có chữ số | 0,009 | −0,025 | 0,009 |

Độ dài là tín hiệu bề mặt mạnh nhất nhưng vẫn yếu và chủ yếu liên hệ với HATE. Số ký tự và số từ gần như trùng thông tin (ρ = 0,985).

**Nhận xét dùng cho xây dựng mô hình:**
1. **HATE dài gần gấp đôi** hai lớp còn lại (trung vị 59 so với 31 ký tự) và chứa từ phủ định nhiều gần gấp đôi (16,9% so với 9,4%). Thù ghét thường là câu có lập luận ("không phải…", "chẳng ra gì…"). Vì vậy n-gram 2 từ có ích hơn chỉ dùng từ đơn.
2. **OFFENSIVE và CLEAN có độ dài gần như trùng nhau**, nên độ dài không giúp tách hai lớp này. Mô hình phải dựa vào từ vựng; đây là lý do OFFENSIVE là lớp khó nhất (mục 8).
3. **Từ vựng phân biệt rõ cho OFFENSIVE nhưng chồng lấn với lớp khác.** Trên Train, 20 n-gram từ đặc trưng nhất của OFFENSIVE có mặt trong 53,5% bình luận OFFENSIVE nhưng cũng có trong 14,3% bình luận các lớp khác. Với HATE, 20 n-gram đặc trưng có mặt trong 26,1% bình luận HATE và chỉ 1,3% ở lớp khác. Kết luận: một số từ tục rất đặc trưng cho OFFENSIVE nhưng cũng xuất hiện trong câu CLEAN (dùng để nhấn mạnh) và HATE. Mô hình tuyến tính có trọng số âm/dương theo ngữ cảnh n-gram sẽ phù hợp hơn luật từ khóa.
4. **Emoji giảm dần từ CLEAN (15,5%) sang HATE (6,6%).** n-gram ký tự giữ lại emoji như một tín hiệu, trong khi tách từ có thể làm mất.

### 2.4 Vấn đề chất lượng dữ liệu (định lượng)

| Vấn đề | Train | Validation | Test | Ghi chú |
|---|---:|---:|---:|---|
| Văn bản thiếu (NaN) | 2 | 0 | 0 | — |
| Văn bản rỗng | 0 | 0 | 0 | — |
| Nhãn thiếu hoặc ngoài {0, 1, 2} | 0 | 0 | 0 | — |
| Dòng trùng thừa (chuẩn hóa khoảng trắng, chữ hoa/thường) | 1.535 (6,4%) | 22 (0,8%) | 107 (1,6%) | Cùng nội dung xuất hiện nhiều lần; sau chuẩn hóa ở 3.2: 1.594 dòng, 22.454 nhóm văn bản, 134 nhóm có nhãn mâu thuẫn |
| Dòng thuộc nhóm trùng có nhãn mâu thuẫn | 292 (1,2%) | 2 (0,1%) | 12 (0,2%) | Nhiễu nhãn |
| Chuỗi có ký tự lặp ≥ 3 lần | 3.731 (15,5%) | 423 (15,8%) | 997 (14,9%) | Kéo dài chữ, né kiểm duyệt |
| Dòng chứa teencode trong danh sách kiểm tra | 2.180 (9,1%) | 237 (8,9%) | 585 (8,8%) | Sai định dạng chính tả |
| Ngoại lai độ dài (quy tắc Tukey) | 1.837 (7,6%) | 217 (8,1%) | 543 (8,1%) | Dài nhất 20.816 ký tự |
| Mất cân bằng lớp (CLEAN : OFFENSIVE) | 12,4 : 1 | 10,3 : 1 | 12,5 : 1 | — |
| **Rò rỉ: văn bản dùng chung Train–Test** | 792 văn bản (857 dòng Train, 809 dòng Test) | | | 80 văn bản có nhãn khác nhau |
| Văn bản dùng chung Train–Validation | 322 | | | — |

Con số 809 dòng Test chỉ bỏ qua khác biệt về khoảng trắng và chữ hoa. Nếu so sau chuẩn hóa ở 3.2 và tính cả Validation thì có 914 dòng trùng, còn lại 5.766 dòng không trùng (dùng ở mục 8.1).

---

## 3. Tiền xử lý và chuẩn bị dữ liệu

### 3.1 Phương pháp xử lý từng vấn đề

| Vấn đề | Xử lý | Lý do |
|---|---|---|
| Văn bản thiếu | Thay bằng chuỗi rỗng trong Pipeline, giữ nhãn | Chỉ 2 dòng; giữ nguyên split chính thức |
| Teencode, viết tắt, từ né kiểm duyệt, chữ kéo dài | Chuẩn hóa bằng quy tắc (mục 3.2) | Gộp các biến thể của cùng một từ về một đặc trưng, giảm thưa và tăng tín hiệu |
| Ngoại lai độ dài | Giữ nguyên | TF-IDF chuẩn hóa L2 theo bình luận, nên câu dài không lấn át |
| Dòng trùng, nhãn mâu thuẫn | Không xóa, không sửa nhãn; dùng `StratifiedGroupKFold` theo nhóm văn bản trùng | Xóa sẽ làm thay đổi split chính thức; tự sửa nhãn là can thiệp chủ quan |
| Rò rỉ Train–Test | Báo thêm điểm Test trên phần không trùng với dữ liệu huấn luyện | Đo được mức điểm "nhờ" trùng lặp mà không thay đổi Test |
| Mất cân bằng | `class_weight="balanced"`, điều chỉnh ngưỡng, Macro F1 | Không tạo mẫu giả (oversampling) với văn bản |

### 3.2 Quy tắc chuẩn hóa (`src/vihsd/preprocessing.py`)

Các quy tắc là cố định, không có tham số ước lượng từ dữ liệu, nên giống nhau ở mọi fold. Riêng từ điển ở bản cuối có thêm một số mục rút ra từ lỗi trên Test (mục 7.8), nên phần này không độc lập hoàn toàn với Test.

| Bước | Ví dụ | Số bình luận Train bị tác động |
|---|---|---:|
| Unicode NFC, chữ thường, gộp khoảng trắng | `Ko` → `ko` | hầu hết |
| Thay đường link bằng từ `url` | `www.…` → `url` | 19 |
| Gộp tiếng cười | `kkkk`, `hahaha` → `haha` | 413 |
| Bỏ dấu `*` chèn giữa chữ | `ng*u` → `ngu` | 20 |
| Nối chữ bị tách bằng dấu chấm/gạch | `đ.m`, `v-l` → `đm`, `vl` | 39 |
| Rút gọn chữ lặp từ 3 lần | `nguuuu` → `ngu` | 717 |
| Teencode, viết tắt (95 mục) | `ko`, `dc`, `vs`, `ntn` → `không`, `được`, `với`, `như thế nào` | 5.387 |
| Gộp biến thể từ tục về một dạng | `dm`, `đmm`, `dcm`, `đuma` → `đm` | (nằm trong dòng trên) |
| Chuẩn hóa mã chỉ nhóm người | `3/`, `3///` → `3 que` | — |

Các token đa nghĩa như `t`, `m`, `a`, `e`, `bt` được cố ý giữ nguyên để tránh hiểu sai.

**So sánh trước – sau chuẩn hóa (Train):**

| Chỉ báo | Trước | Sau |
|---|---:|---:|
| Dòng chứa teencode trong danh sách kiểm tra | 2.180 | 0 |
| Chuỗi có ký tự lặp ≥ 3 lần | 3.731 | 3.097 (phần còn lại là dấu câu và emoji lặp, được giữ có chủ đích) |
| Dòng trùng thừa | 1.535 | 1.594 (chuẩn hóa làm lộ thêm 59 dòng trùng) |
| Dòng thuộc nhóm trùng có nhãn mâu thuẫn | 292 | 298 |
| Văn bản dùng chung Train–Test | 792 | 803 |
| Tổng số ký tự | 1.185.168 | 1.166.088 |
| Dòng thay đổi | — | 21.512 (89,5%; chủ yếu do chuyển chữ thường) |

Chuẩn hóa làm lộ thêm văn bản trùng, vì các biến thể chính tả của cùng một câu được gộp lại. Đây là lý do nhóm tính nhóm trùng cho grouped CV **sau** chuẩn hóa.

### 3.3 Biểu diễn đặc trưng và chia tập

- **Chia tập:** dùng nguyên ba split chính thức (Train 24.048 / Validation 2.672 / Test 6.680). Nhóm không tự chia lại; các split đã phân tầng sẵn (mục 2.2).
- **Mã hóa nhãn:** `label_id` đã là số nguyên 0/1/2, không cần mã hóa thêm.
- **Bốn biểu diễn được so sánh:**

| Tên | Chuẩn hóa | Vectorizer |
|---|---|---|
| `word_basic` | Chỉ NFC và khoảng trắng (đối chứng) | PyVi, n-gram từ (1, 2), `sublinear_tf` |
| `word` | Đầy đủ (3.2) | PyVi, n-gram từ (1, 2), `sublinear_tf` |
| `char` | Đầy đủ | n-gram ký tự (2, 5) trong ranh giới từ (`char_wb`), `min_df=2`, `sublinear_tf` |
| `combined` | Đầy đủ | Ghép `word` và `char` (`FeatureUnion`) |

- **Chống rò rỉ:** chuẩn hóa, TF-IDF và bộ phân loại nằm chung một `sklearn.Pipeline`. TF-IDF được `fit` lại trên phần train của mỗi fold, và chỉ trên Train (hoặc Train + Validation ở bước cuối). Tách từ PyVi được lưu đệm theo văn bản; việc này không phải "học" nên không gây rò rỉ.

---

## 4. Chiến lược đánh giá

1. **Hold-out theo split chính thức:**
   - Train dùng để huấn luyện, cross-validation (CV) và tinh chỉnh.
   - Validation dùng để chọn mô hình cuối.
   - Trong mỗi lượt chạy, Test chỉ được chấm sau khi đã khóa cấu hình. Cả dự án có ba lượt chấm Test: 0,602 (10/11), 0,661 và 0,659 (27/11). Từ điển của lượt cuối được mở rộng sau khi đọc lỗi trên Test (mục 7.8).
2. **CV 3 fold trên Train, theo hai cách:**
   - `StratifiedKFold`: giữ tỷ lệ lớp ở mỗi fold.
   - `StratifiedGroupKFold`: các bình luận trùng nội dung (sau chuẩn hóa) luôn nằm cùng một fold, tránh mô hình được "nhắc bài". Số nhóm trùng bị tách qua fold được kiểm tra và bằng 0 ở mọi fold. **Mọi quyết định dùng grouped CV.**
   - Báo cáo mean ± std qua các fold.
3. **Quy tắc chọn:**
   - Biểu diễn đặc trưng và siêu tham số: Macro F1 grouped CV trên Train.
   - Mô hình cuối: Macro F1 trên Validation.
4. **Đánh giá cuối:** fit lại cấu hình đã khóa trên Train + Validation (26.720 dòng), chấm Test. Báo thêm điểm trên 5.766 dòng Test không trùng với dữ liệu huấn luyện.
5. **So sánh hai mô hình:** grouped CV với 5 seed cho 15 cặp điểm đo trên cùng các fold, dùng kiểm định t bắt cặp. Các tập huấn luyện có nhiều mẫu chung nên phương sai được hiệu chỉnh theo Nadeau và Bengio [17]: t = d̄ / √((1/15 + 1/2)·s²), với d̄ và s² là trung bình và phương sai của 15 hiệu số, 1/2 là tỷ số giữa số mẫu đánh giá và số mẫu huấn luyện; 14 bậc tự do, mức ý nghĩa 0,05.

Lý do dùng K-Fold có nhóm thay vì chỉ hold-out:
- Validation chỉ có 212 câu OFFENSIVE, nên một con số trên Validation có phương sai lớn. CV cho mean ± std ổn định hơn.
- 6,6% Train là văn bản trùng. Nếu không gom nhóm, CV sẽ lạc quan; điều này đo được ở mục 6.3, nơi grouped CV thấp hơn stratified CV.

---

## 5. Lựa chọn thuật toán và nguyên lý

### 5.1 Lý do lựa chọn

| Đặc điểm dữ liệu | Hệ quả | Thuật toán phù hợp |
|---|---|---|
| Văn bản, đặc trưng TF-IDF rất thưa, khoảng 200 nghìn chiều | Cần mô hình tuyến tính, nhanh, chịu được số chiều lớn | Naive Bayes, Logistic Regression, Linear SVM |
| 24 nghìn mẫu, thời gian huấn luyện hạn chế | Không cần mô hình sâu để có baseline mạnh | Như trên |
| Mất cân bằng 12:1 | Cần trọng số lớp hoặc ngưỡng | `class_weight`, Complement NB, điều chỉnh ngưỡng |
| Đề tài yêu cầu Naive Bayes và đối chiếu LR/SVM | — | Multinomial, Bernoulli, Complement NB; LR; Linear SVM |

Mô hình baseline là `DummyClassifier(strategy="most_frequent")`.

### 5.2 Naive Bayes

**Định lý Bayes:** P(c | x) = P(c) · P(x | c) / P(x).

Giả định "naive": các đặc trưng độc lập có điều kiện khi đã biết lớp, nên P(x | c) = ∏ⱼ P(wⱼ | c). Lớp dự đoán là argmaxᶜ [log P(c) + Σⱼ xⱼ log P(wⱼ | c)]. Mọi phép tính làm trong không gian log để tránh tràn số. Không có hàm mất mát lặp; tham số được ước lượng bằng hợp lý cực đại có làm trơn.

| Biến thể | Mô hình hóa P(x \| c) | Ghi chú |
|---|---|---|
| **Multinomial** | P(wⱼ \| c) = (N_cj + α) / (N_c + α·\|V\|), với N_cj là tổng trọng số TF-IDF của đặc trưng j trong lớp c | Nhóm **tự cài đặt bằng NumPy** (`NumpyMultinomialNB`, hỗ trợ sparse). Kiểm thử cho thấy khớp `sklearn` tới sai số 1e-12 |
| **Bernoulli** | Mỗi đặc trưng là biến 0/1 (có hoặc không xuất hiện); phạt cả từ vắng mặt | Hợp với văn bản ngắn |
| **Complement** [4] | Ước lượng từ phần bù (các lớp khác) và chọn lớp có độ khớp với phần bù thấp nhất | Ổn định hơn khi lệch lớp |

**Làm trơn Laplace/Lidstone (siêu tham số α):** khi α = 1 là làm trơn Laplace, khi α < 1 là Lidstone. α tránh xác suất bằng 0 cho n-gram chưa gặp. α lớn kéo mọi P(w | c) về phân bố đều (chưa khớp); α nhỏ tin hoàn toàn vào tần suất quan sát (dễ quá khớp).

### 5.3 Logistic Regression và Linear SVM

- **Logistic Regression:** mô hình P(c | x) = softmax(Wx + b), tối thiểu log-loss cộng điều chuẩn L2 ‖W‖²/(2C). C lớn thì điều chuẩn yếu.
- **Linear SVM (`LinearSVC`):** với mỗi lớp (one-vs-rest), tìm siêu phẳng có lề lớn nhất, tối thiểu ½‖w‖² + C·Σ max(0, 1 − yᵢ wᵀxᵢ)². C cân bằng giữa lề rộng và lỗi trên tập huấn luyện. Bề rộng lề là 2/‖w‖; C nhỏ cho lề rộng, C lớn cho lề hẹp và dễ quá khớp (số liệu ở 7.3).
- **`class_weight="balanced"`:** nhân lỗi của mỗi mẫu với n_mẫu / (n_lớp · n_mẫu_của_lớp). Lỗi trên OFFENSIVE vì vậy bị phạt nặng hơn khoảng 12 lần so với CLEAN.

### 5.4 Điều chỉnh ngưỡng quyết định

Theo [7], ngưỡng tối ưu F1 thường khác ngưỡng mặc định. Lớp `ThresholdAdjustedClassifier` (`src/vihsd/models.py`) hoạt động như sau:
1. Chạy CV 3 fold bên trong dữ liệu huấn luyện để lấy điểm quyết định out-of-fold.
2. Tìm độ lệch b cộng vào điểm của OFFENSIVE và HATE (độ lệch của CLEAN giữ bằng 0) để Macro F1 lớn nhất, bằng tìm kiếm tọa độ trên lưới.
3. Fit lại mô hình trên toàn bộ dữ liệu huấn luyện. Khi dự đoán, lấy argmax(điểm + b).

b > 0 tương đương với hạ ngưỡng để dự đoán lớp thiểu số. Ngưỡng không bao giờ được học từ Validation hay Test.

### 5.5 Phương pháp tổ hợp

`VotingClassifier` bỏ phiếu đa số (hard voting) giữa ba mô hình đã tinh chỉnh: Logistic Regression, Linear SVC và Multinomial NB. Nếu T thành viên có cùng xác suất đúng p và mắc lỗi độc lập, xác suất đa số đúng là Σ_{k>T/2} C(T,k)·p^k·(1−p)^(T−k). Lợi ích này chỉ có khi các thành viên mắc lỗi khác nhau [12]; mục 7.2 kiểm tra điều kiện đó.

---

## 6. Kết quả huấn luyện và đánh giá (BKT2)

### 6.1 Baseline

| Mô hình | Grouped CV Macro F1 | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|---:|
| Dummy (lớp đa số) | 0,302 ± 0,000 | 0,820 | 0,300 |

Accuracy đạt 82% nhưng Macro F1 chỉ 0,30, vì F1 của OFFENSIVE và HATE đều bằng 0. Đây là ví dụ cụ thể cho lý do không dùng Accuracy làm chỉ số chính.

### 6.2 So sánh biểu diễn đặc trưng (grouped CV trên Train)

Tham số mặc định ở bước này: NB α = 0,1; LR C = 4; SVC C = 0,5.

| Đặc trưng | MultinomialNB | Logistic Regression | Linear SVC |
|---|---:|---:|---:|
| `word_basic` | 0,447 ± 0,005 | 0,613 ± 0,007 | 0,615 ± 0,005 |
| `word` | 0,456 ± 0,007 | 0,641 ± 0,003 | 0,639 ± 0,002 |
| `char` | 0,577 ± 0,008 | 0,621 ± 0,008 | 0,642 ± 0,001 |
| **`combined`** | 0,554 ± 0,011 | **0,658 ± 0,001** | **0,652 ± 0,004** |

(Dummy đạt 0,302 ở mọi cấu hình.)

![Hình 3. So sánh đặc trưng](../reports/results/figures/feature_comparison.png)

*Hình 3.* Macro F1 (grouped CV, mean ± std) theo biểu diễn và mô hình.
- Chuẩn hóa teencode (`word_basic` → `word`) tăng 0,024–0,028 cho LR và SVC.
- n-gram ký tự giúp Naive Bayes nhiều nhất (+0,12 so với `word`), vì chúng gom được các biến thể chính tả mà n-gram từ bị phân mảnh.
- `combined` tốt nhất cho cả hai mô hình tuyến tính, nên được chọn theo quy tắc ở mục 4.

### 6.3 So sánh mô hình (đặc trưng `combined`, tham số đã tinh chỉnh ở 7.3)

Cột Train là Macro F1 của mô hình huấn luyện trên toàn bộ Train và chấm lại trên chính tập đó.

| Mô hình | CV stratified | CV grouped | Train | Validation | F1 OFF (Val) | F1 HATE (Val) | Thời gian fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy | 0,302 ± 0,000 | 0,302 ± 0,000 | 0,302 | 0,300 | 0,000 | 0,000 | 2,8 |
| MultinomialNB (NumPy) | 0,615 ± 0,005 | 0,607 ± 0,009 | 0,955 | 0,614 | 0,373 | 0,545 | 2,8 |
| MultinomialNB (sklearn) | 0,615 ± 0,005 | 0,607 ± 0,009 | 0,955 | 0,614 | 0,373 | 0,545 | 2,8 |
| ComplementNB | 0,594 ± 0,005 | 0,583 ± 0,005 | 0,899 | 0,577 | 0,323 | 0,498 | 2,8 |
| BernoulliNB | 0,576 ± 0,009 | 0,575 ± 0,006 | 0,806 | 0,570 | 0,408 | 0,421 | 2,8 |
| Logistic Regression | 0,663 ± 0,008 | 0,658 ± 0,001 | 0,963 | 0,653 | 0,451 | 0,577 | 8,6 |
| Linear SVC | 0,660 ± 0,009 | 0,653 ± 0,002 | 0,973 | 0,647 | 0,424 | 0,578 | 3,9 |
| Voting (LR + SVC + NB) | 0,663 ± 0,009 | 0,656 ± 0,000 | 0,970 | 0,656 | 0,446 | 0,584 | 9,6 |
| MultinomialNB + ngưỡng | 0,596 ± 0,006 | 0,585 ± 0,013 | 0,968 | 0,597 | 0,340 | 0,522 | 4,0 |
| ComplementNB + ngưỡng | 0,612 ± 0,008 | 0,602 ± 0,002 | 0,922 | 0,606 | 0,353 | 0,541 | 3,9 |
| LR + ngưỡng | 0,662 ± 0,004 | 0,659 ± 0,001 | 0,960 | 0,657 | 0,472 | 0,567 | 21,5 |
| **Linear SVC + ngưỡng** | **0,665 ± 0,001** | **0,661 ± 0,006** | 0,959 | **0,668** | **0,480** | **0,586** | 6,9 |

Thời gian fit tính trên toàn Train, đã gồm phần chuẩn hóa và TF-IDF (khoảng 2,7 s).

![Hình 4. So sánh mô hình](../reports/results/figures/model_comparison.png)

*Hình 4.* Grouped CV (xanh, mean ± std) và Validation (cam) của các mô hình. Mọi mô hình đều vượt baseline 0,30 một cách rõ rệt.

**Nhận xét:**
- **Mô hình tuyến tính vượt Naive Bayes khoảng 0,05–0,09 Macro F1** trên grouped CV (0,653–0,661 so với 0,575–0,607). Giả định độc lập của NB bị vi phạm nặng: một từ sinh ra nhiều n-gram ký tự chồng lấn, nên NB "đếm trùng" bằng chứng và cho xác suất quá tự tin. LR/SVC học trọng số kết hợp nên tự bù cho các đặc trưng tương quan.
- **Trong ba biến thể NB:**
  - Multinomial tốt nhất.
  - Bernoulli có recall OFFENSIVE cao nhất (0,50) nhưng precision thấp (0,35), vì nó coi mọi từ tục xuất hiện là bằng chứng ngang nhau, bất kể tần suất.
  - Complement không cải thiện trên dữ liệu này.
- **Bản NB tự cài đặt cho kết quả trùng khớp sklearn** ở mọi chỉ số.
- **Quá khớp:** Train Macro F1 0,81–0,97 so với CV/Validation khoảng 0,57–0,67 (chênh khoảng 0,3). Số chiều đặc trưng (hàng trăm nghìn) lớn hơn rất nhiều so với số mẫu lớp thiểu số (1.606 OFFENSIVE), nên mô hình đủ sức ghi nhớ từng câu. Đường cong học tập ở 7.5 cho thấy đây là quá khớp do phương sai cao, và thêm dữ liệu vẫn có ích.
- **Grouped CV thấp hơn stratified CV khoảng 0,001–0,012** ở mọi mô hình, trừ mô hình cơ sở. Đó là phần điểm "nhờ" văn bản trùng; nếu chỉ dùng stratified CV sẽ đánh giá quá cao.

### 6.4 Ma trận nhầm lẫn trên Validation

![Hình 5. Ma trận nhầm lẫn Validation](../reports/results/figures/confusion_validation.png)

*Hình 5.* Mỗi ô ghi số lượng và tỷ lệ theo hàng (recall), cho mô hình Linear SVC + ngưỡng.

| Nhãn thật → Dự đoán (Validation) | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN (2.190) | **2.026** | 69 | 95 |
| OFFENSIVE (212) | 55 | **102** | 55 |
| HATE (270) | 54 | 42 | **174** |

Lỗi của OFFENSIVE chia đều sang CLEAN và HATE (mỗi bên 55 dòng). Lỗi của CLEAN chủ yếu là bị đoán thành HATE (95 dòng).

So với Linear SVC chưa chỉnh ngưỡng, số câu OFFENSIVE đoán đúng tăng từ 75 lên 102, đổi lại số câu CLEAN bị gắn nhầm tăng từ 116 lên 164.

---

## 7. Tối ưu hóa và cải tiến (BKT3)

### 7.1 Hạn chế của mô hình ban đầu và giải pháp

Mô hình ban đầu là Linear SVC trên `word_basic` với C = 0,5: Validation Macro F1 0,620, F1 OFFENSIVE 0,348.

| # | Hạn chế (bằng chứng) | Giải pháp | Cơ sở lý thuyết | Kết quả (7.4, 7.8) |
|---|---|---|---|---|
| 1 | Biến thể chính tả và teencode làm phân mảnh từ vựng: 9,1% dòng có teencode, 15,5% có ký tự lặp | Chuẩn hóa bằng quy tắc (3.2) | Gộp biến thể về một đặc trưng, tăng tần suất và giảm độ thưa | Grouped CV +0,024 |
| 2 | Từ viết sai, thiếu dấu, chưa có trong từ điển | n-gram ký tự (2–5) | Biểu diễn dưới mức từ, bền với lỗi chính tả [8] | Grouped CV +0,013, Validation +0,020 |
| 3 | Recall OFFENSIVE thấp: 0,255 ở mô hình ban đầu, 0,354 trước khi chỉnh ngưỡng; lỗi dồn vào OFFENSIVE → CLEAN | Hạ ngưỡng cho lớp thiểu số, học từ out-of-fold | Ngưỡng tối ưu F1 khác ngưỡng 0 mặc định [7] | Recall OFF 0,354 → 0,481; F1 OFF +0,056 |
| 4 | Quá khớp (Train 0,98, CV 0,62) | Tinh chỉnh độ mạnh điều chuẩn C | C nhỏ thì điều chuẩn mạnh hơn | Grouped CV +0,001 (không đáng kể) |
| 5 | NB với α = 1 sập về mức baseline (0,32) | Tinh chỉnh α | α phải tương xứng với độ lớn giá trị TF-IDF | 0,323 → 0,607 |
| 6 | Mỗi mô hình riêng lẻ có lỗi khác nhau | Voting LR + SVC + NB | Tổ hợp giảm phương sai nếu các thành viên ít tương quan | Validation nhỉnh hơn từng thành viên; grouped CV 0,656, thấp hơn LR 0,658 (7.2) |
| 7 | 90 lỗi Test do biến thể né kiểm duyệt chưa chuẩn hóa (8.4) | Mở rộng từ điển theo kết quả đọc lỗi | Như giải pháp 1 | Không cải thiện rõ rệt (7.8) |

### 7.2 Thử nghiệm thuật toán và cấu hình khác

Ngoài LR và SVM, nhóm thử Bernoulli NB, Complement NB, Voting và các bản có điều chỉnh ngưỡng (bảng 6.3).

**Voting:**
- Đạt Validation 0,656, nhỉnh hơn từng thành viên: LR 0,653, SVC 0,647, NB 0,614.
- Grouped CV 0,656 với độ lệch chuẩn gần 0. Đây là mô hình ổn định nhất giữa các fold.
- Tuy vậy, Voting vẫn thấp hơn Linear SVC + ngưỡng (0,668). Lý do: LR và SVC cùng là mô hình tuyến tính trên cùng đặc trưng nên dự đoán gần như trùng nhau, còn NB yếu hơn hẳn. Bỏ phiếu không sửa được thiên lệch chung của cả ba về phía CLEAN; chỉnh ngưỡng thì sửa trực tiếp được điều này.
- Kiểm tra bằng công thức ở 5.5: Accuracy trên Validation của LR, SVC, NB là 0,855, 0,866 và 0,841. Nếu lỗi độc lập, xác suất ít nhất hai thành viên đúng là 0,942, nhưng Voting chỉ đạt 0,865. LR và SVC cùng sai ở 12,1% số bình luận (1,9% nếu độc lập); LR–NB 10,9% (2,3%); SVC–NB 10,7% (2,1%).

**Điều chỉnh ngưỡng:**
- **Linear SVC:** trên Validation, recall OFFENSIVE tăng từ 0,354 lên 0,481, precision giảm từ 0,528 xuống 0,479, F1 OFFENSIVE tăng từ 0,424 lên 0,480.
- **LR:** Macro F1 tăng từ 0,653 lên 0,657.
- **ComplementNB:** Macro F1 tăng từ 0,577 lên 0,606.
- **MultinomialNB:** Macro F1 *giảm* từ 0,614 xuống 0,597. Độ lệch học được là số âm lớn (khoảng −2,6 và −3,4): log-xác-suất của NB không được hiệu chỉnh (quá cực đoan), nên độ lệch học từ out-of-fold không chuyển tốt sang mô hình fit trên toàn bộ dữ liệu.

### 7.3 Tối ưu hóa siêu tham số

Tìm kiếm lưới (Grid Search) bằng grouped CV 3 fold trên Train, đặc trưng `combined`. Validation và Test không tham gia.

| Mô hình | Không gian tìm kiếm | Tốt nhất | Grouped CV Macro F1 |
|---|---|---|---:|
| MultinomialNB | α ∈ {0,01; 0,03; 0,1; 0,3; 1} | α = 0,01 | 0,607 ± 0,009 |
| ComplementNB | α ∈ {0,03; 0,1; 0,3; 1} | α = 0,1 | 0,583 ± 0,005 |
| BernoulliNB | α ∈ {0,01; 0,03; 0,1; 0,3} | α = 0,01 | 0,575 ± 0,006 |
| Logistic Regression | C ∈ {1; 4; 16} | C = 4 | 0,658 ± 0,001 |
| Linear SVC | C ∈ {0,1; 0,3; 1} | C = 0,3 | 0,653 ± 0,002 |

Với MultinomialNB, Macro F1 theo α:

| α | 1 | 0,3 | 0,1 | 0,03 | 0,01 |
|---|---:|---:|---:|---:|---:|
| Macro F1 | 0,323 | 0,409 | 0,554 | 0,607 | 0,607 |

- **Vì sao α = 1 làm NB sập:** giá trị TF-IDF mỗi ô thường nhỏ hơn 1, nên α = 1 lấn át số đếm thật. Mọi P(w | c) gần đều nhau, và tiên nghiệm P(CLEAN) quyết định tất cả. Đây chính là lỗi "Naive Bayes sập về baseline" ở phiên bản trước của dự án.
- **Biên của lưới NB:** α tốt nhất (0,01) nằm ở biên lưới, nhưng đường cong đã bằng phẳng (α = 0,03 cho cùng 0,607). Mở rộng lưới xuống thấp hơn khó tạo khác biệt.
- **Lưới của LR và SVC:** có cực đại nằm bên trong lưới (C = 4 và C = 0,3 không ở biên).

Ảnh hưởng của C đến lề của Linear SVC (lề và tỷ lệ mẫu vi phạm lề đo khi huấn luyện trên toàn bộ Train; mỗi ô ghi CLEAN / OFFENSIVE / HATE). Riêng cột Macro F1 Train lấy trung bình trên phần huấn luyện của 3 fold grouped CV, nên lệch nhẹ so với cột Train của bảng ở mục 6.3:

| C | Bề rộng lề 2/‖w‖ | Mẫu có ξ > 0 (%) | Macro F1 Train | Grouped CV |
|---:|---|---|---:|---:|
| 0,1 | 0,117 / 0,075 / 0,081 | 86,5 / 68,5 / 63,0 | 0,932 | 0,651 ± 0,002 |
| 0,3 | 0,069 / 0,049 / 0,051 | 72,8 / 52,9 / 49,6 | 0,976 | 0,653 ± 0,002 |
| 1 | 0,042 / 0,036 / 0,036 | 58,8 / 41,9 / 41,1 | 0,984 | 0,649 ± 0,002 |

C tăng thì lề hẹp đi và điểm Train tăng, còn grouped CV không tăng theo: phần khớp thêm là quá khớp.

### 7.4 Ablation: đóng góp của từng thay đổi

Mọi dòng dùng cùng Train, cùng 3 fold grouped CV (seed 42), cùng Validation và cùng chỉ số Macro F1. Mỗi bước thêm một thay đổi vào bước trước. Từ điển chuẩn hóa ở bước 2 là bản cuối, đã gồm phần mở rộng ở 7.8.

| Bước | Grouped CV | Validation | Δ Validation | F1 OFF (Val) | F1 HATE (Val) |
|---|---:|---:|---:|---:|---:|
| 0. Baseline lớp đa số | 0,302 ± 0,000 | 0,300 | — | 0,000 | 0,000 |
| 1. Linear SVC, chuẩn hóa tối thiểu, n-gram từ | 0,615 ± 0,005 | 0,620 | +0,320 | 0,348 | 0,580 |
| 2. + chuẩn hóa teencode, né kiểm duyệt | 0,639 ± 0,002 | 0,631 | +0,011 | 0,377 | 0,581 |
| 3. + n-gram ký tự (`combined`) | 0,652 ± 0,004 | 0,651 | +0,020 | 0,435 | 0,580 |
| 4. + tinh chỉnh C (0,5 → 0,3) | 0,653 ± 0,002 | 0,647 | −0,004 | 0,424 | 0,578 |
| 5. + điều chỉnh ngưỡng | **0,661 ± 0,006** | **0,668** | +0,021 | **0,480** | **0,586** |

![Hình 6. Ablation](../reports/results/figures/ablation.png)

*Hình 6.* Từ cấu hình ban đầu đến cấu hình cuối, grouped CV tăng 0,046 và Validation tăng 0,048.
- Trên grouped CV, đóng góp lớn nhất là chuẩn hóa teencode (+0,024) và n-gram ký tự (+0,013).
- Trên Validation, đóng góp lớn nhất là điều chỉnh ngưỡng (+0,021) và n-gram ký tự (+0,020).
- Tinh chỉnh C gần như không đổi kết quả, vì vùng C ∈ [0,1; 1] khá phẳng.
- Phần tăng tập trung ở lớp khó nhất là OFFENSIVE (F1 từ 0,348 lên 0,480, +0,132); HATE gần như không đổi.

**Đóng góp riêng của trọng số lớp và điều chỉnh ngưỡng.** Bảng trên bắt đầu từ mô hình đã có trọng số lớp nên chưa cho biết đóng góp riêng của kỹ thuật này. Bảng dưới đo Linear SVC (C = 0,3, `combined`) ở đủ bốn tổ hợp, trên cùng 15 lần đánh giá của mục 7.6. Phép đo được bổ sung sau khi mô hình cuối đã khóa, không dùng Test và không làm thay đổi lựa chọn mô hình.

| Cấu hình | Grouped CV (5 seed) | F1 OFF (CV) | Recall OFF (CV) | F1 HATE (CV) | Validation | F1 OFF (Val) |
|---|---:|---:|---:|---:|---:|---:|
| Không dùng kỹ thuật nào | 0,611 ± 0,010 | 0,316 | 0,214 | 0,578 | 0,621 | 0,356 |
| Chỉ trọng số lớp | 0,654 ± 0,008 | 0,415 | 0,346 | 0,608 | 0,647 | 0,424 |
| Chỉ điều chỉnh ngưỡng | **0,661 ± 0,011** | **0,440** | 0,428 | 0,607 | 0,665 | 0,464 |
| Cả hai (mô hình cuối) | 0,658 ± 0,009 | 0,438 | **0,449** | 0,601 | **0,668** | **0,480** |

- Dùng riêng từng kỹ thuật đều có lợi rõ: Macro F1 tăng 0,043 với trọng số lớp và 0,050 với điều chỉnh ngưỡng, tăng ở cả 15 lần đánh giá (p < 0,001).
- Hai kỹ thuật không cộng dồn: dùng cả hai thấp hơn chỉ dùng ngưỡng 0,003, không có ý nghĩa thống kê (p = 0,45). Cả hai cùng đẩy điểm cắt về phía có lợi cho lớp hiếm, nên khi đã chỉnh ngưỡng thì trọng số lớp gần như không còn gì để bù.
- Nhóm giữ cả hai vì cấu hình này có Macro F1 Validation cao nhất, đúng quy tắc chọn ở mục 4, và có recall OFFENSIVE cao nhất, đổi lại precision OFFENSIVE giảm từ 0,455 xuống 0,432.

### 7.5 Đường cong học tập

![Hình 7. Đường cong học tập](../reports/results/figures/learning_curve.png)

*Hình 7.* Linear SVC + ngưỡng, grouped CV; mỗi điểm là trung bình 3 fold, dải màu là ± std.

| Số bình luận huấn luyện | 1.603 | 4.008 | 8.016 | 12.023 | 16.032 |
|---|---:|---:|---:|---:|---:|
| Train Macro F1 | 0,985 | 0,973 | 0,969 | 0,971 | 0,963 |
| CV Macro F1 | 0,568 ± 0,011 | 0,604 ± 0,010 | 0,629 ± 0,006 | 0,648 ± 0,012 | 0,661 ± 0,006 |

**Nhận xét:**
- Khoảng cách Train – CV rất lớn (khoảng 0,30) và thu hẹp chậm. Mô hình ở chế độ **phương sai cao**, không phải chưa khớp.
- Đường CV vẫn đi lên ở điểm cuối (+0,013 khi tăng từ 12 nghìn lên 16 nghìn mẫu). **Thêm dữ liệu gán nhãn vẫn giúp**, nhất là cho OFFENSIVE.

### 7.6 Khả năng tổng quát hóa và độ ổn định

**Độ ổn định qua các lần chạy:** grouped CV lặp lại với 5 seed × 3 fold = 15 lần đánh giá cho mỗi mô hình.

| Mô hình | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Linear SVC + ngưỡng (được chọn) | 0,658 | 0,009 | 0,640 | 0,678 |
| Linear SVC | 0,654 | 0,008 | 0,641 | 0,674 |
| Logistic Regression | 0,657 | 0,010 | 0,636 | 0,672 |

![Hình 8. Độ ổn định](../reports/results/figures/stability.png)

*Hình 8.* Ba mô hình tuyến tính được so sánh **ngang nhau** về Macro F1 trung bình: chênh tối đa 0,004, nhỏ hơn std khoảng 0,009. Theo kiểm định t bắt cặp có hiệu chỉnh (mục 4), Linear SVC + ngưỡng hơn Linear SVC 0,0039 (thắng 10/15 lần, p = 0,36) và hơn Logistic Regression 0,0008 (thắng 9/15 lần, p = 0,86); cả hai mức chênh đều không có ý nghĩa thống kê.

**So sánh các tầng đánh giá của mô hình cuối:**

| Tầng | Macro F1 |
|---|---:|
| Grouped CV (Train, seed 42) | 0,661 ± 0,006 |
| Grouped CV (5 seed) | 0,658 ± 0,009 |
| Validation | 0,668 |
| **Test chính thức** | **0,659** |
| Test bỏ dòng trùng với dữ liệu huấn luyện | 0,657 |

Test nằm trong khoảng 1 std của CV và thấp hơn Validation 0,009. Validation đã được dùng để chọn trong 12 cấu hình, nên con số trên Validation có phần lạc quan; mức chênh này phù hợp với kỳ vọng. Bỏ 914 dòng trùng với dữ liệu huấn luyện (814 dòng cùng nhãn, 100 dòng khác nhãn, mục 8.2) chỉ làm giảm 0,002, nghĩa là kết quả không dựa vào việc nhớ văn bản đã thấy.

### 7.7 Lựa chọn mô hình cuối

**Mô hình cuối:** Linear SVC (C = 0,3, `class_weight="balanced"`) + điều chỉnh ngưỡng, đặc trưng `combined`.
- Quy tắc chọn: Validation Macro F1 cao nhất (0,668).
- Khi fit trên Train, độ lệch học được là b = [0; 0,39; 0,22] (cộng vào điểm CLEAN, OFFENSIVE, HATE). Mô hình cuối học lại độ lệch trên Train + Validation theo cùng cách.

| Tiêu chí | Linear SVC + ngưỡng | LR + ngưỡng | Voting | MultinomialNB |
|---|---|---|---|---|
| Macro F1 Validation | **0,668** | 0,657 | 0,656 | 0,614 |
| F1 OFFENSIVE Validation | **0,480** | 0,472 | 0,446 | 0,373 |
| Grouped CV (seed 42) | 0,661 ± 0,006 | 0,659 ± 0,001 | 0,656 ± 0,000 | 0,607 ± 0,009 |
| Thời gian fit | 6,9 s | 21,5 s | 9,6 s | **2,8 s** |
| Diễn giải | Trọng số tuyến tính theo n-gram | Trọng số tuyến tính, có xác suất | Khó diễn giải hơn (3 mô hình) | Xác suất có điều kiện theo từ |

**Lý do chọn:**
- Macro F1 và F1 OFFENSIVE cao nhất trên Validation, đúng với mục tiêu không bỏ sót.
- Nhanh hơn LR + ngưỡng khoảng 3 lần.
- Diễn giải được qua trọng số (mục 8.3).

Tuy vậy, trên 5 seed, mức chênh so với Logistic Regression không có ý nghĩa thống kê (p = 0,86, mục 7.6). Nếu cần xác suất (ví dụ để xếp hạng bình luận cho người kiểm duyệt) thì dùng Logistic Regression cũng cho kết quả tương đương.

### 7.8 Cải tiến dựa trên phân tích lỗi: mở rộng từ điển (Lê Quang Tài)

Kết quả đọc lỗi ở mục 8.4 cho thấy 90 lỗi Test (9,8%) do biến thể né kiểm duyệt chưa được chuẩn hóa. Tài mở rộng từ điển từ 77 lên 95 mục:
- **Thêm:** `clg`, `cl`, `vđ`, `vcđ`, `dell`, `del`, `đíu`, `md`, `ml`, `mọe`, `loz`, `lìn`, `đuỹ`, `đỉ`, `trym`, `đuma`, `duma`, `chetme`, và quy tắc chuẩn hóa mã `3/`, `3///` thành `3 que`.
- **Loại bỏ có chủ đích** sau khi kiểm tra trên Train:
  - `bùi`: là họ người; 41/52 bình luận Train chứa từ này là CLEAN.
  - `đb`: nhập nhằng giữa "đéo biết" và "đặc biệt".
  - `concard`, `mie`: không xuất hiện trong Train.
  - `lol`, `ba gà`: đa nghĩa (tên trò chơi, tiếng Anh, biệt danh streamer).

Hai lần chạy được so sánh dùng cùng mã, chỉ khác từ điển:

| Chỉ số (mô hình cuối) | Trước khi mở rộng | Sau khi mở rộng | Thay đổi |
|---|---:|---:|---:|
| Validation Macro F1 | 0,662 | 0,668 | +0,006 |
| Validation F1 OFFENSIVE | 0,469 | 0,480 | +0,011 |
| **Test Macro F1** | **0,661** | **0,659** | **−0,002** |
| Test F1 OFFENSIVE | 0,455 | 0,457 | +0,002 |
| Test F1 HATE | 0,595 | 0,589 | −0,006 |
| Số lỗi trên Test | 923 | 948 | +25 |

Đối chiếu 923 lỗi cũ với dự đoán mới cho thấy:
- Chỉ **4 trong 90 lỗi loại V** được sửa.
- Tính chung, 15 lỗi cũ hết sai, nhưng phát sinh 40 lỗi mới.

**Kết luận:** cải tiến này **không có hiệu quả rõ rệt**. Macro F1 chỉ thay đổi +0,006 trên Validation và −0,002 trên Test, tức ngược chiều nhau và không vượt mức dao động giữa các fold (khoảng 0,006–0,009). Có ba nguyên nhân:
1. Phần lớn lỗi V là cả câu viết không dấu, hoặc từ dính liền nhau (ví dụ `ochco`, `chếtluondi`). Từ điển theo từng token không xử lý được các dạng này.
2. Mỗi biến thể chỉ xuất hiện vài lần, nên gộp lại không tạo được đặc trưng đủ mạnh.
3. n-gram ký tự vốn đã bắt được một phần các biến thể này.

Theo quy tắc ở mục 4, cấu hình vẫn được chọn bằng Validation và khóa trước khi chấm Test. Nhóm **không quay lại bản từ điển cũ chỉ vì Test thấp hơn 0,002**, vì làm vậy là dùng Test để chọn mô hình. Hướng tiếp theo có cơ sở hơn là thêm biểu diễn văn bản đã bỏ dấu (mục 9).

Bảng trên không so grouped CV giữa hai lần chạy, vì nhóm văn bản trùng được tính sau chuẩn hóa: đổi từ điển thì cách chia fold cũng đổi theo. Validation và Test là hai tập cố định nên so trực tiếp được.

---

## 8. Kết quả cuối trên Test và phân tích lỗi

### 8.1 Kết quả Test

| Tập | Dòng | Accuracy | Macro F1 | F1 CLEAN | F1 OFFENSIVE | F1 HATE |
|---|---:|---:|---:|---:|---:|---:|
| Test chính thức | 6.680 | 0,858 | **0,659** | 0,931 | 0,457 | 0,589 |
| Test bỏ dòng trùng | 5.766 | 0,851 | 0,657 | 0,927 | 0,451 | 0,592 |

| Lớp | Precision | Recall |
|---|---:|---:|
| CLEAN | 0,951 | 0,912 |
| OFFENSIVE | 0,436 | 0,480 |
| HATE | 0,527 | 0,669 |

So với baseline (Macro F1 0,30), mô hình cuối tăng 0,36. Để tham khảo, bài báo gốc của ViHSD [1] báo Macro F1 trên Test là 62,69% cho mô hình tốt nhất (BERT đa ngôn ngữ), 61,11% cho Text-CNN và 60,47% cho GRU; mô hình tuyến tính của nhóm đạt 65,9%. Cũng trên ViHSD, Tran và cộng sự [13] báo 56,77% cho Logistic Regression, 50,33% cho Multinomial NB dùng TF-IDF và 62,66% cho PhoBERT-CNN. Khi có tăng cường dữ liệu, Logistic Regression đạt 61,37%, mô hình truyền thống tốt nhất (Random Forest) đạt 61,89%, còn PhoBERT-CNN đạt 67,46%, cao hơn mô hình của nhóm. Trên dữ liệu VLSP 2019 cùng bộ ba nhãn, đội đứng đầu cuộc thi đạt 61,97% bằng tổ hợp Logistic Regression trên n-gram [14], còn SVM tuyến tính với TF-IDF đạt 65,10% khi kiểm định chéo 5 fold [15]. Các kết quả khác nhau về dữ liệu, tiền xử lý và cấu hình huấn luyện, nên đây chỉ là tham khảo, không phải so sánh chặt.

### 8.2 Lỗi theo lớp và theo nhóm

![Hình 9. Ma trận nhầm lẫn Test](../reports/results/figures/confusion_test.png)

*Hình 9.* Ma trận nhầm lẫn trên Test.

| Nhãn thật → Dự đoán | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN (5.548) | **5.059** | 183 (3,3%) | 306 (5,5%) |
| OFFENSIVE (444) | 124 (27,9%) | **213** | 107 (24,1%) |
| HATE (688) | 135 (19,6%) | 93 (13,5%) | **460** |

| Nhóm dữ liệu Test | Dòng | Tỷ lệ lỗi |
|---|---:|---:|
| 0–5 từ | 2.064 | 8,6% |
| 6–10 từ | 2.172 | 12,4% |
| 11–20 từ | 1.611 | 17,0% |
| 21–40 từ | 619 | 25,8% |
| > 40 từ | 214 | 30,8% |
| Không trùng dữ liệu huấn luyện | 5.766 | 14,9% |
| Trùng dữ liệu huấn luyện, cùng nhãn | 814 | 0,7% |
| Trùng dữ liệu huấn luyện, **khác nhãn** | 100 | **82,0%** |

**Nhận xét:**
1. **OFFENSIVE là lớp khó nhất:** chỉ nhận đúng 48%; phần sai chia gần đều sang CLEAN (28%) và HATE (24%). OFFENSIVE giống CLEAN về độ dài và giống HATE về từ vựng thô tục (2.3).
2. **Nhầm OFFENSIVE ↔ HATE: 200 dòng.** Ranh giới giữa hai lớp nằm ở việc lời lẽ có *nhắm vào người/nhóm người* hay không, chứ không ở việc có từ tục. Bag-of-n-gram thấy từ nhưng không thấy đối tượng bị công kích.
3. **CLEAN → HATE: 306 dòng.** Đây là nguồn dương tính giả lớn nhất (precision HATE 0,53), và là cái giá của trọng số lớp cùng ngưỡng hạ thấp để tăng recall.
4. **Lỗi tăng đều theo độ dài:** câu dài (thường là HATE) có lập luận, mỉa mai và nhiều ý trái chiều, nên bag-of-n-gram làm loãng tín hiệu.
5. **100 dòng trùng văn bản với dữ liệu huấn luyện nhưng khác nhãn sai 82%.** Đây là nhiễu nhãn hoặc ca mơ hồ mà người gán nhãn cũng không thống nhất, và đặt ra trần điểm cho mọi mô hình chỉ dựa vào văn bản.

### 8.3 Đặc trưng đóng góp lớn nhất

Bảng `reports/results/stage6_top_features_masked.csv` liệt kê 25 n-gram có trọng số SVC lớn nhất cho mỗi lớp. Từ thuộc OFFENSIVE và HATE được che ký tự giữa; bản chưa che chỉ lưu cục bộ.

- **OFFENSIVE:** từ tục viết tắt và các dạng đã gộp ở bước chuẩn hóa (`đm`, `cc`, `cl`, `đ*o`), cùng các cụm cảm thán. Chuẩn hóa giúp các biến thể dồn vào cùng một đặc trưng mạnh, phù hợp với bước 2 của ablation (mục 7.4).
- **HATE:** từ chỉ người hoặc nhóm người kèm sắc thái hạ thấp (`lũ`, `c*n n*y`, `bò`) và từ miệt thị trí tuệ (`n*u`). Điều này khớp với định nghĩa HATE là *nhắm vào đối tượng*.
- **CLEAN:** có cụm `được vl`, tức một từ tục dùng làm trạng từ nhấn mạnh trong câu khen. Nhờ n-gram 2 từ, mô hình học được rằng từ tục không tự động làm câu độc hại.
- Trong OFFENSIVE có cụm `x*n q*ỳ`, thường dùng theo nghĩa **mỉa mai**. Mô hình bắt được mỉa mai đã thành công thức, nhưng không nhận ra mỉa mai không theo công thức.

### 8.4 Đọc lỗi thủ công: mỉa mai, ngữ cảnh mơ hồ và các nguyên nhân khác

Toàn bộ **923 dòng Test bị dự đoán sai** được đọc từng dòng và gán **một nguyên nhân chính** theo 8 loại dưới đây. Phân tích này thực hiện trên lỗi của mô hình **trước khi mở rộng từ điển** (Test Macro F1 0,661). Kết quả của nó là căn cứ cho cải tiến ở mục 7.8; mô hình cuối có 948 lỗi, trùng với 908 lỗi cũ. File gán nhãn có chứa bình luận thật nên chỉ lưu cục bộ (`artifacts/local_only/error_annotation.csv`); bảng tổng hợp không chứa văn bản nằm ở `reports/results/stage7_error_categories.csv`.

| Loại | Mô tả | Số lỗi | Tỷ lệ |
|---|---|---:|---:|
| T | Từ tục/nhạy cảm dùng **không nhằm xúc phạm** (nhấn mạnh, đùa, nghĩa đen như "chó", "bò", "lũ") | 196 | 21,2% |
| B | Ranh giới OFFENSIVE – HATE (cả hai đều độc hại, khác nhau ở việc có nhắm đối tượng hay không) | 180 | 19,5% |
| N | Nhãn gốc đáng ngờ hoặc không nhất quán | 131 | 14,2% |
| K | Khác (quá ngắn, quảng cáo rác, không dấu khó đọc, lỗi mô hình không rõ nguyên nhân) | 102 | 11,1% |
| V | Biến thể né kiểm duyệt hoặc viết không dấu **chưa được chuẩn hóa** | 90 | 9,8% |
| M | **Mỉa mai**, châm biếm, chơi chữ | 88 | 9,5% |
| C | **Thiếu ngữ cảnh** / mơ hồ (phụ thuộc bài đăng, video hoặc người được nhắc) | 71 | 7,7% |
| A | Độc hại ngầm, không có từ khóa (miệt thị bằng ẩn dụ, so sánh, hành động) | 65 | 7,0% |

**Phân bố theo cặp nhầm lẫn:**

| Loại | CLEAN→HATE | CLEAN→OFF | HATE→CLEAN | HATE→OFF | OFF→CLEAN | OFF→HATE |
|---|---:|---:|---:|---:|---:|---:|
| T | 113 | 83 | 0 | 0 | 0 | 0 |
| B | 0 | 0 | 0 | 86 | 0 | 94 |
| N | 45 | 28 | 9 | 3 | 42 | 4 |
| K | 45 | 46 | 3 | 0 | 8 | 0 |
| V | 1 | 2 | 42 | 0 | 45 | 0 |
| M | 40 | 4 | 26 | 0 | 12 | 6 |
| C | 41 | 6 | 10 | 0 | 14 | 0 |
| A | 0 | 0 | 53 | 0 | 12 | 0 |

**Nhận xét:**

1. **Dương tính giả (CLEAN bị gắn độc hại, 454 dòng) chủ yếu do từ khóa bị hiểu theo nghĩa xấu (loại T, 196 dòng).** Ví dụ điển hình là câu khen có từ tục làm trạng từ nhấn mạnh, câu đùa xưng "tao/mày", câu nói về con vật ("chó", "bò") hoặc dùng "bọn", "lũ" theo nghĩa trung tính. Mô hình n-gram thấy từ nhưng không thấy ý định. Đây là bằng chứng trực tiếp cho hạn chế "không hiểu ngữ cảnh" ở mục 9.
2. **Mỉa mai (M, 88 dòng) gây lỗi theo cả hai chiều.**
   - Câu châm biếm chính trị hoặc xã hội nhưng không có ý thù ghét bị gắn HATE (40 dòng), vì chúng chứa từ khóa chính trị nhạy cảm.
   - Ngược lại, câu khen giả, cảm ơn giả, chúc giả nhằm miệt thị lại bị coi là sạch (HATE→CLEAN 26 dòng), vì bề mặt câu toàn từ tích cực.
   - Mô hình chỉ bắt được các mẫu mỉa mai đã thành công thức (mục 8.3).
3. **Bỏ sót do biến thể chưa chuẩn hóa (V, 90 dòng), gần như toàn bộ là lỗi bỏ sót (HATE/OFF → CLEAN).** Có ba dạng:
   - Viết không dấu cả câu.
   - Gộp nhiều từ không có khoảng trắng (ví dụ `đuma`, `ochco`, `chếtluondi`).
   - Viết tắt và che ký tự chưa có trong từ điển (`clg`, `vđ`, `dell`, `ml`, `đ**`, `l*n`, mã chỉ người miền Nam "3/").

   Nhóm đã thử sửa loại lỗi này bằng cách mở rộng từ điển (mục 7.8), nhưng chỉ sửa được 4/90 lỗi. Phần lớn lỗi V là câu viết không dấu cả câu hoặc từ dính liền, cần cách xử lý khác (bỏ dấu, tách từ dính).
4. **Độc hại ngầm (A, 65 dòng)** phần lớn là HATE bị coi là sạch (53 dòng), còn lại là OFFENSIVE bị coi là sạch (12 dòng): miệt thị bằng so sánh, chửi bằng hành động ("bốc phân mà ăn"), quy chụp cả nhóm ("không có … nào tốt cả"). Câu không có từ tục nên TF-IDF không đủ tín hiệu.
5. **Nhãn đáng ngờ (N, 131 dòng – 14%).** Khi đọc, nhóm gặp **cùng một câu xuất hiện nhiều lần với nhãn khác nhau** và cùng một kiểu từ tục nhấn mạnh lúc được gán CLEAN, lúc OFFENSIVE. Khoảng 1/7 số lỗi vì vậy có thể bắt nguồn từ nhiễu nhãn. Câu trùng nhưng khác nhãn chỉ giải thích được một phần: Test có 100 dòng như vậy và mô hình sai 82 dòng (8.2).
6. **Ranh giới OFFENSIVE – HATE (B, 180 dòng)** là nhóm lỗi lớn thứ hai. Trong các câu này đều có lời lẽ xúc phạm; việc nó "nhắm vào người hay nhóm người" thường chỉ rõ khi biết đối tượng được nói tới (tên người được gắn thẻ, bài đăng gốc).
7. **Thiếu ngữ cảnh (C, 71 dòng)** chủ yếu là câu rất ngắn hoặc trả lời một bình luận khác, nên không thể phán đoán chỉ từ văn bản.

**Hướng xử lý rút ra:**

| Loại lỗi | Hướng xử lý |
|---|---|
| V | Mở rộng từ điển (đã thử ở 7.8, chỉ sửa 4/90 lỗi); tiếp theo là thêm n-gram ký tự trên văn bản đã bỏ dấu và tách từ dính liền |
| T, M, A, B | Cần biểu diễn có ngữ cảnh (PhoBERT/ViSoBERT) |
| N | Thống nhất nhãn trùng, hoặc dùng hàm mất mát chịu nhiễu |

**Kiểm tra độ tin cậy của cách phân loại:**

| Kiểm tra | Mẫu | Người gán | Khớp | Cohen's kappa |
|---|---|---|---:|---:|
| Nhất quán nội bộ | Mẫu 1: 100 lỗi ngẫu nhiên (`random_state=2026`) | Người gán ban đầu, gán lại lần hai, không xem nhãn lần một | 97/100 | 0,964 |
| **Độc lập giữa hai người** | Mẫu 2: 100 lỗi **khác** mẫu 1 (`random_state=2027`) | Lê Quang Tài, trên file chỉ có văn bản, đã xáo thứ tự | **83/100** | **0,801** |

Kết quả lưu ở `reports/results/stage7_error_sample_check.csv` (mẫu 1) và `stage7_error_sample_check_v2.csv` (mẫu 2); hai file chỉ chứa id, cặp nhầm lẫn và mã loại. Kappa 0,801 nằm ngay trên mốc 0,80, tức vừa chạm mức "gần như hoàn toàn" theo thang Landis & Koch [11]. Vì giá trị này sát ranh giới với mức "đáng kể" (0,61–0,80) và chỉ tính trên 100 lỗi, nhóm diễn giải nó một cách thận trọng.

*Quy trình:* lần gán độc lập đầu tiên của Tài làm trên mẫu 1. Kết quả đó bị loại, vì file mẫu 1 có lộ cột nhãn lần một và lần hai của người gán ban đầu. Mẫu 2 được tạo mới để không còn ảnh hưởng này.

Trên mẫu 2, mức đồng thuận khác nhau rõ giữa các loại:
- **Khớp hoàn toàn:** B (20/20) và T (15/15). Hai kết luận lớn nhất của phân tích (dương tính giả do từ nhạy cảm, nhầm OFFENSIVE ↔ HATE) vì vậy đáng tin cậy.
- **Kém tin cậy nhất là N (nhãn gốc đáng ngờ):** chỉ 11/17 dòng N của người gán ban đầu được Tài xếp N; N có mặt trong 10/17 dòng bất đồng (lẫn với A, B, V và K). Tỷ lệ "khoảng 14% lỗi do nhiễu nhãn" nên được hiểu là ước lượng thô.
- **K ↔ V (4 dòng):** câu viết không dấu bị một người xếp vào loại "khác", người kia xếp vào "biến thể chưa chuẩn hóa". Hai loại này cần định nghĩa chặt hơn.

**Giới hạn của phân tích:**
- Mỗi lỗi chỉ được gán một loại chính, trong khi nhiều câu có thể thuộc hai loại (ví dụ vừa mỉa mai vừa thiếu ngữ cảnh). Tỷ lệ vì vậy chỉ mang tính định hướng.
- Kappa giữa hai người đo độ tin cậy của cách phân loại; các câu thiếu ngữ cảnh hoặc nhãn gốc gây tranh cãi vẫn cần đối chiếu với bài đăng gốc.

---

## 9. Hạn chế và hướng phát triển

| Hạn chế | Hướng phát triển khả thi |
|---|---|
| Bag-of-n-gram không hiểu đối tượng bị nhắm tới, phủ định xa hay mỉa mai: nguồn chính của nhầm OFFENSIVE ↔ HATE | Fine-tune mô hình ngôn ngữ tiếng Việt tiền huấn luyện (PhoBERT [9], ViSoBERT) trên ViHSD |
| Đường cong học tập chưa bão hòa; OFFENSIVE chỉ có 1.606 mẫu | Thu thập hoặc gán nhãn thêm cho OFFENSIVE; tăng cường dữ liệu bằng biến thể teencode |
| Từ điển teencode viết tay (95 mục); mở rộng theo kết quả đọc lỗi chỉ sửa 4/90 lỗi loại V (7.8) | Thêm n-gram ký tự trên văn bản đã bỏ dấu; tách từ dính liền; khai thác tự động token hay gặp từ Train |
| Nhiễu nhãn: 292 dòng xung đột trong Train (298 sau chuẩn hóa), 80 văn bản xung đột Train–Test; loại N kém tin cậy khi đánh giá độc lập (8.4) | Thử huấn luyện bỏ các nhóm mâu thuẫn (chỉ trên Train), hoặc dùng hàm mất mát chịu nhiễu |
| Ngưỡng học bằng `StratifiedKFold` bên trong, không theo nhóm trùng, nên có thể hơi lạc quan | Dùng grouped CV bên trong `ThresholdAdjustedClassifier` |
| Lưới siêu tham số nhỏ, CV 3 fold để giữ thời gian chạy khoảng 15–30 phút | Random/Bayesian search rộng hơn khi có thêm thời gian tính toán |

**Ý nghĩa thực tế:**
- Với recall HATE 0,67 và recall OFFENSIVE 0,48, mô hình phù hợp làm **bộ lọc ưu tiên**: đẩy bình luận nghi vấn lên đầu hàng đợi của người kiểm duyệt. Nếu coi cả OFFENSIVE và HATE là cần xem trước, trên Test mô hình chọn ra 1.362 trong 6.680 bình luận (20,4%); phần này chứa 873 trong 1.132 bình luận độc hại (77,1%), và 64,1% số bình luận được chọn là độc hại thật.
- Mô hình không phù hợp để tự động xóa bình luận, vì 8,8% bình luận sạch bị gắn một trong hai nhãn độc hại, riêng nhãn HATE là 5,5%.

---

## 10. Tái lập kết quả

```powershell
python -m pip install -e .
python -m pip install -r requirements-dev.txt
python scripts/run_real_dataset_analysis.py   # khảo sát dữ liệu (tải ViHSD nếu chưa có)
python scripts/run_experiments.py             # toàn bộ thực nghiệm, khoảng 15–30 phút
python scripts/demo.py                        # demo phân loại bình luận nhập tay
python -m pytest -q tests                     # 47 kiểm thử
python scripts/tinh_kappa.py                  # độ đồng thuận phân loại lỗi (mẫu 2)
python scripts/doi_chieu_ly_thuyet.py         # lề SVM, lỗi chung khi bỏ phiếu, trọng số lớp, kiểm định t (khoảng 3 phút)
```

| File kết quả (`reports/results/`) | Nội dung |
|---|---|
| `stage1_feature_*.csv` | So sánh đặc trưng (CV từng fold, tóm tắt, Validation) |
| `stage2_tuning.csv` | Tìm kiếm lưới siêu tham số |
| `stage3_*.csv` | So sánh mô hình, ma trận nhầm lẫn Validation |
| `selection.json` | Cấu hình đã khóa trước khi chấm Test |
| `stage4_ablation.csv`, `stage4_learning_curve.csv`, `stage4_stability_*.csv` | Ablation, đường cong học tập, độ ổn định qua seed |
| `stage5_test_*.csv` | Kết quả Test |
| `stage6_*.csv` | Phân tích lỗi, đặc trưng quan trọng (đã che) |
| `stage7_error_categories.csv` | Kết quả đọc lỗi thủ công theo loại (không chứa văn bản) |
| `stage7_error_sample_check.csv`, `stage7_error_sample_check_v2.csv` | Kiểm tra độ tin cậy phân loại lỗi: mẫu 1 (nhất quán nội bộ), mẫu 2 (độc lập giữa hai người) |
| `stage8_svm_margin.csv`, `stage8_voting_errors.csv` | Bề rộng lề SVM theo C; tỷ lệ lỗi chung của các thành viên bỏ phiếu (`scripts/doi_chieu_ly_thuyet.py`) |
| `stage8_class_weight_*.csv`, `stage8_paired_tests.csv` | Bốn tổ hợp trọng số lớp và ngưỡng; kiểm định t bắt cặp (cùng script) |
| `run_manifest.json` | Revision dữ liệu, số dòng, tham số đã chọn |
| `figures/*.png` | Hình 3–9 |

---

## 11. Phân công và minh chứng đóng góp

| Thành viên | Phụ trách chính | Phần việc cụ thể trong lần hoàn thiện cuối |
|---|---|---|
| Hoàng Ngọc Tú | Lý thuyết Naive Bayes, Multinomial NB bằng NumPy, đánh giá và phân tích lỗi, tổng hợp báo cáo | Làm lại quy trình thực nghiệm và báo cáo; thực hành NB `alpha` và ngưỡng (nhật ký) |
| Lê Quang Tài | Pipeline tiền xử lý và TF-IDF, Logistic Regression và Linear SVM, cross-validation, script thực nghiệm | Mở rộng từ điển chuẩn hóa và kiểm thử (7.8); chạy lại thực nghiệm; gán nhãn độc lập mẫu 2 (8.4); thực hành đường cong kiểm định theo C |

Minh chứng: lịch sử commit trên GitHub và nhật ký theo ngày ở [`docs/NhatKy.md`](NhatKy.md).

## 12. Khai báo sử dụng AI

Theo quy định của học phần, chúng em khai báo có dùng công cụ AI tạo sinh để hỗ trợ viết mã. Các thành viên đã kiểm tra lại, hiểu và giải thích được toàn bộ mã nguồn và nội dung đã nộp.

Các số liệu và kết quả thực nghiệm trong báo cáo là trung thực, do chúng em thu được khi chạy mã nguồn của nhóm trên bộ dữ liệu ViHSD. Kết quả của mô hình cuối có thể chạy lại được từ mã nguồn này.

---

## Tài liệu tham khảo

[1] S. T. Luu, K. Van Nguyen, N. L.-T. Nguyen. *A Large-scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts.* IEA/AIE 2021, LNCS 12798, Springer, 2021. arXiv:2103.11528.
[2] C. D. Manning, P. Raghavan, H. Schütze. *Introduction to Information Retrieval*, chương 13: Text classification and Naive Bayes. Cambridge University Press, 2008.
[3] A. McCallum, K. Nigam. *A Comparison of Event Models for Naive Bayes Text Classification.* AAAI-98 Workshop on Learning for Text Categorization, 1998.
[4] J. D. M. Rennie, L. Shih, J. Teevan, D. R. Karger. *Tackling the Poor Assumptions of Naive Bayes Text Classifiers.* ICML 2003.
[5] F. Pedregosa et al. *Scikit-learn: Machine Learning in Python.* JMLR 12, 2011.
[6] R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, C.-J. Lin. *LIBLINEAR: A Library for Large Linear Classification.* JMLR 9, 2008.
[7] Z. C. Lipton, C. Elkan, B. Narayanaswamy. *Optimal Thresholding of Classifiers to Maximize F1 Measure.* ECML PKDD 2014.
[8] S. Wang, C. D. Manning. *Baselines and Bigrams: Simple, Good Sentiment and Topic Classification.* ACL 2012.
[9] D. Q. Nguyen, A. T. Nguyen. *PhoBERT: Pre-trained Language Models for Vietnamese.* Findings of EMNLP 2020.
[10] T. V. Trần. *PyVi: Python Vietnamese Core NLP Toolkit.* Phiên bản 0.1.1, 2021. https://github.com/trungtv/pyvi (truy cập 29/12/2026)
[11] J. R. Landis, G. G. Koch. *The Measurement of Observer Agreement for Categorical Data.* Biometrics 33(1), 1977.
[12] T. G. Dietterich. *Ensemble Methods in Machine Learning.* MCS 2000, LNCS 1857, Springer, 2000.
[13] K. Q. Tran, A. T. Nguyen, P. G. Hoang, C. D. Luu, T.-H. Do, K. Van Nguyen. *Vietnamese Hate and Offensive Detection using PhoBERT-CNN and Social Media Streaming Data.* Neural Computing and Applications 35(1), 2023. arXiv:2206.00524.
[14] X.-S. Vu, T. Vu, M.-V. Tran, T. Le-Cong, H. T. M. Nguyen. *HSD Shared Task in VLSP Campaign 2019: Hate Speech Detection for Social Good.* arXiv:2007.06493, 2020.
[15] S. T. Luu, H. P. Nguyen, K. Van Nguyen, N. L.-T. Nguyen. *Comparison Between Traditional Machine Learning Models And Neural Network Models For Vietnamese Hate Speech Detection.* IEEE RIVF 2020. arXiv:2002.00759.
[16] Nguyễn Tuấn Anh. *Bài giảng và mã nguồn môn Học máy.* 2026. https://github.com/ntanh80/machine-learning
[17] C. Nadeau, Y. Bengio. *Inference for the Generalization Error.* Machine Learning 52, 2003, tr. 239–281.
