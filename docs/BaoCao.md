# BÁO CÁO DỰ ÁN HỌC MÁY

## Phát hiện ngôn từ xúc phạm và thù ghét trong bình luận mạng xã hội tiếng Việt (ViHSD)

**Học phần:** Học máy – HK1 năm học 2026–2027
**Nhóm:** Hoàng Ngọc Tú, Lê Quang Tài
**Mã nguồn:** https://github.com/ngoctuls2005-dev/ViHSD_Project

Mọi số liệu trong báo cáo được sinh bằng hai lệnh `python scripts/run_real_dataset_analysis.py` và `python scripts/run_experiments.py` (cố định `random_state = 42`). Hai lần chạy độc lập trên máy của nhóm cho kết quả trùng khớp đến 4 chữ số thập phân. Bảng gốc nằm trong `reports/results/` (kết quả mô hình) và `artifacts/real_vihsd/` (khảo sát dữ liệu, chỉ lưu cục bộ).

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
| BKT3 | 3–6 Cải tiến, thuật toán khác, siêu tham số, ablation | 7.2–7.4 |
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

**Nhận xét dùng cho xây dựng mô hình:**
1. **HATE dài gần gấp đôi** hai lớp còn lại (trung vị 59 so với 31 ký tự) và chứa từ phủ định nhiều gần gấp đôi (16,9% so với 9,4%). Thù ghét thường là câu có lập luận ("không phải…", "chẳng ra gì…"). Vì vậy n-gram 2 từ có ích hơn chỉ dùng từ đơn.
2. **OFFENSIVE và CLEAN có độ dài gần như trùng nhau**, nên độ dài không giúp tách hai lớp này. Mô hình phải dựa vào từ vựng; đây là lý do OFFENSIVE là lớp khó nhất (mục 8).
3. **Từ vựng phân biệt rõ cho OFFENSIVE nhưng chồng lấn với lớp khác.** Trên Train, 20 n-gram từ đặc trưng nhất của OFFENSIVE có mặt trong 55,0% bình luận OFFENSIVE nhưng cũng có trong 17,5% bình luận các lớp khác. Với HATE, 20 n-gram đặc trưng có mặt trong 25,7% bình luận HATE và chỉ 1,3% ở lớp khác. Kết luận: một số từ tục rất đặc trưng cho OFFENSIVE nhưng cũng xuất hiện trong câu CLEAN (dùng để nhấn mạnh) và HATE. Mô hình tuyến tính có trọng số âm/dương theo ngữ cảnh n-gram sẽ phù hợp hơn luật từ khóa.
4. **Emoji giảm dần từ CLEAN (15,5%) sang HATE (6,6%).** n-gram ký tự giữ lại emoji như một tín hiệu, trong khi tách từ có thể làm mất.

### 2.4 Vấn đề chất lượng dữ liệu (định lượng)

| Vấn đề | Train | Validation | Test | Ghi chú |
|---|---:|---:|---:|---|
| Văn bản thiếu (NaN) | 2 | 0 | 0 | — |
| Văn bản rỗng | 0 | 0 | 0 | — |
| Nhãn thiếu hoặc ngoài {0, 1, 2} | 0 | 0 | 0 | — |
| Dòng trùng thừa (chuẩn hóa khoảng trắng, chữ hoa/thường) | 1.535 (6,4%) | 22 (0,8%) | — | Cùng nội dung xuất hiện nhiều lần |
| Dòng thuộc nhóm trùng có nhãn mâu thuẫn | 292 (1,2%) | 2 | — | Nhiễu nhãn |
| Chuỗi có ký tự lặp ≥ 3 lần | 3.731 (15,5%) | 423 | — | Kéo dài chữ, né kiểm duyệt |
| Dòng chứa teencode trong danh sách kiểm tra | 2.180 (9,1%) | 237 | — | Sai định dạng chính tả |
| Ngoại lai độ dài (quy tắc Tukey) | 1.837 (7,6%) | 217 | — | Dài nhất 20.816 ký tự |
| Mất cân bằng lớp (CLEAN : OFFENSIVE) | 12,4 : 1 | 10,3 : 1 | 12,5 : 1 | — |
| **Rò rỉ: văn bản dùng chung Train–Test** | 792 văn bản (857 dòng Train, 809 dòng Test) | | | 80 văn bản có nhãn khác nhau |
| Văn bản dùng chung Train–Validation | 322 | | | — |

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

Mọi quy tắc đều xác định sẵn, không học từ dữ liệu, nên áp dụng ở bước nào cũng không gây rò rỉ.

| Bước | Ví dụ | Số bình luận Train bị tác động |
|---|---|---:|
| Unicode NFC, chữ thường, gộp khoảng trắng | `Ko` → `ko` | hầu hết |
| Thay đường link bằng từ `url` | `www.…` → `url` | 19 |
| Gộp tiếng cười | `kkkk`, `hahaha` → `haha` | 413 |
| Bỏ dấu `*` chèn giữa chữ | `ng*u` → `ngu` | 20 |
| Nối chữ bị tách bằng dấu chấm/gạch | `đ.m`, `v-l` → `đm`, `vl` | 39 |
| Rút gọn chữ lặp từ 3 lần | `nguuuu` → `ngu` | 717 |
| Teencode, viết tắt (77 mục) | `ko`, `dc`, `vs`, `ntn` → `không`, `được`, `với`, `như thế nào` | 5.274 |
| Gộp biến thể từ tục về một dạng | `dm`, `đmm`, `dcm` → `đm` | (nằm trong dòng trên) |

Các token đa nghĩa như `t`, `m`, `a`, `e`, `bt` được cố ý giữ nguyên để tránh hiểu sai.

**So sánh trước – sau chuẩn hóa (Train):**

| Chỉ báo | Trước | Sau |
|---|---:|---:|
| Dòng chứa teencode trong danh sách kiểm tra | 2.180 | 0 |
| Chuỗi có ký tự lặp ≥ 3 lần | 3.731 | 3.110 (phần còn lại là dấu câu và emoji lặp, được giữ có chủ đích) |
| Dòng trùng thừa | 1.535 | 1.592 (chuẩn hóa làm lộ thêm 57 dòng trùng) |
| Văn bản dùng chung Train–Test | 792 | 803 |
| Tổng số ký tự | 1.185.168 | 1.166.001 |
| Dòng thay đổi | — | 21.493 (89,4%; chủ yếu do chuyển chữ thường) |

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
   - Test chỉ chấm **một lần** sau khi đã khóa cấu hình (`reports/results/selection.json` ghi `locked_before_test: true`).
2. **CV 3 fold trên Train, theo hai cách:**
   - `StratifiedKFold`: giữ tỷ lệ lớp ở mỗi fold.
   - `StratifiedGroupKFold`: các bình luận trùng nội dung (sau chuẩn hóa) luôn nằm cùng một fold, tránh mô hình được "nhắc bài". Số nhóm trùng bị tách qua fold được kiểm tra và bằng 0 ở mọi fold. **Mọi quyết định dùng grouped CV.**
   - Báo cáo mean ± std qua các fold.
3. **Quy tắc chọn:**
   - Biểu diễn đặc trưng và siêu tham số: Macro F1 grouped CV trên Train.
   - Mô hình cuối: Macro F1 trên Validation.
4. **Đánh giá cuối:** fit lại cấu hình đã khóa trên Train + Validation (26.720 dòng), chấm Test. Báo thêm điểm trên 5.766 dòng Test không trùng với dữ liệu huấn luyện.

Lý do dùng K-Fold có nhóm thay vì chỉ hold-out:
- Validation chỉ có 212 câu OFFENSIVE, nên một con số trên Validation có phương sai lớn. CV cho mean ± std ổn định hơn.
- 6,6% Train là văn bản trùng. Nếu không gom nhóm, CV sẽ lạc quan; điều này đo được ở mục 6.3, nơi grouped CV thấp hơn stratified CV.

---

## 5. Lựa chọn thuật toán và nguyên lý

### 5.1 Lý do lựa chọn

| Đặc điểm dữ liệu | Hệ quả | Thuật toán phù hợp |
|---|---|---|
| Văn bản, đặc trưng TF-IDF rất thưa, khoảng 450 nghìn chiều | Cần mô hình tuyến tính, nhanh, chịu được số chiều lớn | Naive Bayes, Logistic Regression, Linear SVM |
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
- **Linear SVM (`LinearSVC`):** với mỗi lớp (one-vs-rest), tìm siêu phẳng có lề lớn nhất, tối thiểu ½‖w‖² + C·Σ max(0, 1 − yᵢ wᵀxᵢ)². C cân bằng giữa lề rộng và lỗi trên tập huấn luyện.
- **`class_weight="balanced"`:** nhân lỗi của mỗi mẫu với n_mẫu / (n_lớp · n_mẫu_của_lớp). Lỗi trên OFFENSIVE vì vậy bị phạt nặng hơn khoảng 5 lần so với CLEAN.

### 5.4 Điều chỉnh ngưỡng quyết định

Theo [7], ngưỡng tối ưu F1 thường khác ngưỡng mặc định. Lớp `ThresholdAdjustedClassifier` (`src/vihsd/models.py`) hoạt động như sau:
1. Chạy CV 3 fold bên trong dữ liệu huấn luyện để lấy điểm quyết định out-of-fold.
2. Tìm độ lệch b cộng vào điểm của OFFENSIVE và HATE (độ lệch của CLEAN giữ bằng 0) để Macro F1 lớn nhất, bằng tìm kiếm tọa độ trên lưới.
3. Fit lại mô hình trên toàn bộ dữ liệu huấn luyện. Khi dự đoán, lấy argmax(điểm + b).

b > 0 tương đương với hạ ngưỡng để dự đoán lớp thiểu số. Ngưỡng không bao giờ được học từ Validation hay Test.

### 5.5 Phương pháp tổ hợp

`VotingClassifier` bỏ phiếu đa số (hard voting) giữa ba mô hình đã tinh chỉnh: Logistic Regression, Linear SVC và Multinomial NB.

---

## 6. Kết quả huấn luyện và đánh giá (BKT2)

### 6.1 Baseline

| Mô hình | Grouped CV Macro F1 | Validation Accuracy | Validation Macro F1 |
|---|---:|---:|---:|
| Dummy (lớp đa số) | 0,302 ± 0,000 | 0,820 | 0,300 |

Accuracy 82% nhưng Macro F1 chỉ 0,30, vì F1 của OFFENSIVE và HATE đều bằng 0. Đây là ví dụ cụ thể cho lý do không dùng Accuracy.

### 6.2 So sánh biểu diễn đặc trưng (grouped CV trên Train)

Tham số mặc định: NB α = 0,1; LR C = 4; SVC C = 0,5.

| Đặc trưng | MultinomialNB | Logistic Regression | Linear SVC |
|---|---:|---:|---:|
| `word_basic` | 0,440 ± 0,008 | 0,614 ± 0,001 | 0,611 ± 0,009 |
| `word` | 0,459 ± 0,008 | 0,634 ± 0,003 | 0,634 ± 0,009 |
| `char` | 0,568 ± 0,006 | 0,614 ± 0,001 | 0,636 ± 0,009 |
| **`combined`** | 0,555 ± 0,004 | **0,648 ± 0,001** | **0,646 ± 0,009** |

![Hình 3. So sánh đặc trưng](../reports/results/figures/feature_comparison.png)

*Hình 3.* Macro F1 (grouped CV, mean ± std) theo biểu diễn và mô hình.
- Chuẩn hóa teencode (`word_basic` → `word`) tăng khoảng 0,02 cho LR và SVC.
- n-gram ký tự giúp Naive Bayes nhiều nhất (+0,11 so với `word`).
- `combined` tốt nhất cho cả hai mô hình tuyến tính, nên được chọn theo quy tắc ở mục 4.

### 6.3 So sánh mô hình (đặc trưng `combined`, tham số đã tinh chỉnh ở 7.3)

| Mô hình | CV stratified | CV grouped | Train | Validation | F1 OFF (Val) | F1 HATE (Val) | Thời gian fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy | 0,302 ± 0,000 | 0,302 ± 0,000 | 0,302 | 0,300 | 0,000 | 0,000 | 3,7 |
| MultinomialNB (NumPy) | 0,619 ± 0,003 | 0,604 ± 0,004 | 0,943 | 0,604 | 0,341 | 0,548 | 3,7 |
| MultinomialNB (sklearn) | 0,619 ± 0,003 | 0,604 ± 0,004 | 0,943 | 0,604 | 0,341 | 0,548 | 3,4 |
| ComplementNB | 0,595 ± 0,006 | 0,580 ± 0,011 | 0,900 | 0,573 | 0,317 | 0,493 | 3,3 |
| BernoulliNB | 0,577 ± 0,009 | 0,568 ± 0,008 | 0,806 | 0,571 | 0,412 | 0,421 | 3,4 |
| Logistic Regression | 0,661 ± 0,009 | 0,648 ± 0,001 | 0,961 | 0,644 | 0,433 | 0,566 | 11,9 |
| Linear SVC | 0,658 ± 0,008 | 0,649 ± 0,011 | 0,973 | 0,647 | 0,425 | 0,579 | 6,1 |
| Voting (LR + SVC + NB) | 0,662 ± 0,009 | 0,653 ± 0,009 | 0,968 | 0,646 | 0,426 | 0,576 | 14,3 |
| MultinomialNB + ngưỡng | 0,594 ± 0,015 | 0,583 ± 0,009 | 0,958 | 0,595 | 0,321 | 0,535 | 5,0 |
| ComplementNB + ngưỡng | 0,613 ± 0,007 | 0,595 ± 0,010 | 0,912 | 0,600 | 0,349 | 0,532 | 4,8 |
| LR + ngưỡng | 0,663 ± 0,008 | 0,646 ± 0,005 | 0,960 | 0,653 | 0,462 | 0,564 | 33,8 |
| **Linear SVC + ngưỡng** | 0,661 ± 0,005 | 0,652 ± 0,008 | 0,960 | **0,662** | **0,469** | 0,579 | 9,5 |

Thời gian fit tính trên toàn Train, bao gồm cả phần TF-IDF (khoảng 3,3 s).

![Hình 4. So sánh mô hình](../reports/results/figures/model_comparison.png)

*Hình 4.* Grouped CV (xanh, mean ± std) và Validation (cam) của các mô hình. Mọi mô hình đều vượt baseline 0,30 một cách rõ rệt.

**Nhận xét:**
- **Mô hình tuyến tính vượt Naive Bayes khoảng 0,04–0,08 Macro F1.** Giả định độc lập của NB bị vi phạm nặng: một từ sinh ra nhiều n-gram ký tự chồng lấn, nên NB "đếm trùng" bằng chứng và cho xác suất quá tự tin. LR/SVC học trọng số kết hợp nên tự bù cho các đặc trưng tương quan.
- **Trong ba biến thể NB:**
  - Multinomial tốt nhất.
  - Bernoulli có recall OFFENSIVE cao nhất (0,50) nhưng precision thấp (0,35), vì nó coi mọi từ tục xuất hiện là bằng chứng ngang nhau, bất kể tần suất.
  - Complement không cải thiện trên dữ liệu này.
- **Bản NB tự cài đặt cho kết quả trùng khớp sklearn** ở mọi chỉ số.
- **Quá khớp:** Train Macro F1 0,94–0,97 so với CV/Validation khoảng 0,65 (chênh khoảng 0,3). Nguyên nhân là số chiều (khoảng 450 nghìn) lớn hơn rất nhiều so với số mẫu lớp thiểu số (1.606 OFFENSIVE): mô hình đủ sức ghi nhớ từng câu. Đường cong học tập ở 7.5 cho thấy đây là quá khớp do phương sai cao, và thêm dữ liệu vẫn có ích.
- **Grouped CV thấp hơn stratified CV khoảng 0,009–0,016** ở mọi mô hình. Đó là phần điểm "nhờ" văn bản trùng; nếu chỉ dùng stratified CV sẽ đánh giá quá cao.

### 6.4 Ma trận nhầm lẫn trên Validation

![Hình 5. Ma trận nhầm lẫn Validation](../reports/results/figures/confusion_validation.png)

*Hình 5.* Mỗi ô ghi số lượng và tỷ lệ theo hàng (recall). Với mô hình được chọn, phần lớn lỗi của OFFENSIVE là bị đoán thành CLEAN hoặc HATE. Lỗi của CLEAN chủ yếu là bị đoán thành HATE.

---

## 7. Tối ưu hóa và cải tiến (BKT3)

### 7.1 Hạn chế của mô hình ban đầu và giải pháp

Mô hình ban đầu là Linear SVC trên `word_basic` với tham số mặc định: Validation Macro F1 0,620, F1 OFFENSIVE 0,348.

| # | Hạn chế (bằng chứng) | Giải pháp | Cơ sở lý thuyết | Kết quả (7.4) |
|---|---|---|---|---|
| 1 | Biến thể chính tả và teencode làm phân mảnh từ vựng: 9,1% dòng có teencode, 15,5% có ký tự lặp | Chuẩn hóa bằng quy tắc (3.2) | Gộp biến thể về một đặc trưng, tăng tần suất và giảm độ thưa | Grouped CV +0,022 |
| 2 | Từ viết sai, thiếu dấu, chưa có trong từ điển | n-gram ký tự (2–5) | Biểu diễn dưới mức từ, bền với lỗi chính tả [8] | Grouped CV +0,013, Validation +0,026 |
| 3 | Recall OFFENSIVE chỉ 0,35; lỗi dồn vào OFFENSIVE → CLEAN | Hạ ngưỡng cho lớp thiểu số, học từ out-of-fold | Ngưỡng tối ưu F1 khác ngưỡng 0 mặc định [7] | Recall OFF 0,354 → 0,467; F1 OFF +0,044 |
| 4 | Quá khớp (Train 0,98, CV 0,61) | Tinh chỉnh độ mạnh điều chuẩn C | C nhỏ thì điều chuẩn mạnh hơn | Grouped CV +0,002 (không đáng kể) |
| 5 | NB với α = 1 sập về mức baseline (0,32) | Tinh chỉnh α | α phải tương xứng với độ lớn giá trị TF-IDF | 0,319 → 0,604 |
| 6 | Mỗi mô hình riêng lẻ có lỗi khác nhau | Voting LR + SVC + NB | Tổ hợp giảm phương sai nếu các thành viên ít tương quan | Không cải thiện trên Validation (7.2) |

### 7.2 Thử nghiệm thuật toán và cấu hình khác

Ngoài LR và SVM, nhóm thử Bernoulli NB, Complement NB, Voting và các bản có điều chỉnh ngưỡng (bảng 6.3).

**Voting không giúp:** grouped CV 0,653 so với 0,649 của SVC, nhưng Validation 0,646 so với 0,647. LR và SVC cùng là mô hình tuyến tính trên cùng đặc trưng nên dự đoán gần như trùng nhau; NB yếu hơn hẳn. Bỏ phiếu giữa các thành viên tương quan cao không giảm được lỗi.

### 7.3 Tối ưu hóa siêu tham số

Tìm kiếm lưới (Grid Search) bằng grouped CV 3 fold trên Train, đặc trưng `combined`. Validation và Test không tham gia.

| Mô hình | Không gian tìm kiếm | Tốt nhất | Grouped CV Macro F1 |
|---|---|---|---:|
| MultinomialNB | α ∈ {0,01; 0,03; 0,1; 0,3; 1} | α = 0,03 | 0,604 ± 0,004 |
| ComplementNB | α ∈ {0,03; 0,1; 0,3; 1} | α = 0,1 | 0,580 ± 0,011 |
| BernoulliNB | α ∈ {0,01; 0,03; 0,1; 0,3} | α = 0,01 | 0,568 ± 0,008 |
| Logistic Regression | C ∈ {1; 4; 16} | C = 4 | 0,648 ± 0,001 |
| Linear SVC | C ∈ {0,1; 0,3; 1} | C = 0,3 | 0,649 ± 0,011 |

Với MultinomialNB, Macro F1 theo α:

| α | 1 | 0,3 | 0,1 | 0,03 | 0,01 |
|---|---:|---:|---:|---:|---:|
| Macro F1 | 0,319 | 0,409 | 0,555 | 0,604 | 0,602 |

Giá trị TF-IDF mỗi ô thường nhỏ hơn 1, nên α = 1 lấn át số đếm thật: mọi P(w | c) gần đều nhau và tiên nghiệm P(CLEAN) quyết định tất cả. Đây chính là lỗi "Naive Bayes sập về baseline" ở phiên bản trước của dự án.

Lưới của LR và SVC đã có cực đại nằm bên trong lưới (C = 4 và C = 0,3 không ở biên), nên không cần mở rộng thêm.

### 7.4 Ablation: đóng góp của từng thay đổi

Mọi dòng dùng cùng Train, cùng 3 fold grouped CV (seed 42), cùng Validation và cùng chỉ số Macro F1. Mỗi bước thêm một thay đổi vào bước trước.

| Bước | Grouped CV | Validation | Δ Validation | F1 OFF (Val) | F1 HATE (Val) |
|---|---:|---:|---:|---:|---:|
| 0. Baseline lớp đa số | 0,302 ± 0,000 | 0,300 | — | 0,000 | 0,000 |
| 1. Linear SVC, chuẩn hóa tối thiểu, n-gram từ | 0,611 ± 0,009 | 0,620 | +0,320 | 0,348 | 0,580 |
| 2. + chuẩn hóa teencode, né kiểm duyệt | 0,634 ± 0,009 | 0,624 | +0,003 | 0,359 | 0,576 |
| 3. + n-gram ký tự (`combined`) | 0,646 ± 0,009 | 0,649 | +0,026 | 0,422 | 0,586 |
| 4. + tinh chỉnh C (0,5 → 0,3) | 0,649 ± 0,011 | 0,647 | −0,002 | 0,425 | 0,579 |
| 5. + điều chỉnh ngưỡng | **0,652 ± 0,008** | **0,662** | +0,014 | **0,469** | 0,579 |

![Hình 6. Ablation](../reports/results/figures/ablation.png)

*Hình 6.* Từ cấu hình ban đầu đến cấu hình cuối, grouped CV tăng 0,041 và Validation tăng 0,042.
- Trên grouped CV, đóng góp lớn nhất là chuẩn hóa teencode (+0,022) và n-gram ký tự (+0,013).
- Trên Validation, đóng góp lớn nhất là n-gram ký tự và điều chỉnh ngưỡng.
- Tinh chỉnh C gần như không đổi kết quả, vì vùng C ∈ [0,1; 1] khá phẳng.
- Toàn bộ phần tăng nằm ở OFFENSIVE (F1 +0,12); HATE gần như không đổi.

### 7.5 Đường cong học tập

![Hình 7. Đường cong học tập](../reports/results/figures/learning_curve.png)

*Hình 7.* Linear SVC + ngưỡng, grouped CV; mỗi điểm là trung bình 3 fold, dải màu là ± std.

| Số bình luận huấn luyện | 1.603 | 4.008 | 8.016 | 12.023 | 16.032 |
|---|---:|---:|---:|---:|---:|
| Train Macro F1 | 0,987 | 0,981 | 0,977 | 0,971 | 0,966 |
| CV Macro F1 | 0,560 ± 0,023 | 0,602 ± 0,010 | 0,624 ± 0,003 | 0,644 ± 0,007 | 0,652 ± 0,008 |

**Nhận xét:**
- Khoảng cách Train – CV rất lớn (khoảng 0,31) và thu hẹp chậm. Mô hình ở chế độ **phương sai cao**, không phải chưa khớp.
- Đường CV vẫn đi lên ở điểm cuối (+0,008 khi tăng từ 12 nghìn lên 16 nghìn mẫu). Vì vậy **thêm dữ liệu gán nhãn vẫn giúp**, nhất là cho OFFENSIVE.
- Độ lệch chuẩn giảm từ 0,023 xuống khoảng 0,008 khi tăng dữ liệu, tức mô hình ổn định hơn.

### 7.6 Khả năng tổng quát hóa và độ ổn định

**Độ ổn định qua các lần chạy:** grouped CV lặp lại với 5 seed × 3 fold = 15 lần đánh giá cho mỗi mô hình.

| Mô hình | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Linear SVC + ngưỡng (được chọn) | 0,655 | 0,007 | 0,644 | 0,672 |
| Linear SVC | 0,652 | 0,007 | 0,642 | 0,666 |
| Logistic Regression | 0,655 | 0,005 | 0,645 | 0,665 |

![Hình 8. Độ ổn định](../reports/results/figures/stability.png)

*Hình 8.* Ba mô hình tuyến tính mạnh nhất **ngang nhau** về Macro F1 trung bình (chênh dưới 0,003, nhỏ hơn std khoảng 0,006). Logistic Regression ổn định nhất (std nhỏ nhất).

**So sánh các tầng đánh giá của mô hình cuối:**

| Tầng | Macro F1 |
|---|---:|
| Grouped CV (Train, seed 42) | 0,652 ± 0,008 |
| Grouped CV (5 seed) | 0,655 ± 0,007 |
| Validation | 0,662 |
| **Test chính thức** | **0,661** |
| Test bỏ dòng trùng với dữ liệu huấn luyện | 0,659 |

Test khớp với Validation và nằm trong khoảng 1 std của CV. Như vậy không có dấu hiệu "khớp" vào Validation khi chọn mô hình. Bỏ các dòng trùng chỉ làm giảm 0,002, nghĩa là kết quả không dựa vào việc nhớ văn bản đã thấy.

### 7.7 Lựa chọn mô hình cuối

**Mô hình cuối:** Linear SVC (C = 0,3, `class_weight="balanced"`) + điều chỉnh ngưỡng, đặc trưng `combined`.
- Quy tắc chọn: Validation Macro F1 cao nhất (0,662).
- Khi fit trên Train, độ lệch học được là b = [0; 0,39; 0,22]. Mô hình cuối học lại độ lệch trên Train + Validation theo cùng cách.

| Tiêu chí | Linear SVC + ngưỡng | LR + ngưỡng | MultinomialNB |
|---|---|---|---|
| Macro F1 (Validation / 5 seed) | 0,662 / 0,655 | 0,653 / – | 0,604 / – |
| F1 OFFENSIVE (Validation) | **0,469** | 0,462 | 0,341 |
| Độ ổn định (std 5 seed) | 0,007 | – (LR gốc 0,005) | – |
| Thời gian fit | 9,5 s | 33,8 s | 3,7 s |
| Diễn giải | Trọng số tuyến tính theo n-gram | Trọng số tuyến tính, có xác suất | Xác suất có điều kiện theo từ |

**Lý do chọn:**
- F1 OFFENSIVE cao nhất, đúng với mục tiêu không bỏ sót.
- Nhanh hơn LR + ngưỡng khoảng 3,5 lần.
- Diễn giải được qua trọng số (mục 8.3).

**Điểm trung thực cần nêu:** trên 5 seed, ưu thế so với LR không có ý nghĩa thống kê. Nếu cần xác suất đã hiệu chỉnh (ví dụ để xếp hạng bình luận cho người kiểm duyệt), Logistic Regression là lựa chọn tương đương.

---

## 8. Kết quả cuối trên Test và phân tích lỗi

### 8.1 Kết quả Test

| Tập | Dòng | Accuracy | Macro F1 | F1 CLEAN | F1 OFFENSIVE | F1 HATE |
|---|---:|---:|---:|---:|---:|---:|
| Test chính thức | 6.680 | 0,862 | **0,661** | 0,933 | 0,455 | 0,595 |
| Test bỏ dòng trùng | 5.766 | 0,855 | 0,659 | 0,929 | 0,450 | 0,599 |

| Lớp | Precision | Recall |
|---|---:|---:|
| CLEAN | 0,949 | 0,918 |
| OFFENSIVE | 0,445 | 0,466 |
| HATE | 0,540 | 0,663 |

So với baseline (Macro F1 0,30), mô hình cuối tăng 0,36. Để tham khảo, bài báo gốc của ViHSD [1] báo Macro F1 trên Test là 62,69% cho mô hình tốt nhất (BERT đa ngôn ngữ), 61,11% cho Text-CNN và 60,47% cho GRU. Mô hình tuyến tính của nhóm đạt 66,1%. Hai kết quả khác nhau về tiền xử lý và cấu hình huấn luyện, nên đây chỉ là tham khảo, không phải so sánh chặt. Kết quả này cũng cho thấy chuẩn hóa teencode và n-gram ký tự là những cải tiến có giá trị với dữ liệu mạng xã hội tiếng Việt.

### 8.2 Lỗi theo lớp và theo nhóm

![Hình 9. Ma trận nhầm lẫn Test](../reports/results/figures/confusion_test.png)

*Hình 9.* Ma trận nhầm lẫn trên Test.

| Nhãn thật → Dự đoán | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN (5.548) | **5.094** | 169 (3,0%) | 285 (5,1%) |
| OFFENSIVE (444) | 133 (30,0%) | **207** | 104 (23,4%) |
| HATE (688) | 143 (20,8%) | 89 (12,9%) | **456** |

| Nhóm dữ liệu Test | Dòng | Tỷ lệ lỗi |
|---|---:|---:|
| 0–5 từ | 2.065 | 8,4% |
| 6–10 từ | 2.171 | 12,2% |
| 11–20 từ | 1.611 | 16,5% |
| 21–40 từ | 619 | 24,9% |
| > 40 từ | 214 | 29,9% |
| Không trùng dữ liệu huấn luyện | 5.766 | 14,5% |
| Trùng dữ liệu huấn luyện, cùng nhãn | 814 | 0,7% |
| Trùng dữ liệu huấn luyện, **khác nhãn** | 100 | **83,0%** |

**Nhận xét:**
1. **OFFENSIVE là lớp khó nhất:** chỉ nhận đúng 47%; phần sai chia gần đều sang CLEAN (30%) và HATE (23%). OFFENSIVE giống CLEAN về độ dài và giống HATE về từ vựng thô tục (2.3).
2. **Nhầm OFFENSIVE ↔ HATE: 193 dòng.** Ranh giới giữa hai lớp nằm ở việc lời lẽ có *nhắm vào người/nhóm người* hay không, chứ không ở việc có từ tục. Bag-of-n-gram thấy từ nhưng không thấy đối tượng bị công kích.
3. **CLEAN → HATE: 285 dòng.** Đây là nguồn dương tính giả lớn nhất (precision HATE 0,54), và là cái giá của trọng số lớp cùng ngưỡng hạ thấp để tăng recall.
4. **Lỗi tăng đều theo độ dài:** câu dài (thường là HATE) có lập luận, mỉa mai và nhiều ý trái chiều, nên bag-of-n-gram làm loãng tín hiệu.
5. **100 dòng trùng văn bản với dữ liệu huấn luyện nhưng khác nhãn sai 83%.** Đây là nhiễu nhãn hoặc ca mơ hồ mà người gán nhãn cũng không thống nhất, và đặt ra trần điểm cho mọi mô hình chỉ dựa vào văn bản.

### 8.3 Đặc trưng đóng góp lớn nhất

Bảng `reports/results/stage6_top_features_masked.csv` liệt kê 25 n-gram có trọng số SVC lớn nhất cho mỗi lớp. Từ thuộc OFFENSIVE và HATE được che ký tự giữa; bản chưa che chỉ lưu cục bộ.

- **OFFENSIVE:** từ tục viết tắt và các dạng đã gộp ở bước chuẩn hóa (`đm`, `cc`, `cl`, `đ*o`), cùng các cụm cảm thán. Chuẩn hóa giúp các biến thể dồn vào cùng một đặc trưng mạnh, phù hợp với ablation bước 2.
- **HATE:** từ chỉ người hoặc nhóm người kèm sắc thái hạ thấp (`lũ`, `c*n n*y`, `bò`) và từ miệt thị trí tuệ (`n*u`). Điều này khớp với định nghĩa HATE là *nhắm vào đối tượng*.
- **CLEAN:** có cụm `được vl`, tức một từ tục dùng làm trạng từ nhấn mạnh trong câu khen. Nhờ n-gram 2 từ, mô hình học được rằng từ tục không tự động làm câu độc hại.
- Trong OFFENSIVE có cụm `x*n q*ỳ`, thường dùng theo nghĩa **mỉa mai**. Mô hình bắt được mỉa mai đã thành công thức, nhưng không nhận ra mỉa mai không theo công thức.

### 8.4 Đọc lỗi thủ công: mỉa mai, ngữ cảnh mơ hồ và các nguyên nhân khác

Toàn bộ **923 dòng Test bị dự đoán sai** được đọc từng dòng và gán **một nguyên nhân chính** theo 8 loại dưới đây. File gán nhãn có chứa bình luận thật nên chỉ lưu cục bộ (`artifacts/local_only/error_annotation.csv`); bảng tổng hợp không chứa văn bản nằm ở `reports/results/stage7_error_categories.csv`.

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

   Đây là lỗi **có thể sửa được** bằng cách mở rộng từ điển teencode và thêm bước bỏ dấu.
4. **Độc hại ngầm (A, 65 dòng)** gần như toàn bộ là HATE bị coi là sạch: miệt thị bằng so sánh, chửi bằng hành động ("bốc phân mà ăn"), quy chụp cả nhóm ("không có … nào tốt cả"). Câu không có từ tục nên TF-IDF không đủ tín hiệu.
5. **Nhãn đáng ngờ (N, 131 dòng – 14%).** Khi đọc, nhóm gặp **cùng một câu xuất hiện nhiều lần với nhãn khác nhau** và cùng một kiểu từ tục nhấn mạnh lúc được gán CLEAN, lúc OFFENSIVE. Kết hợp với số liệu ở 8.2 (nhóm trùng khác nhãn sai 83%), có thể ước lượng khoảng 1/7 số lỗi là do nhiễu nhãn chứ không phải do mô hình.
6. **Ranh giới OFFENSIVE – HATE (B, 180 dòng)** là nhóm lỗi lớn thứ hai. Trong các câu này đều có lời lẽ xúc phạm; việc nó "nhắm vào người hay nhóm người" thường chỉ rõ khi biết đối tượng được nói tới (tên người được gắn thẻ, bài đăng gốc).
7. **Thiếu ngữ cảnh (C, 71 dòng)** chủ yếu là câu rất ngắn hoặc trả lời một bình luận khác, nên không thể phán đoán chỉ từ văn bản.

**Hướng xử lý rút ra:**

| Loại lỗi | Hướng xử lý |
|---|---|
| V | Mở rộng từ điển teencode và thêm bản n-gram ký tự đã bỏ dấu. Có thể làm ngay; ước tính tác động tối đa khoảng 90 lỗi (9,8%) |
| T, M, A, B | Cần biểu diễn có ngữ cảnh (PhoBERT/ViSoBERT) |
| N | Thống nhất nhãn trùng, hoặc dùng hàm mất mát chịu nhiễu |

**Giới hạn của phân tích:**
- Mỗi lỗi được gán đúng một loại do một người đọc; nhiều câu có thể thuộc hai loại (ví dụ vừa mỉa mai vừa thiếu ngữ cảnh), nên tỷ lệ chỉ mang tính định hướng.
- Việc gán nhãn được thực hiện với sự hỗ trợ của công cụ AI (mục 12). Nhóm cần kiểm tra lại một mẫu ngẫu nhiên trước khi dùng số liệu này để kết luận.

---

## 9. Hạn chế và hướng phát triển

| Hạn chế | Hướng phát triển khả thi |
|---|---|
| Bag-of-n-gram không hiểu đối tượng bị nhắm tới, phủ định xa hay mỉa mai: nguồn chính của nhầm OFFENSIVE ↔ HATE | Fine-tune mô hình ngôn ngữ tiếng Việt tiền huấn luyện (PhoBERT [9], ViSoBERT) trên ViHSD |
| Đường cong học tập chưa bão hòa; OFFENSIVE chỉ có 1.606 mẫu | Thu thập hoặc gán nhãn thêm cho OFFENSIVE; tăng cường dữ liệu bằng biến thể teencode |
| Từ điển teencode viết tay (77 mục); 90 lỗi Test (9,8%) do biến thể chưa chuẩn hóa (8.4) | Tự động khai thác token hay gặp chưa có dấu từ Train; thêm bản bỏ dấu của n-gram ký tự |
| Nhiễu nhãn: 292 dòng xung đột trong Train, 80 văn bản xung đột Train–Test | Thử huấn luyện bỏ các nhóm mâu thuẫn (chỉ trên Train), hoặc dùng hàm mất mát chịu nhiễu |
| Ngưỡng học bằng `StratifiedKFold` bên trong, không theo nhóm trùng, nên có thể hơi lạc quan | Dùng grouped CV bên trong `ThresholdAdjustedClassifier` |
| Lưới siêu tham số nhỏ, CV 3 fold để giữ thời gian chạy khoảng 17 phút | Random/Bayesian search rộng hơn khi có thêm thời gian tính toán |

**Ý nghĩa thực tế:**
- Với recall HATE 0,66 và recall OFFENSIVE 0,47, mô hình phù hợp làm **bộ lọc ưu tiên**: đẩy bình luận nghi vấn lên đầu hàng đợi của người kiểm duyệt.
- Mô hình không phù hợp để tự động xóa bình luận, vì khoảng 5% bình luận sạch bị gắn nhầm là HATE.

---

## 10. Tái lập kết quả

```powershell
python -m pip install -e .
python -m pip install -r requirements-dev.txt
python scripts/run_real_dataset_analysis.py   # khảo sát dữ liệu (tải ViHSD nếu chưa có)
python scripts/run_experiments.py             # toàn bộ thực nghiệm, khoảng 15–30 phút
python scripts/demo.py                        # demo phân loại bình luận nhập tay
python -m pytest -q tests                     # 38 kiểm thử
```

| File kết quả (`reports/results/`) | Nội dung |
|---|---|
| `stage1_feature_*.csv` | So sánh đặc trưng (CV từng fold, tóm tắt, Validation) |
| `stage2_tuning.csv` | Tìm kiếm lưới siêu tham số |
| `stage3_model_*.csv` | So sánh mô hình, ma trận nhầm lẫn Validation |
| `selection.json` | Cấu hình đã khóa trước khi chấm Test |
| `stage4_ablation.csv`, `stage4_learning_curve.csv`, `stage4_stability_*.csv` | Ablation, đường cong học tập, độ ổn định qua seed |
| `stage5_test_*.csv` | Kết quả Test |
| `stage6_*.csv` | Phân tích lỗi, đặc trưng quan trọng (đã che) |
| `stage7_error_categories.csv` | Kết quả đọc lỗi thủ công theo loại (không chứa văn bản) |
| `run_manifest.json` | Revision dữ liệu, số dòng, tham số đã chọn |
| `figures/*.png` | Hình 3–9 |

---

## 11. Phân công và minh chứng đóng góp

| Thành viên | Phụ trách chính (theo phân công) | Minh chứng hiện có |
|---|---|---|
| Hoàng Ngọc Tú | Lý thuyết Naive Bayes, Multinomial NB bằng NumPy, đánh giá và phân tích lỗi, tổng hợp báo cáo | Toàn bộ commit trên GitHub (tài khoản `Chidosida`); tự báo cáo thực hành ngày 2026-10-29 và 2026-11-11 |
| Lê Quang Tài | Pipeline tiền xử lý và TF-IDF, Logistic Regression và Linear SVM, cross-validation, script chạy thực nghiệm | Tự báo cáo thực hành ngày 2026-10-29 và 2026-11-11, được ghi lại qua commit của nhóm; chưa có commit từ tài khoản riêng |

Nhật ký công việc theo ngày: [`docs/NhatKy.md`](NhatKy.md). Minh chứng gốc là lịch sử commit trên GitHub.

## 12. Khai báo sử dụng AI

Nhóm có sử dụng công cụ AI tạo sinh (Codex, Claude) để hỗ trợ viết mã, viết kiểm thử, soạn thảo tài liệu và gán loại nguyên nhân cho các lỗi dự đoán ở mục 8.4. Mọi số liệu trong báo cáo được sinh bằng mã trong repository, chạy trên máy của nhóm với dữ liệu ViHSD thật. Các thành viên chịu trách nhiệm kiểm tra, hiểu và giải thích toàn bộ mã nguồn và nội dung đã nộp.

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
[10] T. V. Trần. *PyVi: Python Vietnamese Core NLP Toolkit.* https://github.com/trungtv/pyvi
