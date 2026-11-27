# Hướng dẫn và Danh sách câu hỏi vấn đáp cho Lê Quang Tài

Tài liệu này được biên soạn để chuẩn bị cho buổi vấn đáp bảo vệ đồ án/bài kiểm tra dự án ViHSD. Tài cần nắm vững các nguyên lý, công thức toán học và giải thích bản chất kỹ thuật mà không cần nhìn tài liệu.

---

## 1. Pipeline & Rò rỉ dữ liệu (Data Leakage)

### Câu hỏi 1: Vì sao TF-IDF phải được `fit` trong từng fold? Nếu `fit` trên toàn bộ Train trước khi chia fold thì sai ở đâu?
- **Bản chất của TF-IDF:** TF-IDF học hai thống kê từ ngữ liệu huấn luyện:
  1. Bảng từ vựng (`vocabulary_`): danh sách các n-gram xuất hiện thỏa mãn điều kiện tần số (`min_df`, `max_df`).
  2. Tần suất nghịch đảo tài liệu ($IDF$):
     $$\text{IDF}(t) = \ln \frac{1 + N}{1 + \text{DF}(t)} + 1$$
     trong đó $N$ là tổng số văn bản, $\text{DF}(t)$ là số văn bản chứa từ $t$.
- **Bản chất của lỗi Data Leakage:**
  - Nếu gọi `fit` trên toàn bộ tập Train trước khi chia fold: tập con validation của mỗi fold ($D_{\text{val}}^{(k)}$) đã bị vectorizer "nhìn thấy trước". Từ vựng của tập validation đã được đưa vào từ điển, và tần suất $\text{DF}(t)$ phản ánh toàn bộ tập chứ không phải chỉ tập con huấn luyện.
  - Hậu quả: Điểm kiểm định chéo (CV score) bị lạc quan giả tạo (optimistic bias), vì mô hình kiểm tra trên dữ liệu mà vectorizer đã biết trước phân bố thống kê.
- **Giải pháp kỹ thuật của dự án:**
  - Sử dụng `Pipeline` của scikit-learn (`build_text_pipeline`), đặt `TfidfVectorizer` ở bước đầu.
  - Khi chạy CV (`StratifiedGroupKFold`), chỉ gọi `pipeline.fit()` trên tập train của từng fold; tập validation của fold đó chỉ được biến đổi qua `pipeline.transform()`.

---

## 2. Chiến lược Cross-Validation

### Câu hỏi 2: `StratifiedGroupKFold` khác `StratifiedKFold` thế nào? Vì sao grouped CV thấp hơn khoảng 0,01?
- **Khác biệt cốt lõi:**
  - `StratifiedKFold`: Chỉ đảm bảo tỷ lệ nhãn giữa các fold giống với toàn bộ dữ liệu (bảo toàn phân bố lớp). Tuy nhiên, các dòng dữ liệu được phân chia ngẫu nhiên độc lập.
  - `StratifiedGroupKFold`: Vừa bảo toàn phân bố nhãn, vừa tuân thủ **ràng buộc nhóm**: mọi mẫu có cùng `group_id` (trong ViHSD là các bình luận trùng hệt nhau về nội dung văn bản) **bắt buộc phải nằm trọn trong cùng một fold**.
- **Vì sao grouped CV thấp hơn thông thường khoảng 0,01?**
  - Dữ liệu mạng xã hội ViHSD có tới **1.594 dòng trùng lặp** trong tập Train sau chuẩn hóa (chiếm ~6,6%, do spam, khẩu hiệu, lặp lại).
  - Với `StratifiedKFold` thông thường, các dòng trùng bị phân tán vào cả tập Train và Validation của cùng một fold. Mô hình tuyến tính TF-IDF chỉ việc "học vẹt" (memorization) văn bản đã thấy để gán đúng nhãn ở Validation, làm điểm CV bị thổi phồng.
  - `StratifiedGroupKFold` chặn đứng hiện tượng rò rỉ này: tập validation của mỗi fold là những văn bản mới. Do không còn hiện tượng học vẹt dòng trùng, Macro F1 giảm khoảng 0,005–0,01 (Linear SVC: 0,660 → 0,653; Linear SVC + ngưỡng: 0,665 → 0,661).
  - Điểm grouped CV này phản ánh trung thực hơn năng lực tổng quát hóa và khớp với kết quả trên tập Test (mô hình cuối: grouped CV 0,661 ± 0,006, Test 0,659).

---

## 3. Siêu tham số điều chuẩn $C$

### Câu hỏi 3: Vai trò của $C$ trong Logistic Regression và Linear SVM. Vì sao $C = 0,3$ tốt hơn $C = 1$?
- **Ý nghĩa toán học của $C$:**
  - Trong bài toán Soft-margin Linear SVM:
    $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^n \xi_i \quad \text{s.t.} \quad y_i(\mathbf{w}^T \mathbf{x}_i + b) \ge 1 - \xi_i, \; \xi_i \ge 0$$
  - $C$ là hệ số cân bằng (trade-off) giữa **độ rộng của lề** ($\frac{2}{\|\mathbf{w}\|}$, phạt qua $\frac{1}{2}\|\mathbf{w}\|^2$) và **tổng mức độ vi phạm lề/lỗi phân loại** ($C \sum \xi_i$).
  - Trong Logistic Regression, $C = \frac{1}{\lambda}$ là nghịch đảo của hệ số điều chuẩn $L_2$.
- **Ảnh hưởng thực nghiệm:**
  - Kết quả tìm kiếm lưới chính thức (`reports/results/stage2_tuning.csv`, grouped CV, đặc trưng `combined`):

    | C | Train Macro F1 | Grouped CV Macro F1 |
    |---|---:|---:|
    | 0,1 | 0,932 | 0,651 ± 0,002 |
    | **0,3** | 0,976 | **0,653 ± 0,002** |
    | 1,0 | 0,984 | 0,649 ± 0,002 |

  - Khi $C$ nhỏ ($C = 0,1$): điều chuẩn mạnh, mô hình ưu tiên lề rộng, chấp nhận nhiều điểm vi phạm, nên Train thấp hơn và CV giảm nhẹ (hơi chưa khớp).
  - Khi $C$ lớn: phạt nặng các biến bù trễ $\xi_i$, lề co hẹp để cố phân loại đúng cả điểm nhiễu, nên dễ quá khớp. Train tăng lên 0,984 nhưng CV giảm. Khi thực hành trên notebook với $C = 3$ và $C = 10$ (ghi trong nhật ký), Train tiếp tục tăng còn CV tiếp tục giảm.
- **Vì sao chọn $C = 0,3$:**
  - Tại $C = 0,3$, mô hình đạt đỉnh Macro F1 trên grouped CV (0,653 ± 0,002), là điểm cân bằng giữa bias và variance.
  - Cần nói trung thực: chênh lệch giữa $C = 0,1$, $0,3$ và $1$ chỉ khoảng 0,004, cùng cỡ với độ lệch giữa các fold. Vùng $C \in [0,1; 1]$ khá phẳng, nên chọn $C = 0,3$ là hợp lý nhưng không tạo khác biệt lớn (ablation bước 4 ở mục 7.4 báo cáo).

---

## 4. Xử lý mất cân bằng lớp bằng Trọng số

### Câu hỏi 4: `class_weight="balanced"` tính trọng số thế nào? Nó tác động lên lớp OFFENSIVE ra sao?
- **Công thức scikit-learn:**
  $$w_c = \frac{N}{K \cdot N_c}$$
  với $N$ là tổng số mẫu, $K = 3$ là số lớp, và $N_c$ là số mẫu của lớp $c$.
- **Giá trị cụ thể trên Train ViHSD ($N = 24.048$):**
  - Lớp CLEAN ($N_0 = 19.886$, 82,7%): $w_0 = \frac{24048}{3 \times 19886} \approx 0,40$ (giảm phạt).
  - Lớp OFFENSIVE ($N_1 = 1.606$, 6,7%): $w_1 = \frac{24048}{3 \times 1606} \approx 4,99$ (phạt nặng gấp khoảng 12,4 lần CLEAN).
  - Lớp HATE ($N_2 = 2.556$, 10,6%): $w_2 = \frac{24048}{3 \times 2556} \approx 3,14$.
- **Tác động lên lớp OFFENSIVE:**
  - OFFENSIVE là lớp thiểu số nhỏ nhất (chỉ 6,7%). Nếu không có trọng số, mô hình bị chi phối bởi 82,7% mẫu CLEAN và có xu hướng dự đoán phần lớn là CLEAN, khiến recall OFFENSIVE thấp.
  - Với trọng số $w_1 \approx 4,99$, mỗi lỗi sai trên OFFENSIVE bị phạt nặng hơn, buộc siêu phẳng dịch về phía bao quát các mẫu OFFENSIVE.
  - Lưu ý khi trả lời: mọi mô hình LR/SVC trong dự án **đều đã dùng** `class_weight="balanced"` từ đầu. Mức tăng F1 OFFENSIVE trên Validation từ 0,348 (cấu hình ban đầu) lên 0,424 (sau chuẩn hóa teencode, n-gram ký tự, tinh chỉnh C) rồi 0,480 (sau chỉnh ngưỡng) **không phải do trọng số lớp**, mà do các bước khác trong ablation (mục 7.4 báo cáo). Dự án không chạy thí nghiệm bỏ `class_weight`, nên không có số liệu "nếu không có trọng số thì recall bao nhiêu".

---

## 5. Kỹ thuật Điều chỉnh Ngưỡng (Threshold Tuning)

### Câu hỏi 5: Điều chỉnh ngưỡng được học từ đâu? Vì sao không học từ Validation?
- **Cơ chế hoạt động:**
  - Linear SVM mặc định phân lớp theo $\arg\max_c f_c(\mathbf{x})$.
  - Kỹ thuật điều chỉnh ngưỡng bổ sung vector độ lệch $\mathbf{b} = [0, b_{\text{OFF}}, b_{\text{HATE}}]$ để dịch chuyển hàm quyết định: $\hat{y} = \arg\max_c (f_c(\mathbf{x}) + b_c)$.
- **Học từ đâu:**
  - Độ lệch $\mathbf{b}$ được tối ưu bằng tìm kiếm lưới trên **dự đoán ngoài fold (out-of-fold predictions)** từ cross-validation 3 fold **bên trong tập Train**.
- **Vì sao không học từ Validation:**
  - Tập Validation là tập dữ liệu độc lập dùng để lựa chọn mô hình (Model Selection).
  - Nếu học tham số ngưỡng $\mathbf{b}$ trực tiếp trên Validation, ta đã dùng nhãn Validation để tối ưu hóa mô hình $\rightarrow$ Vi phạm nguyên tắc bảo mật dữ liệu đánh giá, gây overfitting vào Validation. Điểm Validation khi đó không còn khách quan để đại diện cho tập Test nữa.

---

## 6. Biểu diễn Đặc trưng (Feature Representation)

### Câu hỏi 6: Vì sao n-gram ký tự giúp Naive Bayes nhiều hơn giúp Linear SVC?
- **Với Naive Bayes:**
  - Giả định độc lập có điều kiện khiến Naive Bayes rất nhạy cảm với từ ngoài từ điển (OOV), biến thể viết tắt (`clg`, `vđ`), che ký tự (`ng*u`, `đ**`) và teencode. Ở cấp độ từ, mỗi biến thể là một token xa lạ.
  - Khi dùng n-gram ký tự (`char_wb` 2–5 ký tự), các biến thể này được phân rã thành các chuỗi con quen thuộc. Naive Bayes nhận được nhiều đặc trưng con có ích: grouped CV tăng từ 0,456 (`word`) lên 0,577 (`char`), tức +0,12 (cùng α = 0,1; mục 6.2 báo cáo).
- **Với Linear SVC:**
  - SVC sử dụng lề cực đại và điều chuẩn $L_2$, vốn đã học tốt sự kết hợp từ vựng và ít bị ảnh hưởng bởi OOV hơn.
  - Thêm n-gram ký tự giúp SVC bắt thêm các biến thể viết né kiểm duyệt: grouped CV tăng từ 0,639 (`word`) lên 0,652 (`combined`), tức +0,013. Mức tăng khiêm tốn hơn Naive Bayes, vì hạn chế còn lại của SVC chủ yếu là ranh giới ngữ nghĩa mơ hồ (mỉa mai, ngữ cảnh, nhãn nhiễu) chứ không phải do thiếu từ vựng.

---

## 7. Giải thích phần của Tú (Naive Bayes & Làm trơn Laplace)

### Câu hỏi 7: Multinomial NB và tham số làm trơn $\alpha$, vì sao $\alpha = 1$ làm NB sập về baseline?
- **Công thức ước lượng xác suất của Naive Bayes:**
  $$P(w | c) = \frac{N_{c, w} + \alpha}{N_c + \alpha |V|}$$
- **Nguyên nhân $\alpha = 1$ làm mô hình sập:**
  - Khi huấn luyện Naive Bayes trên ma trận **TF-IDF đã chuẩn hóa $L_2$**, mỗi giá trị $x_{i, w} \in [0, 1]$ và thường rất nhỏ, vì mỗi bình luận có hàng chục đến hàng trăm n-gram chia nhau độ dài vector bằng 1. Tổng "tần số" $N_c$ là tổng trọng số TF-IDF chứ không phải số đếm nguyên (count) hàng trăm nghìn như văn bản thô.
  - Từ điển n-gram $|V|$ rất lớn (hơn 100.000 đặc trưng).
  - Khi đặt $\alpha = 1$, mẫu số bị cộng thêm $\alpha |V| = |V|$ (hàng chục nghìn), còn tử số bị cộng thêm $\alpha = 1$ (lớn hơn nhiều lần giá trị TF-IDF thực tế $N_{c, w}$).
  - Kết quả: Giá trị $\alpha = 1$ làm phẳng hoàn toàn phân bố xác suất:
    $$P(w | \text{CLEAN}) \approx P(w | \text{OFFENSIVE}) \approx P(w | \text{HATE}) \approx \frac{1}{|V|}$$
  - Khi các xác suất có điều kiện gần như bằng nhau, quyết định phân lớp bị chi phối gần như hoàn toàn bởi xác suất tiên nghiệm $P(c)$. Lớp CLEAN chiếm 82,7%, nên mô hình dự đoán gần như tất cả là CLEAN. Macro F1 grouped CV chỉ còn 0,323, sát mức baseline lớp đa số 0,302.
  - Khi giảm $\alpha$ xuống $0,03$ hoặc $0,01$, lượng làm trơn tương xứng với độ lớn của TF-IDF, thông tin trong dữ liệu được giữ lại, và Macro F1 đạt 0,607 (mục 7.3 báo cáo).
