# HƯỚNG DẪN THUYẾT TRÌNH CHI TIẾT THEO KHUNG 5W1H (WHAT – WHY – WHERE – WHEN – HOW) & GIẢI PHẪU TOÀN BỘ KIẾN TRÚC

> **Đề tài:** Dự báo Chuỗi thời gian Khí tượng Đa biến Dài hạn trên Jena Climate: Đối sánh Công bằng LSTM, xLSTM, Vanilla Transformer và Kiến trúc Đề xuất **SpecPatch-xLSTM**
> **Mục đích tài liệu:** Cẩm nang trình bày chi tiết từng Slide (Slide 1 $\rightarrow$ 13), giải thích cặn kẽ bản chất toán học – vật lý – mã nguồn của mọi khối kiến trúc và bộ câu trả lời phản biện hội đồng theo tư duy **5W1H**.

---

## PHẦN I. TƯ DUY CỐT LÕI: CÁCH DÙNG 5W1H ĐỂ THUYẾT PHỤC HỘI ĐỒNG

Khi trình bày đồ án nghiên cứu khoa học, nếu chỉ đọc tuần tự *"Mô hình gồm lớp A, lớp B, công thức C..."* (chỉ nói **What**), người nghe rất dễ bị ngợp bởi ký hiệu toán và không hiểu **tại sao bạn lại thiết kế như vậy**.

Bí quyết trình bày xuất sắc là sắp xếp **5W1H** theo thứ tự tâm lý tiếp nhận của người chấm:

1. **WHY (Tại sao? — Nêu "nỗi đau" trước):** Bài toán thực tế khó ở đâu? Mô hình cũ (`LSTM`, `xLSTM`, `Transformer`, `RevIN`, `PatchTST`) bị kẹt ở điểm nghẽn nào?
2. **WHAT (Cái gì? — Định danh giải pháp):** Khối / cơ chế / mô hình nhóm đưa ra tên là gì, đóng vai trò gì?
3. **WHERE (Ở đâu? — Định vị không gian & sơ đồ):** Dữ liệu đo ở đâu? Trên sơ đồ kiến trúc, khối này đặt ở đầu vào, thân mạng hay đầu ra? Tác động lên chiều biến (kênh) hay chiều thời gian?
4. **WHEN (Khi nào? — Định vị thời gian & điều kiện phát huy):** Dữ liệu giai đoạn nào, tần suất bao lâu? Cơ chế này phát huy tác dụng mạnh nhất ở chân trời dự báo nào (`H = 96` ngắn hạn hay `H = 720` dài hạn 5 ngày, khi thời tiết nhiễu hay khi đổi mùa)?
5. **HOW (Như thế nào? — Cơ chế vận hành cốt lõi):** Luồng biến đổi tensor và ý nghĩa trực quan của công thức toán bên trong ra sao?

### Bản đồ tổng quan 13 Slide ghép vào mạch 5W1H

| Chặng 5W1H | Các Slide tương ứng | Thông điệp cốt lõi cần đọng lại trong đầu Hội đồng |
| :--- | :---: | :--- |
| **Chặng 1: WHY & WHAT mở đầu** | **Slide 1 – 2** | Dự báo thời tiết đa biến `14 → 14` dài hạn rất khó vì vừa phải giữ tương quan vật lý 14 biến, vừa không được trôi pha ngày–đêm. Các bài trước so sánh thiếu công bằng $\rightarrow$ Nhóm thiết lập chuẩn đối sánh `~282K` tham số và đề xuất **SpecPatch-xLSTM**. |
| **Chặng 2: WHERE, WHEN & HOW dữ liệu** | **Slide 3 – 5** | Dữ liệu trạm Jena (Đức) 8 năm `2009–2016` (10 phút/mẫu). Cắt tuần tự `70/10/20` phát hiện trượt mùa (`Val = -0.11`, `Test = +0.25`) $\rightarrow$ bắt buộc cần `RevIN`. Dùng Lùi biên (*Border Overlap*) để giữ trọn cửa sổ đầu kỳ mà 0% rò rỉ dữ liệu. |
| **Chặng 3: WHY sâu (Chẩn đoán 3 Baseline)** | **Slide 6 – 8** | Chỉ ra đúng điểm nghẽn của từng họ: `LSTM` (cổng Sigmoid khó ghi đè + nén bước cuối $h_{96}$), `xLSTM` (cổng mũ + AMM mạnh hơn nhưng `sLSTM` lặp 96 bước chậm ~236s & mù lịch `Y_mark`), `Transformer` (biết `Y_mark` nhưng nổ bậc hai `648.62s` ở `H=720`). |
| **Chặng 4: WHAT & HOW trung tâm (Đề xuất)** | **Slide 9** | **SpecPatch-xLSTM** giải quyết trọn vẹn bằng 5 mắt xích: `Patch Tokenizer` (nhanh 8.7×, giữ 14 biến) $\rightarrow$ `AttnPool` (chống nén bước cuối) $\rightarrow$ `rFFT & Neo biên` (lọc nhiễu gió) $\rightarrow$ `Chrono-Phase FiLM` (khóa pha `Y_mark`) $\rightarrow$ `Hồi quy Cân bằng` (khử lệch `RevIN`). |
| **Chặng 5: HOW kiểm chứng & WHEN hiệu quả** | **Slide 10 – 13** | Kiểm chứng trên 48 lượt chạy công bằng (`~282K` params, 3 seeds, Dual T4): **SpecPatch-xLSTM đứng hạng #1 toàn diện ở cả 4 chân trời `96 → 720` trên cả Test MSE lẫn Test MAE** (giảm 7.2%–15.2% MSE so với Transformer) và **nhanh gấp `4.7× – 11.1×`**. |

---

## PHẦN II. KỊCH BẢN TRÌNH BÀY THẬT RÕ TỪNG SLIDE (SLIDE 1 $\rightarrow$ SLIDE 13)

---

### SLIDE 1 & 2: Giới thiệu Đề tài, Bài toán & Đóng góp cốt lõi

* **WHY (Tại sao chọn đề tài?):**
  * Dự báo chuỗi thời gian khí tượng đa biến dài hạn (*Long-Term Time Series Forecasting – LTSF*) từ cửa sổ 16 giờ quá khứ (`L = 96` bước 10 phút) ra tới 5 ngày tương lai (`H = 720`) đối mặt với **thách thức kép**: (1) các biến khí quyển (áp suất, nhiệt độ, độ ẩm, gió) ràng buộc chặt chẽ với nhau theo định luật vật lý; (2) tín hiệu có chu kỳ ngày–đêm rất mạnh xen lẫn nhiễu cảm biến cao tần.
  * Nhiều nghiên cứu trước đây so sánh mô hình không cùng số lượng tham số, bật/tắt chuẩn hóa `RevIN` không đồng đều, hoặc tách độc lập từng kênh làm mất tương tác vật lý.
* **WHAT (Nhóm thực hiện cái gì?):**
  * Đối sánh công bằng 4 kiến trúc: `LSTM`, `xLSTM [1:1]`, `Vanilla Transformer` và kiến trúc đề xuất **`SpecPatch-xLSTM`** trên bài toán dự báo đa biến `14 → 14` ở 4 chân trời `H ∈ {96, 192, 336, 720}`, khóa cứng ngân sách tham số quanh **`~282,000` tham số**.
* **Lời dẫn mẫu trên bục:**
  > *"Kính chào Thầy/Cô. Trong dự báo thời tiết dài hạn từ 16 giờ lên tới 5 ngày, cái khó lớn nhất là làm sao mô hình vừa nắm được tương tác vật lý giữa 14 biến môi trường, vừa không bị lệch pha ngày–đêm mà chi phí tính toán vẫn đủ nhẹ để chạy thực tế. Hôm nay Nhóm 9 xin trình bày nghiên cứu đối sánh công bằng trong cùng ngân sách ~282 nghìn tham số giữa LSTM, xLSTM, Transformer và kiến trúc đề xuất SpecPatch-xLSTM."*

---

### SLIDE 3, 4 & 5: Dữ liệu Jena Climate & Quy trình Tiền xử lý Chống Rò rỉ

#### 1. Slide 3 — Nguồn dữ liệu & Xử lý lỗi vật lý
* **WHERE:** Thu thập tại trạm khí tượng Viện Max Planck (Jena, CHLB Đức).
* **WHEN:** Kéo dài 8 năm liên tục (`01/01/2009 – 01/01/2017`), tần suất **10 phút/bước** (`144` bước/ngày), tổng cộng **`420,551` quan sát**.
* **WHAT:** Gồm **14 biến khí tượng** chia làm 3 nhóm vật lý:
  1. *Nhiệt – Áp:* Áp suất `p`, Nhiệt độ `T`, Nhiệt độ thế vị `Tpot`, Điểm sương `Tdew`.
  2. *Ẩm – Hơi nước – Mật độ:* Độ ẩm tương đối `rh`, Áp suất hơi bão hòa `VPmax`, Áp suất hơi thực `VPact`, Độ hụt hơi `VPdef`, Độ ẩm riêng `sh`, Nồng độ hơi nước `H2OC`, Khối lượng riêng không khí `rho`.
  3. *Động học gió:* Tốc độ gió `wv`, Gió giật cực đại `max. wv`, Hướng gió `wd`.
* **HOW (Làm sạch lỗi cảm biến):**
  * Giữ nguyên tần suất gốc 10 phút (không gộp giờ để bảo toàn bài toán chuỗi dài).
  * Phát hiện đúng **20 dòng liên tiếp bị lỗi cảm biến `-9999.0`** vào ngày `13/07/2015` từ `09:00` đến `12:10` (nằm ở cột `wv` và `max. wv` thuộc tập Test) và gán về `0.0` theo quy ước benchmark chuẩn (không dùng nội suy hai đầu để tránh nhìn trước tương lai trong tập Test).

#### 2. Slide 4 — Chia tập 70/10/20, Hiện tượng Trượt mùa & Mã hóa Lịch 5 chiều
* **HOW (Chống rò rỉ khi chuẩn hóa):** Chia tuần tự theo thời gian `70% Train (294,385) – 10% Val (42,056) – 20% Test (84,110)`. Bộ `StandardScaler` (Z-score) **chỉ được `fit` duy nhất trên tập Train**.
* **WHY & WHEN (Tại sao Val âm, Test dương $\rightarrow$ bắt buộc phải có `RevIN`?):**
  * Tập **Val** (`08/2014 – 05/2015`, dài 9.6 tháng) bị khuyết mất tháng 6–7 nóng nhất năm $\rightarrow$ nhiệt độ trung bình thấp hơn Train (`8.15°C < 9.11°C`) $\rightarrow$ trung bình Z-score bị lệch âm **`-0.1109`**.
  * Tập **Test** (`05/2015 – 01/2017`, dài 19.2 tháng) ôm trọn **hai mùa hè** 2015 và 2016 nhưng chỉ có một mùa đông–xuân $\rightarrow$ nhiệt độ trung bình cao hơn Train (`11.30°C > 9.11°C`) $\rightarrow$ trung bình Z-score lệch dương **`+0.2534`**.
  * Độ vênh nền ~`0.36` độ lệch chuẩn này là bằng chứng trực quan của **Trượt phân phối theo mùa (*Distribution Shift*)** $\rightarrow$ giải thích **tại sao cả 4 mô hình bắt buộc phải gắn thêm chuẩn hóa từng cửa sổ `RevIN`**.
* **WHAT (Ma trận lịch `data_stamp` 5 chiều):** Trích xuất 5 đặc trưng lịch `[Month, Day, Weekday, Hour, Minute]` chuẩn hóa tuyến tính về đoạn `[-0.5, 0.5]`.

#### 3. Slide 5 — Kỹ thuật Lùi biên (*Border Overlap*) chuẩn Informer
* **WHY:** Tại mốc bắt đầu tập Test (`idx = 336,441`), để dự báo ngay điểm đầu tiên của Test, mô hình cần 96 bước quá khứ liền trước làm đầu vào. Nếu cắt cứng ranh giới, ta sẽ mất trắng 96 cửa sổ dự báo đầu tiên của Val và Test (làm số cửa sổ Test ở `H=96` bị hụt từ `84,015` xuống `83,919`).
* **HOW:** Lùi điểm bắt đầu lấy `X` của Val và Test về trước đúng `L = 96` bước (`border1s = [0, 294289, 336345]`).
* **Chứng minh 0% rò rỉ:** Tại mẫu đầu tiên của Test, toàn bộ 96 bước đầu vào `X` (và 48 bước `start_tokens` của Transformer) nằm hoàn toàn bên trái vạch ranh giới `336,441` (tức quá khứ đã xảy ra), còn toàn bộ `H` bước nhãn cần dự báo `Y` bắt đầu từ đúng `336,441` trở đi (100% thuộc Test).

---

### SLIDE 6: Giải phẫu chi tiết `LSTM` chuẩn (`models/lstm.py`)

* **WHAT:** Mạng hồi quy có nhớ dài–ngắn hạn 2 tầng (`hidden_size = 140`, `temporal_rank = 16`, `~279K–289K` tham số), đọc tuần tự từng bước $t = 1 \dots 96$.
* **HOW — Cơ chế băng chuyền $c_t$ và 3 cổng bên trong LSTM hoạt động ra sao?**
  Khác với RNN thường chỉ có một trạng thái ẩn $h_t$, LSTM tách riêng **đường băng chuyền ký ức dài hạn $c_t$** chạy xuyên suốt ở phía trên và điều tiết nó bằng **3 cổng Sigmoid $\sigma(\cdot) \in (0, 1)$**:
  1. **Cổng Quên (`Forget Gate` — $f_t$):**
     $$f_t = \sigma\bigl(W_f [h_{t-1}, x_t] + b_f\bigr) \in (0, 1)$$
     * *Nhiệm vụ:* Nhân trực tiếp vào ô nhớ cũ ($f_t \odot c_{t-1}$) để quyết định **giữ lại bao nhiêu % và xóa bỏ bao nhiêu % ký ức cũ**.
     * *Ví dụ khí tượng:* Khi trời đang nắng ổn định nhiều giờ, $f_t \approx 1$ để giữ nền nhiệt cũ. Khi một cơn giông / khối không khí lạnh đột ngột tràn về ở bước $t$, $f_t \to 0$ để xóa nền nhiệt nắng nóng cũ đã lỗi thời.
     * *Vai trò toán học:* Nhờ $c_t$ truyền qua phép nhân $f_t$ và phép cộng tuyến tính, khi $f_t \approx 1$, đạo hàm truyền ngược về đầu chuỗi không bị suy giảm mũ như RNN thường.
  2. **Cổng Nhập (`Input Gate` — $i_t$) & Ứng viên mới ($\tilde{c}_t$):**
     $$\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c), \qquad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i)$$
     * *Nhiệm vụ:* $\tilde{c}_t \in (-1, 1)$ đề xuất nội dung mới từ bước hiện tại; $i_t \in (0, 1)$ gác cổng lọc nhiễu — nếu $x_t$ chỉ là cơn gió giật 10 phút thoáng qua thì $i_t \approx 0$ (không cho ghi vào bộ nhớ dài hạn); nếu là xu hướng thật thì $i_t \approx 1$.
     * *Cập nhật ô nhớ:* $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$.
  3. **Cổng Xuất (`Output Gate` — $o_t$):**
     $$o_t = \sigma(W_o [h_{t-1}, x_t] + b_o), \qquad h_t = o_t \odot \tanh(c_t)$$
     * *Nhiệm vụ:* Chọn lọc phần thông tin cần dùng ngay từ ô nhớ dài hạn $c_t$ để xuất thành trạng thái ẩn ngắn hạn $h_t$. Ở bước cuối $t = 96$, vector $h_{96}$ được chiếu qua tầng phân rã hạng thấp `140 → (14 × 16) → (14 × H)` thành chuỗi dự báo.
* **WHY (3 hạn chế cốt tử của LSTM dẫn sang Slide 7 & Slide 9):**
  1. **Khó sửa lại quyết định lưu trữ (*Inability to revise storage*):** Vì `Forget Gate` và `Input Gate` bị kẹp bởi hàm `Sigmoid` trong khoảng $(0, 1)$ với hai đầu bão hòa phẳng (đạo hàm $\approx 0$), khi LSTM đã lỡ lưu ký ức cũ thì rất chậm ghi đè khi thời tiết đảo pha đột ngột.
  2. **Nút cổ chai trạng thái cuối (*Terminal State Collapse*):** Ép toàn bộ diễn biến của 96 bước × 14 biến vào duy nhất 1 vector 140 chiều $h_{96}$.
  3. **Chậm & Mù pha tương lai:** Phải chạy tuần tự 96 bước (~253 giây/lượt) và bỏ qua hoàn toàn lịch tương lai `Y_mark`.

---

### SLIDE 7: Giải phẫu chi tiết `xLSTM [1:1]` & Kiến trúc Bộ nhớ Ma trận AMM (`models/xlstm.py`)

* **WHAT:** Kiến trúc Extended LSTM (Beck et al., NeurIPS 2024) ghép nối tiếp 1 khối **`mLSTM`** (*Matrix Memory*) và 1 khối **`sLSTM`** (*Scalar Memory*), tổng cộng `~280K–291K` tham số (`d_model = 128`, `num_heads = 4`).
* **WHY & HOW — Hai nâng cấp đột phá của `xLSTM` so với `LSTM` thường:**
  1. **Cổng hàm mũ ổn định hóa (*Stabilized Exponential Gating*):**
     * Thay cổng nhập `Sigmoid` bị chặn ở `1` bằng hàm mũ $\exp(i_t)$, cho phép mô hình **phóng đại trọng số thông tin mới lớn gấp nhiều lần thông tin cũ** để ghi đè tức thời khi thời tiết đổi pha.
     * Để `exp(...)` không bị tràn số (`Inf/NaN`), xLSTM theo dõi thêm trạng thái chuẩn hóa $n_t$ và mốc cực đại log $m_t = \max(\ln f_t + m_{t-1}, i_t)$:
       $$i'_t = \exp(i_t - m_t), \qquad f'_t = \exp(\ln \sigma(f_t) + m_{t-1} - m_t)$$
  2. **Tại sao lại dùng kiến trúc Bộ nhớ Ma trận Liên kết — AMM (*Associative Matrix Memory*) trong `mLSTM` kết hợp với `sLSTM`?**
     * **Vấn đề của ô nhớ vector:** Trong LSTM thường và `sLSTM`, ô nhớ $c_t \in \mathbb{R}^d$ chỉ là một vector 1 chiều (dung lượng $\mathcal{O}(d)$), dễ bị chồng chéo khi phải lưu đồng thời tương quan của 14 biến khí tượng.
     * **Cơ chế AMM trong `mLSTM`:** Nâng cấp ô nhớ từ vector lên **Ma trận Hiệp phương sai Khóa–Giá trị 2 chiều $C_t \in \mathbb{R}^{d_h \times d_h}$** (dung lượng $\mathcal{O}(d^2)$):
       $$C_t = f_t\,C_{t-1} + i_t\,v_t k_t^\top, \qquad h_t = \frac{C_t\,q_t}{\max(|n_t^\top q_t|, 1)}$$
     * **3 lợi ích lớn của AMM (`mLSTM`) khi ghép `[1:1]` với `sLSTM`:**
       1. *Dung lượng nhớ lớn & truy xuất theo nội dung:* Lưu được bảng liên kết chéo giữa các đặc trưng khí tượng $(k_t, v_t)$ và dùng truy vấn $q_t$ lấy đúng thông tin cần thiết ra.
       2. *Song song hóa 100% trên GPU:* `mLSTM` bỏ ma trận trộn đệ quy giữa các bước $h_{t-1}$, nên toàn bộ 96 bước tính song song bằng nhân ma trận (`_parallel_mlstm`) nhanh như Transformer.
       3. *Phối hợp bù trừ `[1:1]`:* `mLSTM` đi trước để gom tương quan dung lượng lớn song song $\rightarrow$ `sLSTM` đi sau (có ma trận trộn đệ quy `R_*` nhân với $h_{t-1}$) để giữ khả năng bám sát chuyển đổi trạng thái tuần tự (*state tracking*).
* **WHY (Điểm nghẽn vẫn còn của `xLSTM [1:1]`):**
  * Dù MSE giảm rõ rệt so với LSTM, khối `sLSTM` bên trong vẫn phải lặp vòng `for` 96 bước khiến thời gian train mất **~232 giây/lượt**; đồng thời ở đầu ra vẫn chỉ cắt mỗi bước cuối `h[:, -1]` và chưa khai thác lịch tương lai `Y_mark`.

---

### SLIDE 8: Giải phẫu `Vanilla Transformer` & Điểm khác biệt với Transformer gốc (`models/transformer.py`)

* **WHAT:** Kiến trúc Encoder–Decoder Attention toàn cục (`2 tầng Encoder + 1 tầng Decoder`, `d_model = 96`, `n_heads = 4`, `d_ff = 208`), giữ cố định đúng **`282,206` tham số** ở mọi chân trời $H$.
* **HOW (Luồng hoạt động trên cửa sổ 96 bước):**
  * **Encoder:** Nhúng `X_norm` (96 bước × 14 biến) + `X_mark` (96 × 5) thành 96 token; dùng Full Self-Attention tính tương tác mọi cặp thời điểm trong **1 bước $\mathcal{O}(1)$**, giữ nguyên vẹn cả 96 vector ngữ cảnh (không bị nén nút cổ chai như LSTM).
  * **Decoder:** Nhận chuỗi dài `48 + H` gồm **48 bước quá khứ cuối (`start_tokens`) ghép với `H` vector toàn số `0` giữ chỗ (`zeros`)**, đi kèm lịch tương lai `Y_mark` dài `48 + H`. Qua Masked Self-Attention và Cross-Attention truy vấn vào 96 token của Encoder để xuất 1 lần toàn bộ $H$ bước dự báo.

#### Bảng điểm nhấn: 6 điểm khác biệt giữa `Transformer` của bài bạn và `Transformer` gốc lúc đầu (Vaswani 2017)

| Tiêu chí | Transformer lúc đầu (Vaswani 2017 — Dịch máy NLP) | `block_trainformer.py` của bài bạn (Dự báo Khí tượng Đa biến) |
| :--- | :--- | :--- |
| **1. Chuẩn hóa đầu/cuối** | Không có chuẩn hóa cục bộ theo cửa sổ chuỗi số. | Bọc **`RevIN`** ở hai đầu (`(x - μ)/σ` trước Encoder và `* σ + μ` ở cuối) để khử trượt mùa. |
| **2. Lớp Embedding** | Bảng tra ID từ vựng rời rạc (`nn.Embedding`) + PE sin/cos. | **`DataEmbedding` 3 luồng cộng gộp:** `Conv1d(14→96, kernel=3, circular)` trộn 14 kênh vật lý + `PE sin/cos` + `Linear(5→96)` nhúng lịch `x_mark / y_mark`. |
| **3. Cơ chế giải mã Decoder** | **Tự hồi quy từng bước (*Autoregressive*)**; lúc train dùng *Teacher Forcing* đưa nhãn thật dịch phải vào. | **Dự báo 1 lần cả $H$ bước (*Generative One-Shot*)**: ghép `48` bước cuối đã biết + `H` số `0` giữ chỗ; chủ động `del y_dec` ngay đầu hàm `forward` để **chặn 100% rò rỉ nhãn thật**. |
| **4. Tầng xuất (Output Head)** | `Linear(d_model → vocab_size)` + **`Softmax`** (xác suất từ). | Chỉ dùng **`Linear(96 → 14)`**, **bỏ `Softmax`** vì đây là bài toán hồi quy giá trị thực liên tục. |
| **5. Kích hoạt trong FFN** | Hàm kích hoạt `ReLU`. | Đổi sang **`GELU`** mượt hơn cho tín hiệu vật lý liên tục. |
| **6. Quy mô kiến trúc** | `6 Encoder + 6 Decoder`, `d_model=512`, `d_ff=2048` (~65 triệu tham số). | Tinh chỉnh về **`2 Encoder + 1 Decoder`**, `d_model=96`, `d_ff=208` để khớp đúng **`282,206` tham số** công bằng với 3 mô hình còn lại. |

> **Lưu ý phân biệt thêm với `Informer` (nếu Hội đồng hỏi về hình vẽ Slide 8):** Bài bạn mượn cách tổ chức `DataEmbedding` và đầu vào Decoder `{X_token, X_0}` của *Informer (AAAI 2021)*, nhưng lõi chú ý bên trong vẫn giữ nguyên **Full Scaled Dot-Product Self-Attention bậc hai $\mathcal{O}((48+H)^2)$ của Vaswani** (không dùng *ProbSparse* hay *Distilling* cắt tầng của Informer).
* **WHY (Điểm yếu chí mạng của Vanilla Transformer):** Vì giữ Full Attention trên chuỗi Decoder dài `48 + H`, khi lên `H = 720` (768 token), ma trận chú ý phình bậc hai khiến thời gian huấn luyện vọt lên **`648.62 giây/lượt`** (gấp hơn 4 lần lúc `H = 96`).

---

### SLIDE 9 (TRỌNG TÂM NHẤT): Giải phẫu thật rõ từng khối của `SpecPatch-xLSTM` (`models/spxlstm.py`)

> **Cách dẫn vào Slide 9:** *"Từ 4 hạn chế đã chẩn đoán ở trên — (1) lặp 96 bước chậm, (2) nút cổ chai bước cuối $h_L$, (3) nhiễu cảm biến cao tần, và (4) mù pha lịch tương lai cộng với lỗi neo cứng của RevIN — nhóm thiết kế `SpecPatch-xLSTM` (~283K tham số trung bình) gồm 5 khối chuyên biệt giải quyết trực diện từng vấn đề một."*

---

#### Khối 1: `Patch Tokenizer` (Bộ gom cụm thời tiết đa biến chồng lấn)
* **WHY (Vì sao cần?):**
  * Nếu đưa thẳng 96 bước 10 phút vào `xLSTM`, khối `sLSTM` phải lặp 96 vòng rất chậm và dễ nhiễu bởi dao động gió ngắn hạn.
  * Ngược lại, nếu dùng Patching theo kiểu **`PatchTST` / `P-sLSTM`** (*Channel-Independence* — tách 14 biến thành 14 chuỗi đơn lẻ), mô hình vừa **làm đứt gãy hoàn toàn tương quan nhiệt động học giữa 14 biến** (như áp suất giảm $\leftrightarrow$ gió tăng, nhiệt độ $\leftrightarrow$ áp suất hơi), vừa làm kích thước batch qua mạng tăng gấp **14 lần** (`14 × B`).
* **WHAT (Nó là gì?):** Tầng tích chập 1 chiều trộn kênh trực tiếp (*Cross-Variate Overlapping Patch Stem*).
* **WHERE & WHEN:** Đặt ngay sau khối `RevIN Norm`, trước khi vào lõi `xLSTM [1:1]`.
* **HOW (Hoạt động thế nào trong code `block_spxlstm.py` dòng 68–77, 186–188?):**
  1. Nối 14 biến đã chuẩn hóa `x_norm` `(B, 96, 14)` với 5 dấu lịch quá khứ `x_mark` `(B, 96, 5)` thành **19 kênh** `(B, 19, 96)`.
  2. Quét `nn.Conv1d(in_channels=19, out_channels=112, kernel_size=16, stride=8)`:
     * Chiều dài mỗi patch `P = 16` bước (= **2 giờ 40 phút** diễn biến thời tiết).
     * Bước trượt `S = 8` bước (= **1 giờ 20 phút**, chồng lấn 50% để không mất thông tin chuyển tiếp ở ranh giới hai patch).
     * Chuỗi 96 bước được nén gọn thành:
       $$N_p = \left\lfloor \frac{96 - 16}{8} \right\rfloor + 1 = 11 \text{ patch token} \in \mathbb{R}^{B \times 11 \times 112}$$
  3. Cộng mã hóa vị trí khả huấn `pos_emb` `(1, 11, 112)` rồi đưa qua `xLSTM [1:1]` (`mLSTMBlock` + `sLSTMBlock`). **Đường đi đệ quy rút ngắn 8.7 lần (`96 → 11`)!**

---

#### Khối 2: `AttnPool` (*Trajectory Attention Pooling* — Tổng hợp chú ý toàn quỹ đạo)
* **WHY (Vì sao cần?):** Nếu sau `xLSTM [1:1]` ta chỉ lấy mỗi patch cuối cùng $h_{11}$, mô hình vẫn lặp lại bệnh **nút cổ chai trạng thái cuối (*Terminal State Collapse*)**, dễ quên xu hướng tăng/giảm áp suất hoặc đỉnh nhiệt buổi chiều nằm ở các patch đầu và giữa cửa sổ 16 giờ.
* **WHAT (Nó là gì?):** Bộ đọc gộp toàn bộ 11 trạng thái ẩn bằng trọng số chú ý mềm kết hợp đường truyền tắt (*residual*) từ patch cuối.
* **WHERE & WHEN:** Đặt ngay sau khối `xLSTM [1:1]` trên nhánh chính, trước nút cộng `(+)`.
* **HOW (Hoạt động thế nào trong code dòng 98–100, 192–196?):**
  * Dùng một tầng tuyến tính gọn nhẹ `traj_attn` (`Linear(112 → 1)`) chấm điểm quan trọng cho từng patch $h_k$ ($k = 1 \dots 11$), chuẩn hóa qua `softmax` để lấy tổng có trọng số `h_pool`, rồi cộng dư với chính patch mới nhất $h_{11}$ qua `LayerNorm`:
    $$h_{\mathrm{traj}} = \mathrm{LayerNorm}\!\left(h_{11} + \sum_{k=1}^{11} \mathrm{softmax}(w_a^\top h_k)\, h_k\right) \in \mathbb{R}^{B \times 112}$$
  * *Ý nghĩa:* Giữ được đồng thời **trạng thái sát hiện tại nhất ($h_{11}$)** lẫn **toàn cảnh quỹ đạo 16 giờ qua (`h_pool`)** chỉ với đúng `113` tham số cộng thêm!

---

#### Khối 3: Nhánh song song `rFFT & Neo biên` + Cổng Sigmoid `σ` (*Spectral-Gated Frequency Memory*)
* **WHY (Vì sao cần?):** Khi gom patch 2h40p, ta cần thêm một nhánh nhìn toàn cục cả 96 bước ở miền tần số để tách bạch **sóng chu kỳ ngày–đêm / synoptic tần số thấp** khỏi **nhiễu gió giật cảm biến tần số cao**, đồng thời neo chặt điểm nối tại biên hiện tại $t = L$ để dự báo bước đầu không bị giật cục.
* **WHAT:** Nhánh biến đổi Fourier thực nhanh (`rFFT`) có cổng lọc điều khiển bởi ngữ cảnh thời tiết $h_{\mathrm{traj}}$, ghép cùng 4 mốc thống kê biên đa tỉ lệ $B_{\mathrm{stat}}$.
* **WHERE & WHEN:** Chạy ở hàng dưới song song với nhánh `Patch + xLSTM`, hội tụ vào nút cộng `(+)` trước `Horizon Proj`.
* **HOW (Hoạt động thế nào trong code dòng 101–109, 197–220?):**
  1. **Trích xuất phổ `rFFT` an toàn số học:** Ép tính ở `float32` (`autocast(enabled=False)`) trên từng biến dọc theo 96 bước thời gian, chỉ giữ lại **$K = 16$ tần số thấp nhất** (ghép phần thực + phần ảo thành `32` chiều phổ `fft_feat`).
  2. **Cổng lọc phổ thích nghi (`σ`):** Từ vector ngữ cảnh $h_{\mathrm{traj}}$, sinh cổng `gate = sigmoid(spec_gate(h_traj))` nhân vào phổ Fourier (`gated_fft = fft_feat * gate`) $\rightarrow$ tự động dập tắt các tần số nhiễu tùy theo trạng thái thời tiết hiện tại.
  3. **Ghép 4 Neo biên đa tỉ lệ (`boundary_stats`):** Tính 4 đặc trưng sát mốc hiện tại cho từng biến trên `x_norm`:
     * Giá trị bước cuối cùng `last_val` ($x_L$),
     * Trung bình 1 giờ gần nhất `mean_6` (6 bước cuối),
     * Trung bình 4 giờ gần nhất `mean_24` (24 bước cuối),
     * Độ dốc / vận tốc biến thiên tức thời `slope = last_val - mean_6`.
  4. Chiếu `[gated_fft, boundary_stats]` vào không gian hạng thấp `spec_latent`, cộng với `xlstm_latent` tại nút `(+)` rồi qua **`Horizon Proj`** (`Linear(temporal_rank → H)`) cộng đường nhảy `boundary_skip` để tạo ra **dự báo cơ sở $\hat{Y}_{\mathrm{base}} \in \mathbb{R}^{B \times H \times 14}$**.

---

#### Khối 4: `Lịch Y_mark` & `Chrono-Phase FiLM` (Điều chế biên độ – pha theo lịch tương lai)
* **WHY (Vì sao cần?):** Dự báo cơ sở $\hat{Y}_{\mathrm{base}}$ chiếu thẳng từ quá khứ ra $H$ bước tương lai dễ bị **trôi pha ngày–đêm** khi dự báo xa 3–5 ngày (`H = 336, 720`) nếu không được nhắc chính xác bước thứ $h$ rơi vào mấy giờ sáng/đêm, tháng mấy trong năm.
* **WHAT:**
  * **`Lịch Y_mark` (ô viền nét đứt):** Ma trận dấu thời gian tương lai `(B, H, 5)` gồm `[Month, Day, Weekday, Hour, Minute]` thuộc `[-0.5, 0.5]`. Vẽ **nét đứt** vì ngày–giờ trên tờ lịch tương lai là **thông tin tất định biết trước 100%, hoàn toàn không phải nhãn cần đoán nên không gây rò rỉ dữ liệu**.
  * **`Chrono-Phase FiLM`:** Bộ điều chế tuyến tính đặc trưng (*Feature-wise Linear Modulation*) căn chỉnh lại biên độ và độ dịch của $\hat{Y}_{\mathrm{base}}$ theo pha lịch tương lai.
* **WHERE & WHEN:** Đặt ngay bên dưới/sau `Horizon Proj`, phát huy sức mạnh rõ nhất ở các chân trời dài (`H = 192, 336, 720`) để giữ MAE không bị trượt pha.
* **HOW (Hoạt động thế nào trong code dòng 122–130, 145–162, 222–231?):**
  1. Mở rộng `Y_mark` (5 chiều) bằng **6 sóng điều hòa lượng giác bậc 1 và bậc 2** theo giờ ($\sin/\cos(2\pi\text{hour}), \sin/\cos(4\pi\text{hour})$) và theo tháng ($\sin/\cos(2\pi\text{month})$) thành vector pha liên tục **11 chiều**.
  2. Nối vector pha 11 chiều này với ngữ cảnh nén 16 chiều từ $h_{\mathrm{traj}}$, đưa qua mạng MLP 2 tầng (`phase_net`) để sinh cặp hệ số điều chế riêng cho từng bước $h$ và từng biến: $(\gamma, \beta) \in \mathbb{R}^{B \times H \times 14}$.
  3. Tinh chỉnh dự báo cơ sở theo công thức FiLM có chặn biên an toàn:
     $$\hat{Y}_{\mathrm{mod}} = \hat{Y}_{\mathrm{base}} \odot \bigl(1 + 0.25\tanh(\gamma)\bigr) + \beta$$
     *(Hệ số $0.25\tanh(\gamma)$ khóa mức co giãn biên độ trong ngưỡng an toàn `±25%`, giúp mô hình tinh chỉnh đỉnh trưa / đáy đêm mượt mà mà không bao giờ làm nổ biên độ dự báo).*

---

#### Khối 5: `Hồi quy Cân bằng` (*Post-RevIN Non-Stationary Equilibrium Reversion*)
* **WHY (Vì sao `RevIN Denorm` gốc bị lỗi ở tầm xa?):**
  * Khối `RevIN Denorm` truyền thống khôi phục thang đo bằng công thức cứng $\hat{Y} = \tilde{Y}\sigma_x + \mu_x$ (tức giả định quá trình Martingale: giữ nguyên 100% trung bình $\mu_x$ và phương sai $\sigma_x$ của 16 giờ vừa qua cho suốt 5 ngày tới).
  * Thực tế khí quyển có tính **hồi quy về cân bằng (*mean-reverting*)**: nếu 16 giờ qua tình cờ có một đợt nắng gắt hay áp thấp thoáng qua làm $\mu_x, \sigma_x$ vọt cao, việc cộng cứng $\mu_x$ suốt 5 ngày tới sẽ gây sai số hệ thống khổng lồ ở `H = 192..720`.
* **WHAT:** Tầng giải chuẩn hóa thông minh thay thế cho `RevIN Denorm` cứng, cho phép cả phương sai lẫn mức trung bình dịu dần về trạng thái cân bằng khí hậu theo chân trời xa.
* **WHERE & WHEN:** Khối cuối cùng trước đầu ra $\hat{Y}$, nhận trực tiếp **đường tắt nét đứt phía trên cùng** mang 4 thống kê gốc chưa chuẩn hóa $(\mu_x, \sigma_x, x_L, \bar{x}_{24})$.
* **HOW (Hoạt động thế nào trong code dòng 116–120, 234–250?):**
  1. **Tiết chế phương sai (*Variance Damping*):** Học cổng Sigmoid riêng cho từng biến và từng bước xa $g_\sigma \in (0, 1)$ để tính độ lệch chuẩn hiệu dụng:
     $$\sigma_{\mathrm{eff}} = 1 + g_\sigma \cdot (\sigma_x - 1)$$
     *(Ở gần thì $g_\sigma \approx 1 \Rightarrow \sigma_{\mathrm{eff}} \approx \sigma_x$; càng ra xa thì $g_\sigma$ giảm dần kéo phương sai về nền chuẩn `1.0`, tránh phóng đại nhiễu cục bộ).*
  2. **Độ trôi hồi quy cân bằng ($\Delta_{\mathrm{eq}}$ / `ns_drift`):** Chiếu tổ hợp 4 mốc thô $[\mu_x,\, x_L,\, \bar{x}_{24},\, \sigma_x - 1]$ qua phép phân rã hạng thấp (`ns_rank = 8`) theo chân trời $H$ để học độ dịch kéo quỹ đạo từ mức trung bình cục bộ $\mu_x$ quay về cân bằng:
     $$\hat{Y} = \hat{Y}_{\mathrm{mod}} \odot \sigma_{\mathrm{eff}} + \mu_x + \Delta_{\mathrm{eq}}$$
  *(Lưu ý khởi tạo thông minh ở `_reset_residual_heads`: ban đầu trọng số của `ns_horizon`, `boundary_skip`, `phase_net` đều được khởi tạo sát `0`, còn bias của cổng phương sai đặt dương để ở Epoch 0 mô hình xuất phát êm ngay tại phép đồng nhất của `RevIN`, không gây sốc gradient lúc mới train!)*

---

### SLIDE 10 & 11: Giao thức Thực nghiệm Công bằng & Đột phá Tốc độ

* **HOW (Đảm bảo công bằng tuyệt đối — Slide 10):**
  * Tổng cộng **48 lượt huấn luyện** (`4 mô hình × 4 chân trời × 3 seed 0, 1, 2`) trên cùng hạ tầng **Kaggle Dual NVIDIA Tesla T4 (15 GB × 2)**.
  * Cùng bộ tối ưu `AdamW (lr = 5e-4, weight_decay = 5e-4)`, giảm `0.5×` mỗi epoch, tối đa `10 epochs` (`Early Stopping patience = 3`), `batch_size = 512`, `train_stride = 4`.
  * Đánh giá **100% cửa sổ** Val và Test ở `stride = 1` bằng `DeviceWindowLoader` (nạp sẵn tensor lên VRAM để cắt cửa sổ zero-copy không tốn băng thông CPU–GPU). Lưu `best.pt` theo `val_mse` nhỏ nhất rồi mới chấm `test_set` **đúng 1 lần duy nhất**.
* **WHAT & WHY (Kiểm chứng tham số & Tốc độ — Slide 11):**
  * **Tham số cân bằng sát nút `~283K`:** `LSTM` (`278,776–289,384`, TB `282,856`), `xLSTM` (`280,424–291,032`, TB `284,504`), `Vanilla Transformer` (`282,206` cố định), `SpecPatch-xLSTM` (`272,343–299,799`, TB `282,903` — thậm chí gọn nhẹ nhất ở `H = 96, 192`!). $\Rightarrow$ Mọi cải thiện đều đến từ **thiết kế kiến trúc**, không phải do nhiều tham số hơn.
  * **Tốc độ vượt trội và tăng rất chậm theo $H$:**
    * `Vanilla Transformer`: Tăng vọt bậc hai từ `152.33s` (`H=96`) lên **`648.62s`** (`H=720`).
    * `LSTM`: ~`252.28s – 253.83s/lượt` (TB `252.85s`); `xLSTM`: `177.92s – 272.47s/lượt` (TB `236.18s`) do vòng lặp 96 bước.
    * **`SpecPatch-xLSTM` (Ours):** Chỉ mất **`41.98s – 58.20s/lượt`** (trung bình **`49.64s`**) — **nhanh gấp `4.8×` xLSTM, `5.1×` LSTM trung bình, và `11.1×` Transformer tại `H = 720`!**

---

### SLIDE 12 & 13: Phân tích Kết quả Định lượng & Kết luận

* **WHEN (Kết quả thực nghiệm 48 lượt trên Jena Climate — Slide 12):**
  1. **Tại ngắn hạn `H = 96` (16 giờ):** `SpecPatch-xLSTM` **đứng #1 tuyệt đối** cả về `MSE = 0.2412 ± 0.0002` (giảm **7.2%** so với Transformer `0.2599` và **7.4%** so với xLSTM `0.2606`) lẫn `MAE = 0.3139 ± 0.0001`, với độ lệch chuẩn cực nhỏ qua 3 seed.
  2. **Tại trung hạn `H = 192` (32 giờ) & `H = 336` (3.5 ngày):** `SpecPatch-xLSTM` tiếp tục dẫn đầu với biên độ ngày càng rộng: `MSE = 0.3196` (`-9.2%` vs Transformer `0.3518`) ở `H=192` và `MSE = 0.3975` (`-10.5%` vs Transformer `0.4439`) ở `H=336`.
  3. **Tại dài hạn `H = 720` (5 ngày):** `SpecPatch-xLSTM` đạt **`MSE = 0.4953 ± 0.0018`** (giảm **15.2%** so với Transformer `0.5839`, **15.6%** so với xLSTM `0.5868`, **17.3%** so với LSTM `0.5988`) và **`MAE = 0.5107 ± 0.0008`** (so với `0.5447` của Transformer), đồng thời chạy nhanh gấp **11.1 lần** (`58.20s` vs `648.62s`).
  4. **Lý do vật lý đằng sau bước nhảy vọt ở `H = 192..720`:** Khối **Hồi quy Cân bằng** (*Post-RevIN Equilibrium Reversion*) kết hợp **Chrono-Phase FiLM** loại bỏ sai số hệ thống do giữ cứng $\mu_x, \sigma_x$ của `RevIN` gốc khi dự báo sang nhiều chu kỳ ngày–đêm tiếp theo.
* **Hướng phát triển (Slide 13):** Mở rộng hướng hồi quy cân bằng thành chuẩn hóa Ornstein–Uhlenbeck độc lập với mô hình kết hợp tầng chiếu đa tạp nhiệt động lực học khả vi (Clausius–Clapeyron `VPmax(T)`, `VPdef = VPmax - VPact`, hình học tròn $S^1$ cho hướng gió `wd`) trong nghiên cứu khoa học chuyên sâu.

---

## PHẦN III. BỘ CÂU HỎI PHẢN BIỆN HỘI ĐỒNG & CÁCH TRẢ LỜI GỌN TRONG 30 GIÂY

### Câu 1: Đưa `Lịch Y_mark` của tương lai vào `Chrono-Phase FiLM` có bị rò rỉ dữ liệu (*Data Leakage*) không?
* **Trả lời:** Hoàn toàn **không bị rò rỉ**. `Y_mark` chỉ chứa 5 tọa độ trên tờ lịch (`Tháng, Ngày, Thứ, Giờ, Phút`) chứ không chứa bất kỳ giá trị đo thời tiết tương lai nào. Trong thực tế vận hành, khi đứng ở thời điểm hiện tại để dự báo 5 ngày tới, ta luôn biết chắc chắn bước thứ $h$ tương ứng với mấy giờ, ngày nào. Các mô hình chuẩn như *Informer, Autoformer, Vanilla Transformer* đều truyền `Y_mark` vào Decoder theo đúng cách này.

### Câu 2: Tại sao `Patch Tokenizer` của nhóm không tách độc lập từng kênh (*Channel-Independence*) như `PatchTST`?
* **Trả lời:** Có 2 lý do cốt lõi:
  1. *Về vật lý:* Trong khí quyển, 14 biến liên kết chặt chẽ theo phương trình trạng thái (áp suất giảm báo hiệu gió mạnh và mưa, nhiệt độ quyết định áp suất hơi bão hòa). Tách độc lập kênh làm đứt gãy hoàn toàn thông tin dự báo chéo này.
  2. *Về tốc độ:* Tách kênh làm số chuỗi qua mạng nhân lên `14 lần` (`14 × B`). Nhóm dùng `Conv1d` trộn trực tiếp `19 kênh` (`14 biến + 5 lịch`) thành `11 patch` kích thước `(B, 11, 112)` nên vừa giữ trọn tương quan liên biến, vừa chạy nhanh gấp nhiều lần.

### Câu 3: Tại sao trong code lại tắt `AMP` (`autocast(enabled=False)`, ép về `float32`) ở nhánh `rFFT` và bên trong `xLSTM`?
* **Trả lời:** Khi huấn luyện Mixed Precision (`FP16`) trên GPU Tesla T4, dải biểu diễn của `float16` chỉ tới `65,504`. Trong khi đó, cổng hàm mũ `exp(...)` của `xLSTM` và phép tích lũy biến đổi Fourier `rFFT` trên 96 bước rất nhạy cảm về độ chính xác số học, dễ gây tràn số (`Inf/NaN`) hoặc mất độ phân giải pha ở `FP16`. Vì vậy nhóm chỉ tắt `autocast` cục bộ ở đúng 2 phép toán đó để đảm bảo ổn định tuyệt đối (độ lệch chuẩn MSE tại `H=96` chỉ `±0.0002`), còn các lớp Linear/Conv vẫn hưởng trọn tốc độ Tensor Cores `FP16`.

### Câu 4: Tại sao `AttnPool` không thay thế hoàn toàn bước cuối $h_{11}$ mà lại viết dạng cộng dư `h[:, -1] + h_pool`?
* **Trả lời:** Vì trong dự báo chuỗi thời gian, patch cuối cùng $h_{11}$ mang thông tin biên sát thời điểm hiện tại nhất ($t = L$), cực kỳ quan trọng cho các bước dự báo đầu tiên; còn `h_pool` tóm tắt xu hướng toàn cục suốt 16 giờ qua. Cộng dư `h[:, -1] + h_pool` qua `LayerNorm` giúp mô hình vừa không mất điểm neo hiện tại, vừa không bị nút cổ chai quên mất quá khứ.

### Câu 5: Sự khác biệt giữa `Hồi quy Cân bằng` của nhóm và `RevIN Denorm` chuẩn là gì?
* **Trả lời:** `RevIN Denorm` chuẩn cộng cứng 100% trung bình cửa sổ quá khứ $\mu_x$ và nhân cứng $\sigma_x$ cho mọi bước tương lai — tức ngầm giả định thời tiết là bước ngẫu nhiên (*Martingale*), nếu 16 giờ qua nắng nóng bất thường thì 5 ngày tới cũng nóng y hệt. Ngược lại, khối `Hồi quy Cân bằng` của nhóm dùng cổng Sigmoid tiết chế dần phương sai $\sigma_{\mathrm{eff}}$ và học độ trôi hạng thấp từ 4 mốc $(\mu_x, x_L, \bar{x}_{24}, \sigma_x - 1)$ để kéo dự báo ở chân trời xa quay dần về trạng thái cân bằng khí hậu thực tế.
