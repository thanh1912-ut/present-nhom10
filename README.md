# Dự báo chuỗi thời gian khí tượng đa biến trên Jena Climate (4 mô hình môn học)

Dự án môn học đối sánh công bằng 4 kiến trúc dự báo chuỗi thời gian đa biến dài hạn (`14 -> 14`, cửa sổ quá khứ `L = 96`, chân trời `H ∈ {96, 192, 336, 720}`) trên bộ dữ liệu khí tượng **Jena Climate (2009–2016)** trong cùng ngân sách tham số quanh `~283K`:

- **`lstm`**: LSTM 2 tầng + đầu chiếu phân rã hạng thấp.
- **`xlstm`**: xLSTM `[1:1]` gồm 1 khối `mLSTM` (bộ nhớ ma trận song song) + 1 khối `sLSTM` (cổng hàm mũ ổn định hóa) + đầu chiếu phân rã.
- **`transformer`**: Vanilla Transformer 2 tầng Encoder / 1 tầng Decoder + `DataEmbedding` và giải mã 1 lần không rò rỉ nhãn.
- **`spxlstm` (`SpecPatch-xLSTM`, đề xuất)**: gom patch chồng lấn đa biến (`96 -> 11` token) + lõi `xLSTM [1:1]` + `AttnPool` + nhánh phổ `rFFT` lọc cổng và 4 neo biên + điều chế pha lịch `Chrono-Phase FiLM` + tầng hồi quy cân bằng sau `RevIN`.

> **Trạng thái (cập nhật 25/11/2026):**
> - Toàn bộ 48 lượt thực nghiệm thật (`4 mô hình × 4 chân trời × 3 seed {0, 1, 2}`) đã hoàn tất trên Kaggle Dual NVIDIA Tesla T4; kết quả gốc lưu tại `results/runs/*.json` và tổng hợp trong `results/benchmark_summary.csv`, `results/benchmark_runs.csv`.
> - Mã nguồn đã được chuẩn hóa theo quy ước `FORMAT_XRAY.md`, vượt qua kiểm tra `check_style.py` (`23 files, 0 problems`), toàn bộ `12/12` test `pytest` trên dữ liệu giả (CPU), kiểm chứng tương đương số học `max_abs_diff = 0.0` với bản gốc trên cả 4 chân trời, và nạp thành công checkpoint cũ dùng khoá `model_state_dict`.

## Hướng dẫn chạy nhanh (dành cho người xem GitHub)

Repo này **đã chứa sẵn** kết quả của 48 lượt thực nghiệm (`results/`) và toàn bộ biểu đồ (`docs/figures/`), nên bạn có thể xem, tái tạo bảng/biểu đồ và chạy test mà **không cần GPU, không cần tải dữ liệu, không cần train lại**. Chỉ khi muốn huấn luyện lại từ đầu mới cần tải bộ dữ liệu Jena Climate (Mục B).

**Yêu cầu:** Python 3.9 trở lên, `git`. GPU là tùy chọn (chỉ cần khi train lại đầy đủ).

### Bước 0. Tải mã nguồn và cài thư viện

```bash
git clone https://github.com/thanh1912-ut/present-nhom10.git
cd present-nhom10

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### A. Xem kết quả, không cần dữ liệu (khuyến nghị cho người xem)

| Mục đích | Lệnh | Kết quả |
| --- | --- | --- |
| Xem bảng kết quả 4 mô hình | mở `results/benchmark_summary.md` | Bảng MSE/MAE (mean ± std, 3 seed) |
| Xem biểu đồ, sơ đồ kiến trúc | mở thư mục `docs/figures/` | PNG / PDF / SVG |
| Xem báo cáo và kịch bản thuyết trình | mở thư mục `docs/` | `.docx` và `.md` |
| Đếm tham số 4 mô hình (cân bằng `~283K`) | `python profile_models.py` | Bảng tham số theo `H = 96, 192, 336, 720` |
| Tổng hợp lại bảng từ 48 file JSON | `python run_benchmark.py --aggregate-only` | Ghi đè `results/benchmark_*.{csv,json,md}` |
| Vẽ lại toàn bộ biểu đồ | `python plot_results.py --runs-csv results/benchmark_runs.csv --output-dir docs/figures --which all` | Ghi đè các hình trong `docs/figures/` |
| Chạy bộ kiểm thử (12 test, CPU, ~6 giây) | `python -m pytest -q tests` | `12 passed` |

### B. Train lại từ đầu (cần dữ liệu thật)

1. **Tải dữ liệu Jena Climate** (file `jena_climate_2009_2016.csv`) và đặt vào thư mục `data/`:

   ```bash
   mkdir -p data
   curl -L -o data/jena.zip https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip
   unzip data/jena.zip -d data
   ```

   (Hoặc tải thủ công từ Kaggle: tìm "Jena Climate 2009-2016".)

2. **Tiền xử lý** (thay lỗi cảm biến `-9999.0`, chia 70/10/20, chuẩn hóa Z-score chỉ trên Train):

   ```bash
   python prepare_data.py --raw-csv data/jena_climate_2009_2016.csv --output-dir data/daxuly
   ```

3. **Chạy thử nhanh** bằng mô hình thu nhỏ `smoke_tiny` (chạy được trên CPU, vài phút):

   ```bash
   bash scripts/run_smoke.sh
   ```

4. **Train một mô hình** (ví dụ mô hình đề xuất `spxlstm`, chân trời 96, seed 0):

   ```bash
   python train.py --data-dir data/daxuly --profile spxlstm --pred-len 96 --seed 0 --epochs 10 --patience 3
   python evaluate.py --checkpoint checkpoints/spxlstm_H96_seed0/best.pt --data-dir data/daxuly --split test
   ```

   Chọn `--profile` trong `lstm`, `xlstm`, `transformer`, `spxlstm`; chọn `--pred-len` trong `96`, `192`, `336`, `720`.

5. **Chạy lại đủ 48 lượt** (`4 mô hình × 4 chân trời × 3 seed`, nên dùng GPU; tự bỏ qua lượt đã xong):

   ```bash
   RAW_CSV=data/jena_climate_2009_2016.csv bash scripts/run_benchmark.sh
   ```

   Hoặc dùng notebook `notebooks/kaggle_train.ipynb` trên Kaggle với 2×Tesla T4.

> **Lưu ý:** `LSTM` và `xLSTM` chạy tuần tự 96 bước nên rất chậm trên CPU. Nếu không có GPU, chỉ nên dùng Mục A hoặc profile `smoke_tiny`. Thư mục `data/` và `checkpoints/` được `.gitignore` bỏ qua nên sẽ không bị đẩy lên GitHub. Mô tả chi tiết kiến trúc, bảng kết quả và cấu trúc thư mục xem các mục bên dưới.

## 1. Kiến trúc

```text
Đầu vào X (B, 96, 14) + lịch X_mark (B, 96, 5) + lịch tương lai Y_mark (B, 48+H, 5)
        │
        ▼
RevIN Norm theo từng cửa sổ: x_norm = (X - μ_x) / σ_x   (lưu μ_x, σ_x để giải chuẩn hoá)
        │
        ├─ lstm        : 2-layer LSTM (hidden=140) ─► bước cuối h_96 ─► Linear(140 → 14×16) ─► Linear(16 → H) ─► RevIN Denorm
        ├─ xlstm       : Linear(14 → 128) ─► mLSTMBlock + sLSTMBlock ─► h_96 ─► Linear(128 → 14×16) ─► Linear(16 → H) ─► RevIN Denorm
        ├─ transformer : DataEmbedding(X, X_mark) ─► 2 Enc ─► 1 Dec(start_48 + zeros_H, Y_mark) ─► Linear(96 → 14) ─► RevIN Denorm
        └─ spxlstm     :
             ├─ Nhánh chính : Conv1d Patch (19 → 112, P=16, S=8 ⇒ 11 token) ─► xLSTM [1:1] ─► AttnPool (h_11 + h_pool) ─► channel_proj
             ├─ Nhánh phổ   : rFFT (K=16 tần số thấp, FP32) × sigmoid(spec_gate(h_traj)) + 4 neo biên ─► spec_proj
             ├─ Hợp nhất    : Horizon Proj(rank=22 → H) + boundary_skip(4 → H) ─► Y_base
             ├─ Căn pha     : Chrono-Phase FiLM(Y_mark + 6 sóng sin/cos giờ/tháng, ctx) ─► Y_mod = Y_base·(1 + 0.25·tanh(γ)) + β
             └─ Hồi quy CB  : σ_eff = 1 + g_σ·(σ_x - 1), Y_hat = Y_mod·σ_eff + μ_x + Δ_eq(μ_x, x_L, mean_24, σ_x - 1)
```

Các điểm thiết kế cốt lõi:
- **Không rò rỉ dữ liệu tương lai:** `StandardScaler` chỉ fit trên 70% Train; `TransformerForecaster` xoá `y_dec` ngay đầu `forward` và chỉ đưa `48` bước quá khứ + `H` số `0` vào Decoder; `SpecPatchxLSTMForecaster` chỉ dùng tọa độ lịch tất định `Y_mark` (không dùng nhãn đo tương lai).
- **Bảo toàn tương quan 14 biến khí tượng:** `Patch Tokenizer` dùng `Conv1d(19 -> 112)` trộn trực tiếp cả 14 biến và 5 dấu lịch thay vì tách độc lập từng kênh, rút độ dài chuỗi qua `xLSTM` đi `8.7×` (`96 -> 11`).
- **Ổn định số học khi bật AMP (`FP16`):** tự tắt `autocast` cục bộ (`float32`) bên trong vòng lặp cổng hàm mũ `sLSTM`, phép nhân song song `mLSTM` và biến đổi Fourier `rFFT`.
- **Khởi tạo residual an toàn:** các đầu tăng cường của `spxlstm` (`boundary_skip`, `ns_horizon`, lớp cuối `phase_net`) khởi tạo gần `0` và bias cổng phương sai đặt dương (`2.0`) để ở epoch 0 mô hình bắt đầu êm tại phép giải chuẩn hoá `RevIN`.
- **Giao diện thống nhất:** mọi mô hình đều triển khai `describe()` và `trainable_parameters()`, giữ nguyên 100% tên khoá `state_dict` so với bản gốc.

## 2. Các profile (để làm đối sánh)

Khai báo trong `configs/profiles.yaml`. Số lượng tham số huấn luyện được đo trực tiếp bằng `python profile_models.py` (`seq_len = 96`, `label_len = 48`, `num_features = 14`, `stamp_dim = 5`):

| Profile | Kiến trúc | `H = 96` | `H = 192` | `H = 336` | `H = 720` | Tham số TB | Ghi chú |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `lstm` | 2-layer LSTM (`hidden=140`, `rank=16`) | 278,776 | 280,408 | 282,856 | 289,384 | 282,856 | Baseline hồi quy chuẩn |
| `xlstm` | mLSTM + sLSTM (`d=128`, `heads=4`, `rank=16`) | 280,424 | 282,056 | 284,504 | 291,032 | 284,504 | Baseline Extended LSTM |
| `transformer` | 2-Enc / 1-Dec (`d=96`, `heads=4`, `d_ff=208`) | 282,206 | 282,206 | 282,206 | 282,206 | 282,206 | Baseline Attention toàn cục |
| **`spxlstm`** | Patch-xLSTM + rFFT + Chrono-FiLM + EQ RevIN | **272,343** | **276,567** | 282,903 | 299,799 | 282,903 | Mô hình đề xuất |
| `smoke_tiny` | Bản `spxlstm` thu nhỏ (`seq=32`, `pred=16`, `d=16`) | — | — | — | — | 12,921 | Dùng cho test và chạy thử CPU |

Mọi siêu tham số cửa sổ (`--seq-len`, `--label-len`, `--pred-len`, `--dropout`) đều ghi đè được qua cờ CLI của `train.py` và `run_benchmark.py`.

## 3. Cài đặt

Yêu cầu Python 3.9 trở lên và PyTorch >= 2.1:

```bash
pip install -r requirements.txt
```

Không cần tải trọng số pretrained từ mạng; trên GPU NVIDIA Tesla T4 (Kaggle Dual T4), chế độ `--amp auto` tự chọn `fp16` và trên CPU tự chuyển về `off`.

## 4. Chuẩn bị dữ liệu

**Bộ dữ liệu:** Jena Climate (2009–2016), trạm khí tượng Viện Max Planck (Jena, Đức), tần suất 10 phút/mẫu, `420,551` dòng × `14` biến khí tượng (`p`, `T`, `Tpot`, `Tdew`, `rh`, `VPmax`, `VPact`, `VPdef`, `sh`, `H2OC`, `rho`, `wv`, `max. wv`, `wd`).

Quy trình trong `dataset/jena.py`:
1. Thay toàn bộ giá trị lỗi cảm biến `-9999.0` bằng `0.0` (`20` dòng vào ngày 13/07/2015 ở cột `wv` và `max. wv`).
2. Chia tuần tự theo thời gian `70% Train (294,385) / 10% Val (42,056) / 20% Test (84,110)`; chỉ fit `mean/std` của Z-score trên tập Train.
3. Tạo ma trận dấu thời gian 5 chiều `[Month, Day, Weekday, Hour, Minute]` chuẩn hoá về `[-0.5, 0.5]`.
4. Dùng kỹ thuật lùi biên (`Border Overlap` chuẩn Informer: `border1s = [0, n_train - L, N - n_test - L]`) khi tạo cửa sổ trượt cho Val và Test để giữ trọn cửa sổ đầu kỳ mà không rò rỉ nhãn.

Chạy tiền xử lý từ file CSV thô:

```bash
python prepare_data.py --raw-csv data/jena_climate_2009_2016.csv --output-dir data/daxuly
```

Đầu ra gồm `data_scaled.npy`, `data_stamp.npy`, `scaler_stats.npz` và `metadata.json`. Notebook khám phá tiền xử lý gốc nằm ở `notebooks/xulydata.ipynb`.

## 5. Dùng trong bài báo cáo và thuyết trình môn học

Thư mục này chứa trọn bộ mã nguồn, kết quả 48 lượt, biểu đồ và tài liệu thuyết trình của **bài tập môn học (4 mô hình trên Jena Climate)**, tách riêng khỏi các nhánh nghiên cứu khoa học mở rộng.

- Tài liệu thuyết trình & báo cáo trong `docs/`:
  - `docs/Bao_cao_IEEE_SpecPatch_xLSTM.docx`: báo cáo chuẩn IEEE của nhóm.
  - `docs/Kich_ban_Thuyet_trinh_Nhom_9.docx`: kịch bản phân vai trình bày.
  - `docs/Huong_dan_Thuyet_trinh_5W1H_Chi_tiet.md` và `.docx`: hướng dẫn giải phẫu kiến trúc 5W1H từng slide (Slide 1 → 13) kèm bộ câu hỏi phản biện.
- Tái tạo bảng tổng hợp và biểu đồ báo cáo từ 48 file JSON đã lưu (không cần train lại):

```bash
python run_benchmark.py --aggregate-only
python plot_results.py --runs-csv results/benchmark_runs.csv --output-dir docs/figures --which all
```

## 6. Train, bảng baseline, bảng kết quả

### Lệnh chạy

Huấn luyện 1 mô hình (lưu `best.pt`, `last.pt`, `summary.json`, `log.jsonl` vào `checkpoints/<run-name>/`):

```bash
python train.py --data-dir data/daxuly --profile spxlstm --pred-len 96 --seed 0 --epochs 10 --patience 3
```

Huấn luyện tiếp từ `last.pt` và đánh giá lại trên `best.pt`:

```bash
python train.py --data-dir data/daxuly --profile spxlstm --pred-len 96 --seed 0 --resume checkpoints/spxlstm_H96_seed0/last.pt
python evaluate.py --checkpoint checkpoints/spxlstm_H96_seed0/best.pt --data-dir data/daxuly --split test
```

Chạy trọn bộ 48 lượt (`4 mô hình × 4 chân trời × 3 seed`, tự phân tải đa GPU, bỏ qua lượt đã xong và tiếp tục từ `last.pt`):

```bash
bash scripts/run_benchmark.sh
```

Chạy thử nhanh với profile `smoke_tiny`:

```bash
bash scripts/run_smoke.sh
```

### Bảng kết quả thực nghiệm thật trên tập Test (cập nhật 25/11/2026)

Nguồn số liệu: **chạy thật** 48 lượt trên Kaggle Dual NVIDIA Tesla T4 (`seq_len = 96`, `batch_size = 512`, `train_stride = 4`, `AdamW lr = 5e-4`, `weight_decay = 5e-4`, `epochs = 10`, `patience = 3`, chấm 100% cửa sổ Val/Test ở `stride = 1`), trích trực tiếp từ `results/benchmark_summary.csv` và `results/benchmark_runs.csv` (Mean ± Std với `ddof = 0` qua 3 seed `{0, 1, 2}`).

#### Bảng 6.1. Độ chính xác dự báo đa biến `14 -> 14` (Test MSE / Test MAE, Z-score, thấp hơn là tốt hơn)

| Mô hình | `H = 96` (MSE / MAE) | `H = 192` (MSE / MAE) | `H = 336` (MSE / MAE) | `H = 720` (MSE / MAE) |
| --- | --- | --- | --- | --- |
| `lstm` | 0.2691 ± 0.0002 / 0.3267 ± 0.0002 | 0.3644 ± 0.0011 / 0.3995 ± 0.0009 | 0.4598 ± 0.0013 / 0.4649 ± 0.0007 | 0.5988 ± 0.0007 / 0.5483 ± 0.0008 |
| `xlstm` | 0.2606 ± 0.0019 / 0.3211 ± 0.0017 | 0.3527 ± 0.0021 / 0.3954 ± 0.0013 | 0.4459 ± 0.0023 / 0.4618 ± 0.0010 | 0.5868 ± 0.0029 / 0.5478 ± 0.0011 |
| `transformer` | 0.2599 ± 0.0013 / 0.3224 ± 0.0010 | 0.3518 ± 0.0005 / 0.3943 ± 0.0001 | 0.4439 ± 0.0007 / 0.4597 ± 0.0005 | 0.5839 ± 0.0027 / 0.5447 ± 0.0013 |
| **`spxlstm`** | **0.2412 ± 0.0002 / 0.3139 ± 0.0001** | **0.3196 ± 0.0012 / 0.3835 ± 0.0005** | **0.3975 ± 0.0024 / 0.4432 ± 0.0012** | **0.4953 ± 0.0018 / 0.5107 ± 0.0008** |

`spxlstm` đứng #1 trên toàn bộ 4 chân trời ở cả MSE và MAE, giảm MSE từ `7.2%` (`H = 96`) đến `15.2%` (`H = 720`) so với `transformer` và `15.6%` (`H = 720`) so với `xlstm`.

#### Bảng 6.2. Thời gian huấn luyện trung bình (giây / lượt, Kaggle Dual T4, cập nhật 25/11/2026)

| Mô hình | `H = 96` (s) | `H = 192` (s) | `H = 336` (s) | `H = 720` (s) | Trung bình (s) | Tăng tốc của `spxlstm` tại `H = 720` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lstm` | 252.28 | 252.35 | 252.95 | 253.83 | 252.85 | 4.4× |
| `xlstm` | 232.22 | 272.47 | 262.09 | 177.92 | 236.18 | 3.1× |
| `transformer` | 152.33 | 202.30 | 304.03 | 648.62 | 326.82 | **11.1×** |
| **`spxlstm`** | **41.98** | **48.64** | **49.72** | **58.20** | **49.64** | 1.0× |

*(Lưu ý: `xlstm` ở `H = 720` dừng sớm theo early stopping ở ít epoch hơn nên thời gian trung bình còn 177.92s; tính bình quân 4 chân trời `spxlstm` nhanh hơn `4.8×` so với `xlstm`, `5.1×` so với `lstm` và `6.6×` so với `transformer`.)*

## 7. Benchmark phụ và kiểm chứng tương đương

- **Kiểm toán cân bằng tham số:** chạy `python profile_models.py` để xác minh cả 4 kiến trúc giữ trung bình `282K–285K` tham số ở mọi chân trời.
- **Kiểm chứng tương đương số học sau tái cấu trúc (chạy thử cục bộ ngày 25/11/2026):** nạp cùng trọng số giữa 4 mô hình mới (`models/*.py`) và 4 mô hình gốc trên cả 4 chân trời `H ∈ {96, 192, 336, 720}` cho sai khác tối đa `max_abs_diff = 0.0`, cùng 100% tên khoá `state_dict` và cùng chính xác số lượng tham số.
- **Tương thích checkpoint cũ:** nạp thử trực tiếp checkpoint cũ định dạng `model_state_dict` (`spxlstm_H96_seed0/best.pt`, `272,343` tham số, 74 tensor) bằng `load_checkpoint` + `extract_model_state` với `strict=True` thành công không lỗi.

## 8. Test

Chạy toàn bộ bộ test (không cần dữ liệu thật hay kết nối mạng) và kiểm tra chuẩn định dạng mã nguồn:

```bash
python -m pytest -q tests
python check_style.py .
```

Kết quả đo thực tế ngày 25/11/2026: **`12 passed`** (`pytest`, Python 3.9.6 + PyTorch 2.8.0) và **`23 files, 0 problems`** (`check_style.py`).

Danh sách 12 test:
- `tests/test_dataset.py`:
  - `test_prepare_jena_replaces_sensor_errors_and_fits_train_only`: xác minh thay `-9999.0 -> 0.0` và scaler chỉ tính trên tập Train.
  - `test_split_borders_and_window_shapes`: kiểm tra ranh giới chia 70/10/20 có lùi biên `seq_len` và kích thước tensor đầu ra.
  - `test_device_window_loader_matches_pytorch_dataloader`: đối chiếu `DeviceWindowLoader` khớp từng bit với `DataLoader` chuẩn.
- `tests/test_models.py`:
  - `test_four_models_output_shapes_and_finite`: kiểm tra kích thước `(B, H, 14)` và tính hữu hạn của 4 mô hình.
  - `test_parameter_parity_at_h96`: khóa chặt số tham số tại `H = 96` (`278,776 / 280,424 / 282,206 / 272,343`).
  - `test_models_expose_describe_and_trainable_parameters`: kiểm tra `describe()` và `trainable_parameters()` khớp nhau.
  - `test_transformer_ignores_y_dec_and_keeps_causal_decoder`: kiểm tra không rò rỉ nhãn `y_dec` và mặt nạ nhân quả của Decoder.
  - `test_mlstm_parallel_matches_sequential_recurrence`: xác nhận công thức `mLSTM` song song khớp truy hồi ma trận tuần tự.
  - `test_spxlstm_works_without_marks_and_without_norm`: kiểm tra `spxlstm` chạy an toàn khi thiếu lịch hoặc tắt `RevIN`.
  - `test_unknown_arch_raises_value_error`: kiểm tra báo lỗi `ValueError` khi tên kiến trúc không hợp lệ.
- `tests/test_smoke_train.py`:
  - `test_prepare_train_resume_evaluate_smoke`: chạy end-to-end `prepare_data -> train (1 epoch) -> resume (2 epochs) -> evaluate` trên CPU và kiểm tra nạp checkpoint legacy `model_state_dict`.
  - `test_profile_aggregate_and_plot_smoke`: chạy `profile_models`, `run_benchmark --aggregate-only`, và `plot_results --which all`.

## 9. Cấu trúc

```text
present-nhom10/
  prepare_data.py                tiền xử lý CSV Jena Climate thành mảng Z-score chống rò rỉ
  train.py                       huấn luyện 1 mô hình, ghi best.pt, last.pt, summary.json, log.jsonl
  evaluate.py                    đánh giá checkpoint (mới hoặc legacy) trên train/val/test
  profile_models.py              kiểm toán số lượng tham số của 4 mô hình theo chân trời
  run_benchmark.py               điều phối chạy 48 lượt (đa GPU, bỏ qua/chạy tiếp) và tổng hợp bảng
  plot_results.py                vẽ biểu đồ tốc độ, bảng kết quả MSE/MAE, bảng thời gian và sơ đồ kiến trúc
  check_style.py                 kiểm tra quy ước mã nguồn (không comment, docstring, dòng trống, type hint, độ dài <=130)
  models/
    __init__.py                  file rỗng 0 dòng
    lstm.py                      mô hình LSTM 2 tầng + đầu chiếu phân rã + RevIN
    xlstm.py                     CausalConv1d, BlockDiagonalLinear, mLSTMBlock, sLSTMBlock, xLSTMForecaster
    transformer.py               PositionalEncoding, DataEmbedding, Vanilla Transformer Encoder-Decoder
    spxlstm.py                   kiến trúc đề xuất SpecPatchxLSTMForecaster
    model.py                     hàm factory build_model từ cấu hình profile
  dataset/
    __init__.py                  file rỗng 0 dòng
    jena.py                      tiền xử lý Jena, JenaMultivariateDataset và DeviceWindowLoader
  utils/
    __init__.py                  file rỗng 0 dòng
    helpers.py                   đọc YAML profile, seed, AMP, atomic_save, load_checkpoint, RunTracker
    metrics.py                   tính MSE/MAE, inverse_scale, tổng hợp báo cáo CSV/JSON/Markdown
  configs/
    profiles.yaml                cấu hình mặc định và 5 profile (lstm, xlstm, transformer, spxlstm, smoke_tiny)
  scripts/
    run_benchmark.sh             script bash tái lập trọn bộ 48 lượt và vẽ biểu đồ
    run_smoke.sh                 script bash chạy thử nhanh bằng smoke_tiny và kiểm tra evaluate
  notebooks/
    kaggle_train.ipynb           notebook Kaggle 2×T4 chạy test, 48 lượt (có skip/resume) và hiển thị biểu đồ
    xulydata.ipynb               notebook khám phá và kiểm chứng tiền xử lý Jena Climate gốc
  tests/
    conftest.py                  thiết lập sys.path và fixture dữ liệu Jena giả
    fake_jena.py                 sinh CSV Jena tổng hợp có chèn lỗi cảm biến -9999.0
    test_dataset.py              test tiền xử lý, lùi biên và DeviceWindowLoader
    test_models.py               test 4 mô hình, cân bằng tham số, mLSTM song song và chống rò rỉ
    test_smoke_train.py          test end-to-end train, resume, evaluate, aggregate và plot
  results/
    runs/*.json                  48 file kết quả JSON thực nghiệm thật (4 mô hình × 4 chân trời × 3 seed)
    benchmark_runs.csv           bảng chi tiết 48 lượt tổng hợp bởi run_benchmark.py
    benchmark_summary.csv        bảng tổng hợp mean ± std theo mô hình và chân trời
    benchmark_summary.json       bản JSON đầy đủ của runs và summary
    benchmark_summary.md         bảng Markdown đối sánh 4 mô hình
    real_jena_infer_showcase.npz chuỗi suy luận mẫu thật trên Jena dùng để vẽ sơ đồ kiến trúc
  docs/
    Bao_cao_IEEE_SpecPatch_xLSTM.docx          báo cáo học phần định dạng IEEE
    Kich_ban_Thuyet_trinh_Nhom_9.docx          kịch bản trình bày nhóm
    Huong_dan_Thuyet_trinh_5W1H_Chi_tiet.md    cẩm nang 5W1H từng slide (đã đồng bộ số liệu 48 lượt)
    Huong_dan_Thuyet_trinh_5W1H_Chi_tiet.docx  bản Word hướng dẫn thuyết trình 5W1H
    figures/                                   27 file biểu đồ, bảng chỉ số và sơ đồ kiến trúc (PNG/PDF/SVG)
  checkpoints/.gitkeep           thư mục lưu checkpoint cục bộ (git bỏ qua nội dung)
  logs/.gitkeep                  thư mục lưu log shell (git bỏ qua nội dung)
  requirements.txt               danh sách thư viện Python
  .gitignore                     loại trừ dữ liệu, checkpoint, cache và log
  README.md                      tài liệu hướng dẫn tổng quan dự án
```

## 10. Đã tham khảo từ bài báo và nguồn nào

| Nguồn / Bài báo | Thành phần tham khảo trong dự án |
| --- | --- |
| Hochreiter & Schmidhuber (1997), *Long Short-Term Memory* | Kiến trúc hồi quy baseline trong `models/lstm.py` |
| Beck et al. (NeurIPS 2024), *xLSTM: Extended Long Short-Term Memory* | Cổng hàm mũ ổn định hóa `sLSTMBlock`, bộ nhớ ma trận song song `mLSTMBlock` và khối `[1:1]` trong `models/xlstm.py` |
| Vaswani et al. (NeurIPS 2017), *Attention Is All You Need* | Bộ mã hóa–giải mã Full Self-Attention trong `models/transformer.py` |
| Zhou et al. (AAAI 2021), *Informer* | Cấu trúc `DataEmbedding`, đầu vào Decoder `{start_tokens, zeros}` và kỹ thuật chia tập lùi biên `Border Overlap` |
| Kim et al. (ICLR 2022), *Reversible Instance Normalization (RevIN)* | Chuẩn hoá và giải chuẩn hoá theo từng cửa sổ để xử lý trượt phân phối theo mùa |
| Nie et al. (ICLR 2023), *PatchTST* | Ý tưởng gom patch chuỗi thời gian (được điều chỉnh sang gom đa biến bằng `Conv1d` trong `models/spxlstm.py`) |
| Perez et al. (AAAI 2018), *FiLM: Visual Reasoning with a General Conditioning Layer* | Cơ chế điều chế biên độ – pha `Chrono-Phase FiLM` theo lịch tương lai `Y_mark` |
| Max Planck Institute for Biogeochemistry (2009–2016) | Bộ dữ liệu gốc Jena Climate 10 phút (`420,551` dòng × `14` biến) |
| Dự án `x-ray` (`FORMAT_XRAY.md`, TriLiteNet style) | Bố cục thư mục, quy ước mã nguồn Python ngắn gọn, cấu trúc `profiles.yaml`, script shell, notebook và bộ kiểm tra |

## 11. Giới hạn đã biết

- **Phạm vi dữ liệu môn học:** kết quả 48 lượt trong thư mục này đo trên một trạm khí tượng duy nhất (Jena Climate, đơn vị Z-score); đánh giá đa trạm (ERA5, ETT) và phương pháp bảo toàn vật lý mở rộng thuộc nhánh nghiên cứu khoa học riêng.
- **Giao thức huấn luyện đồng bộ:** để hoàn thành 48 lượt trong giới hạn phiên Kaggle, các lượt chạy thật dùng `train_stride = 4` và tối đa `10 epochs` (`patience = 3`); vẫn chấm đầy đủ 100% cửa sổ Val và Test ở `stride = 1`.
- **Ràng buộc vật lý tường minh:** `SpecPatch-xLSTM` chưa áp tầng chiếu đa tạp nhiệt động lực học (như phương trình Clausius–Clapeyron cho `VPmax/VPdef` hay hình học vòng tròn cho hướng gió `wd`).
- **Môi trường không có GPU:** `LSTM` và `xLSTM` chạy tuần tự 96 bước sẽ rất chậm trên CPU; chỉ nên chạy `--profile smoke_tiny` hoặc `--aggregate-only` khi kiểm thử trên máy cá nhân không có CUDA.
