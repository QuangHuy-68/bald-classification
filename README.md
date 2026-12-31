# Bald Classification

Phân loại ảnh người **hói** (`bald`) và **không hói** (`notbald`) bằng transfer learning.

> Đây là đồ án môn học, không phải công cụ chẩn đoán y khoa.

---

## Quy trình

```
data/raw/ (ảnh gốc + metadata.csv + clip_scores.csv)
   │
   ▼  1. notebooks/01_preprocess.ipynb  (Tuyền)  ── gọi src/data/split.py, src/data/screen.py
data/splits/train.csv · val.csv · test.csv · removed.csv   + outputs/figures/eda_*.png
   │
   ├─▶ 2a. notebooks/02_train_resnet18.ipynb  (Huế, PyTorch)       → models/resnet18.pt
   └─▶ 2b. src/models/compare.py → src/train.py → ensemble.py (Keras) → models/*.keras
   │
   ▼  3. src/benchmark.py · src/evaluate.py  (Huy)  ── chọn model trên val, chạy test 1 lần
models/best_model.keras + *.threshold.json                 + outputs/reports · predictions · figures
   │
   ▼  4. app/app.py  (Huy)
App Streamlit 3 trang: Predict (dùng được cả .keras và .pt) · Model results · Dataset
```

| Bước | Đầu vào | Đầu ra | Định dạng |
|------|---------|--------|-----------|
| 1. Tiền xử lý | `data/raw/` | Danh sách ảnh của từng tập, ảnh bị loại và lý do | `.csv` (`filepath,label,original_name`) |
| 2. Train | `data/splits/*.csv` + ảnh gốc | Model đã train | `.keras` (TensorFlow) hoặc `.pt` (PyTorch) |
| 3. Đánh giá | Model + `val.csv` / `test.csv` | Ngưỡng quyết định, số liệu, dự đoán từng ảnh, biểu đồ | `.json`, `.txt`, `.csv`, `.png` |
| 4. App | Model + ngưỡng | Giao diện web | – |

Các file CSV **chỉ chứa đường dẫn và nhãn**, không chứa pixel. Mọi bước đọc ảnh qua cùng một hàm `load_image()` nên ảnh lúc train (Keras hay PyTorch), đánh giá và trong app được xử lý giống hệt nhau. `src/models/predictor.py` đọc được cả `.keras` lẫn `.pt`, nên đánh giá, benchmark và app không cần biết model viết bằng framework nào.

---

## Dữ liệu

Nguồn: [Hair loss Dataset – Kaggle (sithukaungset/hairlossdataset)](https://www.kaggle.com/datasets/sithukaungset/hairlossdataset), thư mục `data0330`.

```
data/
├── raw/
│   ├── bald/            bald_0001.jpg ... bald_0560.jpg
│   ├── notbald/         notbald_0001.jpg ... notbald_0554.jpg
│   ├── metadata.csv     Định dạng, kích thước, md5 của từng ảnh
│   └── clip_scores.csv  Điểm CLIP: ảnh chụp tóc thật / lạc đề / ảnh minh hoạ
└── splits/
    ├── train.csv        520 ảnh
    ├── val.csv          112 ảnh
    ├── test.csv         112 ảnh
    └── removed.csv      370 ảnh bị loại và lý do
```

Tên ảnh đã được chuẩn hoá thành `<nhãn>_<số thứ tự>.<đuôi>`, đuôi file khớp định dạng thật của ảnh. Tên gốc lưu trong cột `original_name`.

### Làm sạch và chia dữ liệu

Bộ dữ liệu lấy từ web nên có **rất nhiều ảnh gần trùng**: cùng một bức ảnh nhưng khác watermark (shutterstock, dreamstime…), khác kích thước hoặc khác viền. Nếu không lọc, khoảng 40% ảnh val/test có bản gần trùng trong train, làm kết quả đánh giá cao hơn thực tế. Ngoài ra còn có **ảnh vẽ, infographic, ảnh ghép nhiều người**, thậm chí ảnh xe hơi.

`src/data/split.py` (dựa trên notebook tiền xử lý của Tuyền và bộ lọc CLIP của Huế, có cải tiến):

1. **phash 64-bit**: hai ảnh có khoảng cách Hamming ≤ 6 là cùng một ảnh (quy tắc của Tuyền).
2. **Kiểm tra lần hai**: các cặp có phash 7–12 được so thêm bằng **dhash 256-bit**. Nếu dhash ≤ 58 thì cũng là ảnh trùng. Bước này bắt thêm 33 cặp mà phash bỏ sót, gồm cả cặp mang hai nhãn khác nhau.
3. Gom nhóm bắc cầu (A giống B, B giống C → cùng nhóm).
4. **Lọc bằng CLIP** (của Huế): bỏ ảnh có xác suất *lạc đề* hoặc *ảnh minh hoạ* ≥ 0.90. Nếu một ảnh bị đánh dấu thì bỏ cả nhóm trùng của nó. CLIP cần PyTorch nên điểm chỉ tính một lần (`python -m src.data.screen`) và lưu vào `data/raw/clip_scores.csv`.
5. Nhóm có **cả hai nhãn**: bỏ toàn bộ, vì không biết nhãn nào đúng. Nhóm chỉ có một nhãn: giữ **ảnh có độ phân giải lớn nhất**.
6. Chia **stratified 70 / 15 / 15** với seed 42.

| Bước                                | Số ảnh |
|-------------------------------------|-------:|
| Ban đầu                             | 1.114  |
| Bỏ ảnh lạc đề / minh hoạ (CLIP)     | −25    |
| Bỏ bản sao gần trùng                | −316   |
| Bỏ do nhãn mâu thuẫn                | −29    |
| **Còn lại**                         | **744** |

| Tập   | bald | notbald | Tổng |
|-------|-----:|--------:|-----:|
| train |  272 |     248 |  520 |
| val   |   58 |      54 |  112 |
| test  |   58 |      54 |  112 |

Notebook `notebooks/01_preprocess.ipynb` chạy toàn bộ bước trên và giải thích bằng hình (ảnh trùng tìm được, nhóm mâu thuẫn nhãn, ảnh bị CLIP loại, phân bố khoảng cách hash, ảnh trước / sau tiền xử lý). Chạy notebook hay chạy `python -m src.data.split` đều ra cùng một bộ CSV.

### Tiền xử lý ảnh

`load_image()` trong `src/data/dataset.py`:

1. Xoay ảnh theo EXIF, chuyển sang RGB. Ảnh có nền trong suốt được đặt lên nền trắng.
2. **Thêm viền thành ảnh vuông** 224×224, không cắt và không kéo giãn. Cắt có thể làm mất đỉnh đầu, kéo giãn làm méo hình dạng đầu. Màu viền là màu trung bình của ImageNet `(124, 116, 104)`.
3. Đọc được JPEG, PNG, WEBP, GIF, BMP và **HEIC** (ảnh iPhone).

Tăng cường ảnh (lật, xoay, phóng to, độ sáng, độ tương phản) chỉ dùng khi train: nằm trong model với Keras, nằm trong `transforms` với PyTorch.

### Hạn chế của dữ liệu

- **Ít ảnh:** chỉ còn 744 ảnh sau khi làm sạch, nên phải dùng transfer learning.
- **Nhãn mơ hồ:** nhiều ảnh `notbald` là ảnh cận da đầu tóc thưa, khó phân biệt với `bald`.
- **Có ảnh dán sai nhãn**, ví dụ phụ nữ tóc dài hoặc người tóc dày nằm trong lớp `bald`.
- Ảnh có nhiều góc chụp khác nhau (đỉnh đầu, trán, sau gáy, chân dung) và có watermark.

---

## Model

Có 2 hướng train, cùng dùng một bộ dữ liệu và cùng quy ước input / output:

| Notebook | Framework | Model |
|----------|-----------|-------|
| `notebooks/02_train_resnet18.ipynb` (Huế) | PyTorch | ResNet18, fine-tune toàn bộ, 8 epoch |
| `notebooks/03_train_keras.ipynb` | TensorFlow / Keras | MobileNetV2, EfficientNetV2-S, ConvNeXt-Tiny và ensemble 3 model |

**Tập test không được dùng ở bước nào trong phần này.**

### 1. So sánh nhanh 6 backbone Keras

Dùng `src/models/compare.py`. Cách làm:
- Giữ nguyên trọng số ImageNet của backbone, chỉ train một lớp logistic regression trên đặc trưng (linear probe).
- Chấm bằng cross-validation 5-fold × 3 lần trên train + val, tức 15 điểm cho mỗi backbone. Cách này ổn định hơn nhiều so với chỉ nhìn ~110 ảnh val.

| Backbone | Tham số | CV AUC | CV bal. acc |
|----------|--------:|-------:|------------:|
| ConvNeXt-Tiny | 27.8M | **0.952** ± 0.012 | **0.880** |
| EfficientNetV2-S | 20.3M | 0.949 ± 0.014 | 0.871 |
| DenseNet121 | 7.0M | 0.943 ± 0.014 | 0.857 |
| MobileNetV2 | 2.3M | 0.941 ± 0.019 | 0.868 |
| EfficientNetV2-B0 | 5.9M | 0.934 ± 0.021 | 0.852 |
| ResNet50V2 | 23.6M | 0.931 ± 0.016 | 0.842 |

Chênh lệch giữa các backbone chỉ cỡ một độ lệch chuẩn. Gộp đặc trưng của ConvNeXt-Tiny + EfficientNetV2-S + MobileNetV2 cho CV AUC **0.960**, cao hơn mọi backbone đơn lẻ. Vì vậy 3 backbone này được train rồi gộp lại.

Trước khi có bộ lọc CLIP, CV AUC của mọi backbone đều thấp hơn (ConvNeXt-Tiny 0.946, MobileNetV2 0.935). Tuy vậy, hai lần đo chấm trên hai tập ảnh khác nhau, nên mức tăng này gồm cả việc model học tốt hơn lẫn việc tập ảnh sạch hơn thì dễ chấm điểm hơn.

### 2. Train

Model Keras được train bằng `src/train.py` qua 2 giai đoạn:
1. Train lớp cuối trên đặc trưng đã trích.
2. Fine-tune phần cuối của backbone, có tăng cường ảnh, dừng sớm theo val loss.

Script giữ lại phiên bản có val loss thấp hơn. ResNet18 được train bằng vòng lặp PyTorch của Huế: lưu epoch có val loss thấp nhất.

| Model | Framework | Phiên bản giữ lại | Val AUC | Thời gian (CPU) |
|-------|-----------|-------------------|--------:|----------------:|
| MobileNetV2 | Keras | fine-tune 30% lớp cuối, 19 epoch | 0.982 | 3 phút |
| EfficientNetV2-S | Keras | fine-tune 15% lớp cuối, 7 epoch | 0.970 | 7 phút |
| ConvNeXt-Tiny | Keras | fine-tune 15% lớp cuối, 12 epoch | 0.964 | 22 phút |
| ResNet18 | PyTorch | epoch 2 / 8 | 0.978 | 9 phút |

### 3. Gộp model và chọn model

**Gộp model** (`src/models/ensemble.py`): model gộp lấy trung bình P(bald) của ConvNeXt-Tiny, EfficientNetV2-S và MobileNetV2, lưu thành 1 file `.keras`.

**Chọn model** (`notebooks/04_evaluate.ipynb`, `src/benchmark.py`):
- Model nào cũng được chọn ngưỡng riêng trên val.
- Xếp hạng theo **ROC-AUC trên val**, hoà thì xét balanced accuracy trên val.
- Model đứng đầu được copy thành `models/best_model.keras`.

> **Ghi chú minh bạch.** Quy tắc đầu tiên xếp theo balanced accuracy trên val. Quy tắc đó chọn ResNet18 chỉ vì hơn MobileNetV2 0.001 (chưa tới 1 ảnh). Balanced accuracy trên val được tính ở ngưỡng chọn trên chính tập val, nên vừa lạc quan vừa nhiễu. Vì vậy quy tắc được đổi sang ROC-AUC: chỉ số này không phụ thuộc ngưỡng.
>
> Lúc đổi quy tắc thì điểm test của ResNet18 đã được in ra trong notebook 02, nên lựa chọn này không hoàn toàn "mù" với tập test. Vì lý do đó, bảng dưới đây ghi điểm test của **tất cả** model, không chỉ model được chọn.

---

## Kết quả

### Model cuối cùng: `best_model.keras` = ensemble ConvNeXt-Tiny + EfficientNetV2-S + MobileNetV2

Đánh giá trên **tập test** (112 ảnh) với ngưỡng 0.52 chọn trên val:

| Accuracy | Balanced acc | Macro F1 | ROC-AUC |
|---------:|-------------:|---------:|--------:|
| **0.902** | **0.902** | **0.902** | **0.956** |

| | Precision | Recall | Ảnh |
|---|---:|---:|---:|
| notbald | 0.891 | 0.907 | 54 |
| bald | 0.912 | 0.897 | 58 |

### Benchmark

Mỗi model dùng ngưỡng chọn trên val của chính nó. Thời gian là thời gian dự đoán 1 ảnh trên CPU, giống như trong app.

| Model | Framework | File | CPU / ảnh | Val acc | Val AUC | Test acc | Test AUC |
|-------|-----------|-----:|----------:|--------:|--------:|---------:|---------:|
| **Ensemble 3 model** (`best_model`) | Keras | 195 MB | 193 ms | 0.938 | **0.988** | **0.902** | **0.956** |
| MobileNetV2 | Keras | 9 MB | 26 ms | **0.946** | 0.982 | 0.866 | 0.938 |
| ResNet18 (Huế) | PyTorch | 43 MB | 36 ms | **0.946** | 0.978 | 0.786 | 0.907 |
| EfficientNetV2-S | Keras | 79 MB | 91 ms | 0.902 | 0.970 | 0.866 | 0.943 |
| ConvNeXt-Tiny | Keras | 107 MB | 159 ms | 0.902 | 0.964 | 0.884 | 0.949 |

![Benchmark](outputs/figures/benchmark.png)

**Nhận xét**

- **Ensemble tốt nhất trên test** cả về accuracy lẫn AUC. Trung bình 3 backbone khác nhau làm giảm sai số của từng model riêng, điều này đã thấy từ bước cross-validation. Đổi lại, file nặng 195 MB và mỗi ảnh mất khoảng 0,2 giây.
- **Điểm val của mọi model đều lạc quan**: từ 0.90–0.95 trên val xuống 0.79–0.90 trên test. Lý do là epoch và ngưỡng của từng model đều được chọn trên cùng ~110 ảnh val. Chỉ điểm test là khách quan.
- **ResNet18 giảm mạnh nhất** (val 0.946 → test 0.786). Epoch tốt nhất là epoch 2 / 8, được chọn chỉ dựa vào val loss. Có thể ổn định hơn nếu train lâu hơn với learning rate nhỏ hơn, hoặc đóng băng backbone ở vài epoch đầu.
- **MobileNetV2 là lựa chọn nhẹ**: 9 MB, khoảng 25 ms một ảnh, test accuracy 0.866.
- Tập test chỉ có 112 ảnh, mỗi ảnh tương đương 0.9 điểm phần trăm. Chênh lệch 2–3 điểm giữa các model có thể chỉ là nhiễu.

### Phân tích lỗi (11 / 112 ảnh test đoán sai)

![Ảnh đoán sai](outputs/figures/best_model_test_misclassified.png)

| Loại lỗi | Số ảnh | Ví dụ |
|----------|------:|-------|
| **Nhãn sai, model đúng** | 3 | `notbald_0134` (hói trán rõ), `notbald_0167` (phụ nữ cạo trọc), `bald_0355` (phụ nữ tóc dài) |
| Ảnh cận tóc thưa: ranh giới bald / notbald mơ hồ | 5 | `bald_0140`, `bald_0158`, `bald_0281`, `notbald_0098`, `notbald_0159` |
| Sát ngưỡng | 1 | `bald_0557` (P = 0.51, ngưỡng 0.52) |
| Chân dung tóc ngắn / cạo hai bên | 2 | `bald_0094`, `notbald_0110` |

Các hình khác nằm trong `outputs/figures/best_model_test_*.png`: ma trận nhầm lẫn, ROC, phân bố xác suất.

---

## Quy ước model

Model phải tuân theo quy ước sau, nếu không code đánh giá và app sẽ báo lỗi:

| | Keras (`.keras`) | PyTorch (`.pt`) |
|---|---|---|
| Input | Ảnh RGB `224 × 224 × 3` từ `load_image()`, pixel 0–255. Chuẩn hoá nằm **trong** model | Cùng ảnh đó. Chuẩn hoá ImageNet nằm trong `src/models/torch_models.to_tensor()` |
| Output | 1 giá trị sigmoid = **P(bald)** | 2 logit `[notbald, bald]`, softmax[:, 1] = **P(bald)** |
| Lưu | `model.save("models/<tên>.keras")` | `save_checkpoint(model, "models/<tên>.pt")` (lưu kèm thứ tự lớp) |

- Nhãn: `notbald = 0`, `bald = 1`.
- Ngưỡng được chọn trên tập val và lưu tại `models/<tên model>.threshold.json`.
- `src/models/predictor.py` đọc được cả hai định dạng. `evaluate.py`, `benchmark.py` và app chỉ dùng predictor nên không cần biết model viết bằng framework nào.

---

## Cấu trúc dự án

```
├── .streamlit/config.toml        # Theme của app (sáng / tối), chỉnh màu ở đây, không dùng CSS
├── app/
│   ├── app.py                    # Điểm vào Streamlit: thanh điều hướng 3 trang
│   ├── dashboard_ui.py           # Đọc báo cáo có cache, lưới ảnh, dùng chung cho các trang
│   └── app_pages/
│       ├── predict.py            # Tải ảnh lên, dự đoán bald / notbald
│       ├── results.py            # Dashboard: benchmark, kết quả test, đường train, ảnh đoán sai
│       └── data.py               # Dashboard: ảnh bị loại, chia train / val / test, ảnh mẫu
├── data/
│   ├── raw/                      # Ảnh gốc, metadata.csv, clip_scores.csv
│   └── splits/                   # train / val / test / removed.csv
├── models/                       # *.keras, *.pt và ngưỡng *.threshold.json
├── notebooks/
│   ├── 01_preprocess.ipynb       # EDA, lọc CLIP, lọc ảnh trùng, chia dữ liệu      (Tuyền)
│   ├── 02_train_resnet18.ipynb   # Train ResNet18 bằng PyTorch, chạy được trên Colab (Huế)
│   ├── 03_train_keras.ipynb      # So sánh backbone, train 3 model Keras, ensemble
│   └── 04_evaluate.ipynb         # Benchmark, chọn model, đánh giá test, phân tích lỗi (Huy)
├── outputs/
│   ├── figures/                  # Hình EDA, đường cong train, benchmark, ma trận nhầm lẫn...
│   ├── predictions/              # Dự đoán từng ảnh (.csv)
│   └── reports/                  # So sánh backbone, tóm tắt train, benchmark, metrics.json
├── src/
│   ├── data/
│   │   ├── dataset.py            # Đọc ảnh và tiền xử lý, dùng chung cho mọi bước
│   │   ├── screen.py             # Chấm điểm CLIP: ảnh lạc đề / minh hoạ
│   │   └── split.py              # Lọc ảnh trùng và chia train / val / test
│   ├── models/
│   │   ├── backbones.py          # Các backbone ImageNet (Keras), chuẩn hoá nằm trong model
│   │   ├── compare.py            # So sánh backbone bằng linear probe + cross-validation
│   │   ├── ensemble.py           # Gộp nhiều model Keras bằng trung bình xác suất
│   │   ├── torch_models.py       # ResNet18 (PyTorch): tạo, lưu, đọc, dự đoán
│   │   └── predictor.py          # Đọc .keras / .pt với cùng một giao diện
│   ├── utils/
│   │   ├── metrics.py            # Accuracy, balanced accuracy, P/R/F1, ROC-AUC, chọn ngưỡng
│   │   ├── reports.py            # Đọc outputs/ và data/splits/ cho dashboard
│   │   └── visualize.py          # Vẽ biểu đồ đánh giá
│   ├── train.py                  # Train head rồi fine-tune backbone (Keras)
│   ├── evaluate.py               # Đánh giá 1 model, xuất báo cáo và biểu đồ
│   └── benchmark.py              # So sánh nhiều model, quy tắc chọn model
├── tests/                        # Unit test (pytest)
├── requirements.txt              # Thư viện chính (Keras, app)
└── requirements-torch.txt        # Thêm PyTorch + CLIP (notebook 02, src.data.screen, model .pt)
```

`.ipynb` dùng cho phần cần **xem và trình bày**. Logic nằm trong `.py` để notebook, dòng lệnh và app cùng gọi một chỗ: chỉ có một bản code, dễ test và dễ review trên GitHub.

---

## Cài đặt

Yêu cầu: Python 3.12

```bash
git clone https://github.com/QuangHuy-68/facial-emotion-recognition.git
cd facial-emotion-recognition

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
# Thêm nếu cần PyTorch (notebook 02, model .pt, tính lại điểm CLIP), bản CPU:
pip install -r requirements-torch.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### Lấy file model

GitHub không nhận file lớn hơn 100 MB. Repo chỉ chứa `mobilenet_v2.keras` (9 MB), `resnet18.pt` (43 MB) và các file ngưỡng. Để có `best_model.keras` (195 MB), chọn một trong hai cách:
- Tải file từ mục **Releases** của repo, đặt vào `models/`.
- Hoặc tự tạo lại: chạy `notebooks/03_train_keras.ipynb` (khoảng 35 phút trên CPU), rồi `notebooks/04_evaluate.ipynb`.

Nếu không có `best_model.*`, app dùng model đầu tiên tìm thấy trong `models/`.

---

## Sử dụng

Mỗi bước chạy được bằng notebook (để xem và trình bày) **hoặc** bằng dòng lệnh từ thư mục gốc dự án. Hai cách ra cùng một kết quả.

| Bước | Notebook | Dòng lệnh |
|------|----------|-----------|
| 1. Tiền xử lý | `01_preprocess.ipynb` | `python -m src.data.split` |
| 2a. Train PyTorch | `02_train_resnet18.ipynb` | – |
| 2b. Train Keras | `03_train_keras.ipynb` | xem bên dưới |
| 3. Chọn và đánh giá | `04_evaluate.ipynb` | xem bên dưới |
| 4. App + dashboard | – | `streamlit run app/app.py` |

```bash
python -m pytest                                   # kiểm tra code

# 1. Tiền xử lý
python -m src.data.screen                          # chỉ khi data/raw thay đổi (cần requirements-torch.txt)
python -m src.data.split

# 2b. Train Keras
python -m src.models.compare
python -m src.train --backbone mobilenet_v2
python -m src.train --backbone efficientnet_v2_s --unfreeze 0.15 --epochs 12
python -m src.train --backbone convnext_tiny --unfreeze 0.15 --epochs 12
python -m src.models.ensemble --models models/convnext_tiny.keras models/efficientnet_v2_s.keras models/mobilenet_v2.keras --out models/ensemble_cnx_effs_mnv2.keras

# 3. Chọn model trên val, copy model đứng đầu thành best_model, rồi đánh giá
python -m src.benchmark --models "models/*.keras" "models/*.pt"
python -m src.evaluate --model models/best_model.keras                 # val: chọn và lưu ngưỡng
python -m src.evaluate --model models/best_model.keras --split test    # test: CHỈ chạy cho lần cuối
python -m src.benchmark --models "models/*.keras" "models/*.pt" --test

# 4. Demo
streamlit run app/app.py
```

Kết quả đánh giá được lưu trong `outputs/` với tiền tố `<tên model>_<tập>_`.

### App và dashboard

`streamlit run app/app.py` mở app ở `http://localhost:8501` với 3 trang trên thanh điều hướng:

| Trang | Nội dung | Đọc từ |
|-------|----------|--------|
| **Predict** | Tải ảnh lên, chọn model và ngưỡng ở sidebar | `models/` |
| **Model results** | Chỉ số test của model được chọn, điểm và tốc độ của mọi model, ma trận nhầm lẫn, ROC, phân bố P(bald), đường train, so sánh backbone, ảnh đoán sai | `outputs/reports/`, `outputs/predictions/` |
| **Dataset** | Số ảnh bị loại theo lý do, số ảnh từng tập, ảnh mẫu, ảnh bị CLIP loại | `data/splits/`, `data/raw/` |

Dashboard chỉ đọc file đã có, không chạy model. Chạy lại bước 3 thì tải lại trang để thấy số mới. Biểu đồ *Scores by model* chỉ có điểm test sau lệnh `src.benchmark ... --test`. File nào chưa có thì trang hiện lệnh để tạo file đó. Đổi giao diện sáng / tối ở menu ⋮ → *Settings*.

---

## Làm việc nhóm

**Mỗi người sửa file của mình** (file `.ipynb` gần như không gộp được nếu hai người cùng sửa):

| Người | Phụ trách | Chỉ người này sửa |
|-------|-----------|-------------------|
| Tuyền | Dữ liệu, EDA | `notebooks/01_preprocess.ipynb`, `src/data/` |
| Huế | Model | `notebooks/02_*.ipynb`, `notebooks/03_*.ipynb`, `src/models/`, `src/train.py` |
| Huy | Đánh giá, app | `notebooks/04_evaluate.ipynb`, `src/evaluate.py`, `src/benchmark.py`, `src/utils/`, `app/` |
| Cả nhóm | Dùng chung | `README.md`, `requirements*.txt`: báo nhóm trước khi sửa |

**Mỗi lần làm việc:**

```bash
git checkout main
git pull                          # lấy bản mới nhất TRƯỚC khi làm
git checkout -b <tên>/<việc>      # ví dụ: hue/tune-resnet18
# ... làm việc, "Restart & Run All" notebook trước khi commit ...
git add <các file đã sửa>
git commit -m "Mô tả ngắn"
git push -u origin <tên>/<việc>   # rồi mở Pull Request trên GitHub để người khác xem và merge
```

**Quy ước chung:**
- Mọi model train và test trên `data/splits/*.csv`. Đổi cách chia dữ liệu thì phải báo nhóm, vì tất cả model phải train lại.
- Thư viện mới thì thêm vào `requirements*.txt`.
- Model lớn hơn 100 MB thì đưa lên **Releases**, không commit.
- Train trên **Colab**: ô đầu tiên của notebook 02 tự clone repo. Train xong, tải `.ipynb` và file `.pt` về, chép vào project trên máy rồi commit.

---

## Nhóm

| Thành viên | Phụ trách |
|------------|-----------|
| Tuyền      | Dữ liệu và EDA (`01_preprocess`) |
| Huế        | Xây dựng model (`02_train_resnet18`, `03_train_keras`) |
| Huy        | Đánh giá và ứng dụng demo (`04_evaluate`, `app/`) |
