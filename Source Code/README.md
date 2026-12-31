# Bald Classification

Phân loại ảnh người **hói** (`bald`) và **không hói** (`notbald`) bằng transfer learning.

> Đây là đồ án môn học, không phải công cụ chẩn đoán y khoa.

| | |
|---|---|
| **Web demo** | https://bald-or-not.vercel.app |
| **Báo cáo** | [Report/Bald_or_Not_Project_Report.pdf](../Report/Bald_or_Not_Project_Report.pdf) ([bản Word](../Report/Bald_or_Not_Project_Report.docx)) |
| **Model (ONNX)** | https://huggingface.co/quanghuy68/bald-or-not-model |
| **Môn học** | Deep Learning (IT157IU) |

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
Web dashboard (src/api.py + web/): Try a photo, Results, Dataset
App Streamlit (app/app.py): cùng 3 trang, bản đơn giản hơn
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
├── label_fixes.csv      Sửa nhãn bằng tay: đổi nhãn hoặc bỏ ảnh, kèm lý do
└── splits/
    ├── train.csv        513 ảnh
    ├── val.csv          112 ảnh
    ├── test.csv         111 ảnh
    ├── removed.csv      378 ảnh bị loại và lý do
    └── relabeled.csv    17 ảnh đã đổi nhãn: nhãn cũ, nhãn mới, tập, lý do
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
7. **Sửa nhãn bằng tay** theo `data/label_fixes.csv`: 17 ảnh đổi nhãn, 8 ảnh mơ hồ bị bỏ (lý do `bad_label`). Bước này chạy *sau* khi chia nên mỗi ảnh vẫn ở tập cũ, không xáo lại train / val / test. Xem phần [Sửa nhãn](#sửa-nhãn) bên dưới.

| Bước                                | Số ảnh |
|-------------------------------------|-------:|
| Ban đầu                             | 1.114  |
| Bỏ ảnh lạc đề / minh hoạ (CLIP)     | −25    |
| Bỏ bản sao gần trùng                | −316   |
| Bỏ do nhãn mâu thuẫn                | −29    |
| Bỏ ảnh mơ hồ (sửa tay)              | −8     |
| **Còn lại**                         | **736** |

| Tập   | bald | notbald | Tổng |
|-------|-----:|--------:|-----:|
| train |  269 |     244 |  513 |
| val   |   58 |      54 |  112 |
| test  |   58 |      53 |  111 |

Notebook `notebooks/01_preprocess.ipynb` chạy toàn bộ bước trên và giải thích bằng hình (ảnh trùng tìm được, nhóm mâu thuẫn nhãn, ảnh bị CLIP loại, phân bố khoảng cách hash, ảnh trước / sau tiền xử lý). Chạy notebook hay chạy `python -m src.data.split` đều ra cùng một bộ CSV.

### Sửa nhãn

Quy ước nhãn: **bald** = nhìn thấy da đầu qua tóc (hói, cạo trọc, tóc thưa rõ); **notbald** = tóc che kín da đầu, *kể cả* ảnh stock minh hoạ "rụng tóc" mà tóc trông vẫn dày.

Cách tìm ảnh nghi sai nhãn: lấy đặc trưng của 3 backbone (ConvNeXt-Tiny, EfficientNetV2-S, MobileNetV2), train logistic regression 10-fold để mỗi ảnh được chấm bởi model *chưa từng thấy nó*, rồi xem bằng mắt 48 ảnh mà model phản đối nhãn mạnh nhất (xác suất nhãn ngược lại > 0.7). Mỗi ảnh được quyết định riêng:

- **Đổi nhãn (17)**: ví dụ phụ nữ tóc xoăn dày, nam thanh niên tóc dày nằm trong `bald`; ảnh cận đỉnh đầu thưa rõ, phụ nữ đầu trọc nằm trong `notbald`.
- **Bỏ (8)**: không nhìn thấy đỉnh đầu, ảnh ghép sơ đồ, hai người trong một ảnh, ảnh cận đường chân tóc không rõ có thưa hay không.
- **Giữ nguyên (còn lại)**: model sai, nhãn đúng.

Muốn sửa thêm thì thêm dòng vào `data/label_fixes.csv` (`filepath, action, new_label, note`, với `action` là `relabel` hoặc `remove`), rồi chạy lại `python -m src.data.split` và train lại. `python -m src.data.split --no-fixes` cho lại bộ chia cũ.

> **Lưu ý khi so sánh kết quả:** ảnh được chọn để xem lại là ảnh *model đoán ngược nhãn*, nên sửa nhãn tập test có xu hướng làm điểm test đẹp hơn. Vì vậy phần Kết quả báo cáo cả điểm trên nhãn cũ lẫn nhãn đã sửa.

### Tiền xử lý ảnh

`load_image()` trong `src/data/dataset.py`:

1. Xoay ảnh theo EXIF, chuyển sang RGB. Ảnh có nền trong suốt được đặt lên nền trắng.
2. **Thêm viền thành ảnh vuông** 224×224, không cắt và không kéo giãn. Cắt có thể làm mất đỉnh đầu, kéo giãn làm méo hình dạng đầu. Màu viền là màu trung bình của ImageNet `(124, 116, 104)`.
3. Đọc được JPEG, PNG, WEBP, GIF, BMP và **HEIC** (ảnh iPhone).

Tăng cường ảnh (lật, xoay, phóng to, độ sáng, độ tương phản) chỉ dùng khi train: nằm trong model với Keras, nằm trong `transforms` với PyTorch.

### Hạn chế của dữ liệu

- **Ít ảnh:** chỉ còn 736 ảnh sau khi làm sạch, nên phải dùng transfer learning.
- **`bald` thật ra là "rụng tóc":** phần lớn ảnh `bald` là ảnh tóc thưa, hói trán, ảnh trước / sau cấy tóc, trong đó có nhiều nam giới châu Á tóc ngắn màu đen. Lớp `notbald` lại chủ yếu là tóc dài / xoăn, phụ nữ và trẻ em. Model vì thế học được lối tắt *"tóc ngắn màu tối + thấy trán → bald"*: ảnh selfie chụp thẳng mặt của một nam sinh tóc ngắn dày bị đoán `bald` (P = 0.74–0.85). Cắt ảnh chỉ còn đầu + mặt thì P giảm. Ảnh thẳng mặt nói chung *không* phải vấn đề (94,7% đúng trên 38 ảnh thẳng mặt ở val + test); vấn đề là kiểu người này ít có trong lớp `notbald`. Cách sửa tận gốc là thêm ảnh nam tóc ngắn dày chụp thẳng mặt vào `notbald`.
- **Nhãn mơ hồ:** nhiều ảnh cận da đầu tóc thưa nằm ở ranh giới `bald` / `notbald`. 17 ảnh sai nhãn rõ đã được sửa (xem [Sửa nhãn](#sửa-nhãn)), nhưng chắc chắn vẫn còn ảnh sai mà model không phát hiện.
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
| ConvNeXt-Tiny | 27.8M | **0.973** ± 0.013 | 0.903 |
| EfficientNetV2-S | 20.3M | **0.973** ± 0.009 | **0.909** |
| DenseNet121 | 7.0M | 0.965 ± 0.015 | 0.890 |
| MobileNetV2 | 2.3M | 0.965 ± 0.015 | 0.906 |
| EfficientNetV2-B0 | 5.9M | 0.964 ± 0.014 | 0.889 |
| ResNet50V2 | 23.6M | 0.949 ± 0.025 | 0.872 |

Chênh lệch giữa các backbone chỉ cỡ một độ lệch chuẩn. Trước khi sửa nhãn, gộp đặc trưng của ConvNeXt-Tiny + EfficientNetV2-S + MobileNetV2 cho CV AUC **0.960**, cao hơn mọi backbone đơn lẻ lúc đó (cao nhất 0.952). Vì vậy 3 backbone này được train rồi gộp lại.

Sau khi [sửa nhãn](#sửa-nhãn), CV AUC của mọi backbone tăng khoảng 0.02 (ConvNeXt-Tiny 0.952 → 0.973). **Đừng coi đó là model tốt hơn**: ảnh được chọn để sửa chính là ảnh mà đặc trưng của các backbone này "phản đối" nhãn, nên sửa xong thì cross-validation trên cùng loại đặc trưng đó tất nhiên đẹp hơn. So sánh công bằng nằm ở phần [Trước và sau khi sửa nhãn](#trước-và-sau-khi-sửa-nhãn).

Trước khi có bộ lọc CLIP, CV AUC của mọi backbone đều thấp hơn (ConvNeXt-Tiny 0.946, MobileNetV2 0.935). Tuy vậy, hai lần đo chấm trên hai tập ảnh khác nhau, nên mức tăng này gồm cả việc model học tốt hơn lẫn việc tập ảnh sạch hơn thì dễ chấm điểm hơn.

### 2. Train

Model Keras được train bằng `src/train.py` qua 2 giai đoạn:
1. Train lớp cuối trên đặc trưng đã trích.
2. Fine-tune phần cuối của backbone, có tăng cường ảnh, dừng sớm theo val loss.

Script giữ lại phiên bản có val loss thấp hơn. ResNet18 được train bằng vòng lặp PyTorch của Huế: lưu epoch có val loss thấp nhất.

| Model | Framework | Phiên bản giữ lại | Val AUC | Thời gian (CPU) |
|-------|-----------|-------------------|--------:|----------------:|
| MobileNetV2 | Keras | fine-tune 30% lớp cuối, 8 epoch | 0.974 | 2 phút |
| EfficientNetV2-S | Keras | fine-tune 15% lớp cuối, 10 epoch | 0.986 | 7 phút |
| ConvNeXt-Tiny | Keras | fine-tune 15% lớp cuối, 9 epoch | 0.966 | 16 phút |
| ResNet18 | PyTorch | epoch 5 / 8 | 0.982 | 5 phút |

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

Đánh giá trên **tập test** (111 ảnh, nhãn đã sửa) với ngưỡng 0.56 chọn trên val:

| Accuracy | Balanced acc | Macro F1 | ROC-AUC |
|---------:|-------------:|---------:|--------:|
| **0.937** | **0.937** | **0.937** | **0.986** |

| | Precision | Recall | Ảnh |
|---|---:|---:|---:|
| notbald | 0.926 | 0.943 | 53 |
| bald | 0.947 | 0.931 | 58 |

### Trước và sau khi sửa nhãn

Model cũ (train trên nhãn gốc) và model mới (train lại trên nhãn đã sửa), chấm trên **cùng 112 ảnh test gốc**, mỗi model dùng ngưỡng chọn trên val của chính nó. Số ảnh đoán đúng:

| Model | Chấm theo nhãn gốc (112): cũ → mới | Chấm theo nhãn đã sửa (111): cũ → mới |
|-------|---:|---:|
| **Ensemble** (`best_model`) | 101 → 103 | 104 → 104 |
| ResNet18 | 88 → 102 | 91 → 104 |
| EfficientNetV2-S | 97 → 98 | 98 → 99 |
| ConvNeXt-Tiny | 99 → 99 | 102 → 101 |
| MobileNetV2 | 97 → 95 | 100 → 98 |

- **Phần lớn mức tăng 0.902 → 0.937 của ensemble đến từ việc chấm lại đáp án**, không phải model giỏi hơn: model *cũ* chấm theo nhãn đã sửa cũng được 104 / 111. Train lại trên nhãn sạch hơn chỉ thêm 0–2 ảnh đúng, nằm trong mức nhiễu (1 ảnh ≈ 0.9 điểm %).
- ResNet18 tăng mạnh (88 → 102), nhưng lần train cũ dừng ở epoch 2 / 8 và rất dao động; không tách được bao nhiêu là nhờ sửa nhãn, bao nhiêu là do ngẫu nhiên khi train.
- **Ảnh selfie thẳng mặt** (nam, tóc ngắn dày, không thuộc bộ dữ liệu) trước đây bị mọi model đoán Bald. P(bald) sau khi sửa: ensemble 0.85 → 0.54 (nay ra Not bald nhưng sát ngưỡng 0.56, nên app báo *không chắc*), MobileNetV2 0.94 → 0.45, ConvNeXt-Tiny 0.79 → 0.45 (vẫn Bald vì ngưỡng 0.37), EfficientNetV2-S 0.81 → 0.74, ResNet18 0.91 → 0.83. Model bớt chắc chắn khi sai, nhưng lỗi chưa hết: cách sửa tận gốc vẫn là thêm ảnh `notbald` kiểu này.

### Benchmark

Mỗi model dùng ngưỡng chọn trên val của chính nó. Thời gian là thời gian dự đoán 1 ảnh trên CPU, giống như trong app. Xếp theo val AUC.

| Model | Framework | File | CPU / ảnh | Val acc | Val AUC | Test acc | Test AUC |
|-------|-----------|-----:|----------:|--------:|--------:|---------:|---------:|
| **Ensemble 3 model** (`best_model`) | Keras | 195 MB | 166 ms | 0.955 | **0.988** | **0.937** | **0.986** |
| EfficientNetV2-S | Keras | 79 MB | 78 ms | 0.920 | 0.986 | 0.892 | 0.981 |
| ResNet18 (Huế) | PyTorch | 43 MB | 32 ms | **0.964** | 0.982 | **0.937** | 0.961 |
| MobileNetV2 | Keras | 9 MB | 24 ms | 0.929 | 0.974 | 0.883 | 0.964 |
| ConvNeXt-Tiny | Keras | 107 MB | 123 ms | 0.902 | 0.967 | 0.910 | 0.974 |

![Benchmark](outputs/figures/benchmark.png)

**Nhận xét**

- **Ensemble tốt nhất trên test**: accuracy bằng ResNet18 nhưng AUC cao hơn rõ (0.986 so với 0.961), tức là xếp thứ tự ảnh tốt hơn ở mọi ngưỡng. Đổi lại, file nặng 195 MB và mỗi ảnh mất khoảng 0,17 giây.
- **Điểm val vẫn lạc quan hơn test** với hầu hết model, vì epoch và ngưỡng đều được chọn trên cùng ~110 ảnh val. Chỉ điểm test là khách quan.
- **ResNet18 là lựa chọn nhẹ mà vẫn đúng nhiều**: 43 MB, khoảng 30 ms một ảnh, nhưng kết quả dao động mạnh giữa hai lần train (test acc 0.786 rồi 0.937).
- **MobileNetV2 nhẹ nhất**: 9 MB, khoảng 25 ms một ảnh, test accuracy 0.883.
- Tập test chỉ có 111 ảnh, mỗi ảnh tương đương 0.9 điểm phần trăm. Chênh lệch 2–3 điểm giữa các model có thể chỉ là nhiễu.

### Phân tích lỗi (7 / 111 ảnh test đoán sai)

![Ảnh đoán sai](outputs/figures/best_model_test_misclassified.png)

| Loại lỗi | Số ảnh | Ví dụ |
|----------|------:|-------|
| Ảnh cận tóc thưa: ranh giới bald / notbald mơ hồ | 3 | `bald_0281` (P = 0.52, ngưỡng 0.56), `notbald_0098`, `notbald_0159` |
| Chân dung tóc ngắn / cạo hai bên | 2 | `bald_0094`, `notbald_0110` |
| Chân dung thẳng mặt, tóc đen, hói phía trước | 1 | `bald_0260` (P = 0.49): mặt trái của việc model bớt dựa vào lối tắt *"tóc đen + thấy trán → bald"* |
| Đầu trọc trơn | 1 | `notbald_0167` → nhãn đã sửa thành `bald`, model mới đoán Not bald (P = 0.43); kiểu ảnh này rất ít trong train |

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
│   ├── benchmark.py              # So sánh nhiều model, quy tắc chọn model
│   └── api.py                    # Backend FastAPI của web dashboard: API JSON + dự đoán ảnh
├── web/                          # Frontend của web dashboard (HTML / CSS / JS thuần, không cần build)
│   ├── index.html
│   ├── css/style.css             # Màu, chữ, bố cục; màu biểu đồ cũng lấy từ đây
│   ├── js/                       # main.js (điều hướng), try.js, results.js, data.js, charts.js, util.js
│   └── vendor/echarts.min.js     # Thư viện biểu đồ ECharts 6.0 (Apache 2.0), để sẵn để chạy được khi không có mạng
├── tests/                        # Unit test (pytest)
├── requirements.txt              # Thư viện chính (Keras, app)
└── requirements-torch.txt        # Thêm PyTorch + CLIP (notebook 02, src.data.screen, model .pt)
```

`.ipynb` dùng cho phần cần **xem và trình bày**. Logic nằm trong `.py` để notebook, dòng lệnh và app cùng gọi một chỗ: chỉ có một bản code, dễ test và dễ review trên GitHub.

---

## Cài đặt

Yêu cầu: Python 3.12

```bash
git clone https://github.com/QuangHuy-68/bald-classification.git
cd "bald-classification/Source Code"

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

GitHub không nhận file lớn hơn 100 MB. Repo chỉ chứa `mobilenet_v2.keras` (9 MB), `resnet18.pt` (43 MB) và các file ngưỡng. File `best_model.keras` (195 MB) không có trong repo:
- Bản ONNX của model này (dùng cho web demo) có trên [Hugging Face](https://huggingface.co/quanghuy68/bald-or-not-model).
- Để có file `.keras`, tự tạo lại: chạy `notebooks/03_train_keras.ipynb` (khoảng 35 phút trên CPU), rồi `notebooks/04_evaluate.ipynb`.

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
| 4. Web dashboard | – | `python -m src.api` |
| 4. App Streamlit | – | `streamlit run app/app.py` |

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
python -m src.api                # web dashboard: mở http://localhost:8000
streamlit run app/app.py         # hoặc app Streamlit: mở http://localhost:8501
```

Kết quả đánh giá được lưu trong `outputs/` với tiền tố `<tên model>_<tập>_`.

### Web dashboard

`python -m src.api` chạy backend FastAPI và phục vụ luôn trang web, mở `http://localhost:8000`. Không cần Node.js hay `npm`: frontend là HTML / CSS / JavaScript thuần trong `web/`, sửa xong chỉ cần tải lại trang. Lúc khởi động, server nạp sẵn `best_model` (khoảng 30 giây) để lần dự đoán đầu không phải chờ.

| Trang | Nội dung |
|-------|----------|
| **Try a photo** | Kéo thả hoặc chọn ảnh, hoặc bấm 1 trong 10 ảnh test. Vòng quanh ảnh thể hiện P(bald), vạch nhỏ là ngưỡng. Đổi model và ngưỡng ngay trên trang |
| **Results** | Số ảnh test đoán đúng, so sánh các model (điểm + tốc độ), ma trận nhầm lẫn, phân bố P(bald), đường ROC, đường train, so sánh backbone, các ảnh test đoán sai |
| **Dataset** | 1114 ảnh tải về → 736 ảnh giữ lại và lý do loại, chia train / val / test, ảnh mẫu, ảnh bị CLIP loại |

Mỗi biểu đồ có nút *Show numbers* để xem bảng số. Giao diện tự theo chế độ sáng / tối của máy. Tài liệu API tự sinh ở `http://localhost:8000/api/docs`.

| API | Trả về |
|-----|--------|
| `GET /api/results` | Benchmark, kết quả test của `best_model`, so sánh backbone |
| `GET /api/history/{model}` | Lịch sử train theo epoch |
| `GET /api/data` | Số ảnh bị loại, chia tập, ảnh bị CLIP loại |
| `GET /api/samples?split=test&label=bald&n=10` | Ảnh ngẫu nhiên của 1 tập |
| `GET /api/models` | Các model dự đoán được, kèm ngưỡng |
| `POST /api/predict` (form: `file`, `model`) | `p_bald`, `label`, `threshold` |
| `GET /images/<filepath>?size=320` | Ảnh thu nhỏ từ `data/raw/` |

Muốn máy khác cùng mạng LAN mở được (ví dụ lúc thuyết trình): `python -m src.api --host 0.0.0.0`, rồi mở `http://<IP máy bạn>:8000`.

### App Streamlit

`streamlit run app/app.py` mở app ở `http://localhost:8501` với 3 trang trên thanh điều hướng:

| Trang | Nội dung | Đọc từ |
|-------|----------|--------|
| **Predict** | Tải ảnh lên, chọn model và ngưỡng ở sidebar | `models/` |
| **Model results** | Chỉ số test của model được chọn, điểm và tốc độ của mọi model, ma trận nhầm lẫn, ROC, phân bố P(bald), đường train, so sánh backbone, ảnh đoán sai | `outputs/reports/`, `outputs/predictions/` |
| **Dataset** | Số ảnh bị loại theo lý do, số ảnh từng tập, ảnh mẫu, ảnh bị CLIP loại | `data/splits/`, `data/raw/` |

Dashboard chỉ đọc file đã có, không chạy model. Chạy lại bước 3 thì tải lại trang để thấy số mới. Biểu đồ *Scores by model* chỉ có điểm test sau lệnh `src.benchmark ... --test`. File nào chưa có thì trang hiện lệnh để tạo file đó. Đổi giao diện sáng / tối ở menu ⋮ → *Settings*.

---

### Deploy web dashboard lên Vercel

Bản đang chạy: **https://bald-or-not.vercel.app**

Vercel gói miễn phí không chạy được TensorFlow (function Python tối đa 500 MB, upload tối đa 100 MB), nên bản deploy dự đoán bằng **ONNX**:

| Phần | Nằm ở đâu |
|------|-----------|
| Trang web, ảnh thu nhỏ | `public/` trên CDN của Vercel |
| Số liệu trang Results / Dataset | JSON tính sẵn bằng chính `src/api.py` |
| `/api/predict` | Function Python (`deploy/vercel/app.py`) + onnxruntime |
| MobileNetV2 (9 MB) | Đi kèm function |
| Ensemble `best_model` (201 MB), EfficientNetV2-S (81 MB), ConvNeXt-Tiny (112 MB), ResNet18 (45 MB) | Model repo Hugging Face (miễn phí), function tải model về ở lần đầu model đó được chọn (vài giây) |

Trang *Try a photo* trên Vercel có đủ 5 model như khi chạy trên máy. Nạp cả 5 model, function dùng khoảng 1.1 GB RAM (Vercel cho 2 GB).

`deploy/export_onnx.py` chuyển `.keras` sang `.onnx`, `deploy/export_onnx_torch.py` chuyển `resnet18.pt` sang `.onnx` (chuẩn hoá ImageNet và softmax nằm trong file ONNX, nên mọi model nhận cùng một ảnh 0–255). Cả hai kiểm tra trên toàn bộ ảnh val + test: P(bald) của ONNX lệch model gốc dưới 0.00001. (Nén int8 cho file nhỏ hơn 4 lần nhưng đổi kết luận ở 7–16 / 223 ảnh, nên không dùng.) Ảnh tải lên lớn hơn 1.5 MB được trình duyệt thu nhỏ về cạnh dài 1600 px trước khi gửi, vì Vercel chỉ nhận request tối đa 4.5 MB.

```bash
# 1. Chuyển model sang ONNX (môi trường riêng, chỉ cần khi model thay đổi)
uv venv .venv-export --python 3.12
uv pip install --python .venv-export/Scripts/python.exe -r deploy/requirements-export.txt
.venv-export/Scripts/python deploy/export_onnx.py --models best_model mobilenet_v2 efficientnet_v2_s convnext_tiny
#    ResNet18 (PyTorch) dùng môi trường khác:
uv venv .venv-export-torch --python 3.12
uv pip install --python .venv-export-torch/Scripts/python.exe -r deploy/requirements-export-torch.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
.venv-export-torch/Scripts/python deploy/export_onnx_torch.py

# 2. Đưa các model lớn lên model repo Hugging Face (lần đầu: tạo repo)
hf repos create <tên-hf>/bald-or-not-model --type model --public
hf upload <tên-hf>/bald-or-not-model deploy/onnx/best_model.onnx best_model.onnx
hf upload <tên-hf>/bald-or-not-model deploy/onnx/efficientnet_v2_s.onnx efficientnet_v2_s.onnx
hf upload <tên-hf>/bald-or-not-model deploy/onnx/convnext_tiny.onnx convnext_tiny.onnx
hf upload <tên-hf>/bald-or-not-model deploy/onnx/resnet18.onnx resnet18.onnx

# 3. Đóng gói và deploy (cần Node.js: npm install -g vercel, rồi vercel login)
python deploy/build_vercel.py --model-base-url https://huggingface.co/<tên-hf>/bald-or-not-model/resolve/main
cd deploy/vercel_build
vercel deploy --prod
```

`build_vercel.py` báo lỗi nếu file ONNX được xuất từ một bản `.keras` / `.pt` cũ hơn model hiện tại. Chạy thử bản deploy trên máy: `cd deploy/vercel_build`, cài `requirements.txt` của thư mục đó và `uvicorn`, rồi `uvicorn app:app`.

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
