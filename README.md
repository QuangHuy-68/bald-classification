# Bald Classification

Phân loại ảnh người **hói** (`bald`) và **không hói** (`notbald`) bằng Deep Learning.

> **Trạng thái:** đang phát triển. Mới có cấu trúc thư mục, các module trong `src/` chưa được cài đặt.

---

## Dữ liệu

### Cấu trúc

```
data/raw/
├── bald/          bald_0001.jpg ... bald_0560.jpg
├── notbald/       notbald_0001.jpg ... notbald_0554.jpg
└── metadata.csv   Thông tin từng ảnh
```

Tên ảnh đã được chuẩn hoá thành `<nhãn>_<số thứ tự>.<đuôi>`, với đuôi file khớp định dạng thật của ảnh. Tên gốc được lưu trong `metadata.csv`.

| Cột              | Ý nghĩa                                       |
|------------------|-----------------------------------------------|
| `filepath`       | Đường dẫn tương đối từ `data/raw/`            |
| `label`          | `bald` hoặc `notbald`                         |
| `original_name`  | Tên file gốc khi tải về                       |
| `format`, `mode` | Định dạng (JPEG/PNG/WEBP/GIF) và chế độ màu    |
| `width`, `height`| Kích thước ảnh (pixel)                        |
| `md5`            | Mã băm nội dung, dùng để phát hiện ảnh trùng  |
| `is_duplicate`   | `1` nếu nội dung ảnh trùng với ảnh khác       |
| `label_conflict` | `1` nếu ảnh trùng nằm ở cả hai lớp            |

### Thống kê

| Lớp       | Số ảnh |
|-----------|-------:|
| bald      |    560 |
| notbald   |    554 |
| **Tổng**  | **1.114** |

- Ảnh lấy từ nhiều nguồn trên web, kích thước từ 64 px đến hơn 6.000 px (trung vị khoảng 275–500 px).
- Định dạng: chủ yếu JPEG, có một ít PNG, WEBP và 1 GIF.
- Chế độ màu: chủ yếu RGB, một số ảnh RGBA, P (bảng màu) và L (xám). **Cần chuyển hết sang RGB** khi nạp.

### Các vấn đề của dữ liệu

- **Chưa chia train/val/test:** cần tách stratified, lưu danh sách vào `data/splits/`.
- **Nhãn mâu thuẫn:** 7 cặp ảnh giống hệt nhau nhưng một ảnh ở `bald`, một ảnh ở `notbald` (đánh dấu `label_conflict = 1`). Nên xem lại và bỏ hoặc gán lại nhãn.
- **Trùng trong cùng lớp:** 3 cặp ảnh nằm cùng lớp. Phải để mỗi cặp ở cùng một tập (train, val hoặc test) để tránh rò rỉ dữ liệu.
- **Dữ liệu ít:** chỉ khoảng 1.100 ảnh, nên dùng transfer learning và tăng cường ảnh (data augmentation).

---

## Cấu trúc dự án

```
├── app/
│   └── demo.py               # Demo: tải ảnh lên, trả về bald / notbald
├── configs/
│   └── config.yaml           # Siêu tham số và đường dẫn
├── data/
│   ├── raw/                  # Ảnh gốc đã đổi tên và metadata.csv
│   ├── splits/               # train.csv, val.csv, test.csv
│   └── processed/            # Ảnh đã resize hoặc cache
├── models/                   # Checkpoint sau khi train
├── notebooks/                # Khám phá dữ liệu (EDA), thử nghiệm
├── outputs/
│   ├── figures/              # Biểu đồ loss/accuracy, ma trận nhầm lẫn
│   ├── logs/                 # Log huấn luyện
│   ├── predictions/          # Kết quả dự đoán
│   └── reports/              # Báo cáo kiểm tra dữ liệu
├── scripts/                  # Script chạy nhanh
├── src/
│   ├── data/
│   │   ├── audit.py          # Kiểm tra ảnh trùng và nhãn mâu thuẫn
│   │   ├── split.py          # Chia train/val/test theo tỉ lệ lớp
│   │   ├── preprocess.py     # Chuyển sang RGB và resize
│   │   ├── dataset.py        # Lớp Dataset đọc từ file split
│   │   └── transforms.py     # Tăng cường và chuẩn hoá ảnh
│   ├── models/
│   │   ├── cnn.py            # CNN đơn giản làm baseline
│   │   └── transfer.py       # Transfer learning (ResNet, EfficientNet, ...)
│   ├── utils/
│   │   ├── metrics.py        # Accuracy, precision, recall, F1
│   │   └── visualize.py      # Vẽ biểu đồ
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
└── requirements.txt
```

---

## Cài đặt

Yêu cầu: Python 3.12

```bash
git clone <url-repo>
cd <ten-thu-muc>

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Sử dụng (dự kiến)

```bash
# 1. Kiểm tra dữ liệu
python -m src.data.audit

# 2. Chia train/val/test
python -m src.data.split

# 3. Tiền xử lý
python -m src.data.preprocess

# 4. Huấn luyện
python -m src.train --config configs/config.yaml

# 5. Đánh giá trên tập test
python -m src.evaluate --checkpoint models/best.pt

# 6. Dự đoán một ảnh
python -m src.predict --image path/to/photo.jpg

# 7. Chạy demo
python app/demo.py
```

---

## Kết quả

Sẽ cập nhật sau khi huấn luyện.

| Mô hình       | Val accuracy | Test accuracy | F1 |
|---------------|-------------:|--------------:|---:|
| CNN baseline  | –            | –             | –  |
| ResNet (TL)   | –            | –             | –  |

---

## Tác giả

QuangHuy-68
