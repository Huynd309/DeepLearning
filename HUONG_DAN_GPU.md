# Train bằng GPU NVIDIA trên dữ liệu ở ../data

Cấu trúc:

    thư mục cha/
    ├── data/            (forest, farmland, residential, water, bare_land)
    └── DeepLearning/    (mở terminal tại đây)

`data` cũng có thể chứa một thư mục con (ví dụ `data/aid_5class`) hoặc là bộ AID gốc.

## 1. Cài đặt (Windows PowerShell, Python 3.11–3.14)

Chạy `nvidia-smi` để xem tên GPU và driver (nên cập nhật driver mới nhất).

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

GPU GTX 16xx / RTX 20xx trở lên:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

GPU cũ (GTX 9xx, GTX 10xx) dùng lệnh này thay cho lệnh trên:

    pip install torch==2.14.0 torchvision --index-url https://download.pytorch.org/whl/cu126

Sau đó:

    pip install -r requirements.txt
    python -m landcover.check_gpu

Linux dùng `source .venv/bin/activate`. Máy Mac hoặc GPU AMD không dùng được CUDA.

## 2. Chia train / val / test (mặc định 70 / 15 / 15)

    python -m landcover.split

Tùy chỉnh: `--train 0.8 --val 0.1 --test 0.1 --seed 1 --out splits/split_80.csv`

## 3. Train

Thay `..\data` bằng đúng đường dẫn mà bước 2 in ra.

CNN tự viết:

    python -m landcover.train_scratch --data ..\data --split splits\split.csv --out results\gpu_cnn_01 --device cuda

Ba mô hình pretrained (tùy chọn, lần đầu tải trọng số):

    python -m landcover.train --data ..\data --split splits\split.csv --out results\gpu_pretrained_01 --device cuda

Mỗi lần train dùng một thư mục `--out` mới.

## 4. Đánh giá trên tập test

    python -m landcover.evaluate --data ..\data --split splits\split.csv --checkpoint results\gpu_cnn_01\checkpoints\custom_cnn.pt

Với pretrained, đổi checkpoint thành `results\gpu_pretrained_01\checkpoints\resnet50.pt` (hoặc vgg16, densenet121).

Kết quả nằm trong `eval_test/`: metrics.json, classification_report.txt,
confusion_matrix.png, predictions.csv.

Biểu đồ quá trình train: `python -m landcover.plots --run results\gpu_cnn_01`

Lưu ý: chọn mô hình và chỉnh tham số dựa trên val (`--subset val`), chỉ xem test ở bước cuối.

## 5. Web với mô hình mới

    python -m landcover.web --checkpoint results\gpu_cnn_01\checkpoints\custom_cnn.pt

## Lỗi thường gặp

- "CUDA chưa sẵn sàng": đang cài PyTorch bản CPU. `pip uninstall torch torchvision` rồi làm lại mục 1.
- "CUDA out of memory": thêm `--batch-size 16`.
- Hết RAM khi train CNN với dữ liệu rất lớn: `train_scratch` nạp toàn bộ ảnh vào RAM; thử `--size 96`.
