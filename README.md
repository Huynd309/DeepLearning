# Phân loại ảnh vệ tinh và ảnh viễn thám với ít nhãn

Dự án Python/PyTorch nhận ảnh RGB và trả về một trong năm nhãn phủ bề mặt. **Mô hình dùng trên web local là LandcoverCNN tự viết, huấn luyện toàn bộ từ đầu, không dùng pretrained.** Các thí nghiệm ResNet50, VGG16 và DenseNet121 trước đây được giữ lại để đối chiếu; điểm số cũ của chúng không phải điểm của CNN tự viết.

## CNN tự viết: huấn luyện từ đầu

Kiến trúc nằm trong `landcover/models.py`, lớp `LandcoverCNN`:

```text
RGB 128×128
  → Conv3×3(3→16)   + BatchNorm + ReLU + MaxPool2×2
  → Conv3×3(16→32)  + BatchNorm + ReLU + MaxPool2×2
  → Conv3×3(32→64)  + BatchNorm + ReLU + MaxPool2×2
  → Conv3×3(64→128) + BatchNorm + ReLU + MaxPool2×2
  → AdaptiveAvgPool2×2 → Flatten(512)
  → Linear(512→128) → ReLU → Dropout(0.3)
  → Linear(128→5)
```

163.989 tham số đều được huấn luyện bằng cross-entropy và AdamW. Không sử dụng
kiến trúc torchvision hay trọng số ImageNet cho nhánh này. Ảnh được chuẩn hóa
từ [0, 1] về [-1, 1]. Tăng cường chỉ áp dụng trên train: ảnh gốc, lật ngang,
xoay 90°. Chọn checkpoint bằng macro-F1 validation, phân hạng bằng val loss
khi hòa; test chỉ đánh giá sau khi đã chọn checkpoint.

Trong môi trường `.venv` đã cài ở máy này:

```bash
source .venv/bin/activate
python -m landcover.prepare --out data/aid_5class --per-class 70 --seed 173
python -m landcover.train_scratch --data data/aid_5class --out results/custom_cnn_01 \
  --budget 40 --epochs 60 --patience 15 --device cpu
python -m landcover.plots --run results/custom_cnn_01
python -m landcover.web
```

Mở **http://127.0.0.1:8501** để kéo thả ảnh. `--out` phải là thư mục mới;
khi train lại với tên khác, chỉ định checkpoint đó cho web:

```bash
python -m landcover.web --checkpoint results/ten_lan_chay/checkpoints/custom_cnn.pt
```

`--budget` là số ảnh gốc train mỗi lớp. Cấu hình trên dùng 200 ảnh train,
70 validation và 70 test, cùng cách chia với thí nghiệm ResNet50 trước đây.
Các tệp kết quả có cùng cấu trúc CSV; checkpoint CNN lưu **toàn bộ mạng**.
CNN từ đầu cần được đánh giá riêng, đặc biệt khi chỉ có ít ảnh huấn luyện.
Kiểm tra cập nhật trọng số và suy luận bằng `python -m unittest discover -s tests -v`.

Lần chạy `results/custom_cnn_01` đã hoàn tất: accuracy **80,00%**, macro-F1
**79,74%** trên 70 ảnh test. Checkpoint được chọn ở epoch 19; early stopping
dừng tại epoch 34. Đây là kết quả một seed trên mẫu 350 ảnh, không đại diện
cho mọi nguồn ảnh vệ tinh.

## Cài môi trường và thí nghiệm pretrained để đối chiếu

Giải nén ZIP và mở terminal tại thư mục chứa README. Dùng Python 3.11 hoặc 3.12. Với GPU, dùng cặp phiên bản PyTorch/torchvision phù hợp với CUDA theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/). Cấu hình đã chạy kiểm chứng dùng Python 3.12 và PyTorch 2.6.0/torchvision 0.21.0 trên CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Trên Windows PowerShell, dùng `.\.venv\Scripts\Activate.ps1` để kích hoạt môi trường. Trên Google Colab, mở `Satellite_Landcover_Colab.ipynb` và làm theo các ô có hướng dẫn.

### 1. Chuẩn bị dữ liệu

```bash
python -m landcover.prepare --out data/aid_5class --per-class 70 --seed 173
```

Lệnh tải một mẫu cân bằng gồm 350 ảnh AID từ một phiên bản cố định của bản sao Hugging Face. Tệp `source_manifest.csv` ghi nguồn và đường dẫn gốc của từng ảnh. AID là bộ ảnh viễn thám RGB trích xuất từ Google Earth, thu từ nhiều nguồn ảnh. Trang tác giả có liên kết tải bộ dữ liệu. [AID](https://captain-whu.github.io/AID/) · [Phiên bản bản sao](https://huggingface.co/datasets/blanchon/AID/tree/d9b5531544523f29d365a77a007b2ace3cea6882)

| Nhãn đích | Thư mục dùng cho ảnh riêng | Lớp gốc AID |
| --- | --- | --- |
| Rừng | `forest` | Forest |
| Đất nông nghiệp | `farmland` | Farmland |
| Khu dân cư | `residential` | DenseResidential, MediumResidential, SparseResidential |
| Mặt nước | `water` | Pond, River |
| Đất trống | `bare_land` | BareLand |

Nếu đã có AID, thêm `--aid-dir /duong/dan/AID`, trỏ đến thư mục cha chứa các thư mục lớp như `Forest`. Dùng `--per-class 0` để lấy toàn bộ ảnh thuộc các lớp gốc được ánh xạ. Với ảnh riêng, tạo năm thư mục trên dưới cùng một thư mục cha rồi truyền thư mục cha vào `--data`. Ảnh khác trường nhìn hoặc cảm biến nên được đánh giá bằng tập test đại diện cho nguồn ảnh đó. Ảnh riêng chưa có nhãn có thể đưa vào lệnh dự đoán.

### 2. Huấn luyện và xuất biểu đồ

```bash
python -m landcover.train --data data/aid_5class --out results/rerun \
  --dataset-name "AID-5 · Mẫu 350 ảnh" --device auto --threads 6
python -m landcover.plots --run results/rerun
```

Lần đầu, torchvision tải trọng số ImageNet cho ba backbone, tổng khoảng 660 MiB. Ảnh AID và các trọng số ImageNet tải theo nhu cầu. Các checkpoint đi kèm chỉ chứa head đã huấn luyện cùng cấu hình phục vụ suy luận. Có thể chỉ chạy ResNet50 để thử nhanh bằng `--models resnet50 --budgets 5 --seeds 11`. Truyền một thư mục đầu ra mới cho mỗi thí nghiệm để giữ các kết quả đã lưu.

### 3. Dự đoán ảnh

Checkpoint có sẵn cho 40 ảnh huấn luyện mỗi lớp, seed 11. Đường dẫn trên dòng dưới trỏ tới ảnh test nếu đã chạy bước chuẩn bị dữ liệu. Thay bằng ảnh bất kỳ của bạn hoặc cung cấp nhiều đường dẫn sau `--images`.

```bash
python -m landcover.predict --checkpoint results/aid_5class/checkpoints/resnet50.pt \
  --images data/aid_5class/forest/Forest_forest_96.jpg --top-k 3
```

Mỗi ảnh trả về nhãn dự đoán, mã lớp và điểm softmax. Điểm softmax chưa được hiệu chuẩn. Hệ thống gán một nhãn cho mỗi ảnh RGB, phù hợp với các ô ảnh viễn thám đã cắt. Ảnh đa phổ cần được kết xuất RGB trước, còn ảnh lớn có nhiều kiểu lớp phủ nên được chia thành các ô ảnh trước khi phân loại.

## Giao diện web local: kéo thả ảnh

Sau khi cài thư viện, mở Terminal tại thư mục dự án và chạy:

```bash
source .venv/bin/activate
python -m landcover.web
```

Mở **http://127.0.0.1:8501**, kéo thả hoặc chọn ảnh rồi nhấn **Dự đoán**.
Giữ Terminal chạy trong lúc sử dụng; nhấn Ctrl+C để dừng. Ảnh được xử lý
trong bộ nhớ tại máy và không lưu thành tệp. Giới hạn 10 MB và 25 triệu pixel.
Mô hình được nạp một lần khi khởi động, mặc định dùng checkpoint CNN tự viết ở
`results/custom_cnn_01/checkpoints/custom_cnn.pt`. Cần train CNN trước khi mở web.
Có thể đổi checkpoint và cổng (chỉ định rõ checkpoint cũ nếu muốn đối chiếu):

```bash
python -m landcover.web --checkpoint results/custom_cnn_01/checkpoints/custom_cnn.pt --port 8502
```

Trong môi trường Python Intel đã chạy ở máy này, dùng PyTorch 2.2.2,
torchvision 0.17.2 và NumPy 1.26.4. Danh sách phiên bản đã cài nằm trong
`results/local_resnet50_01/requirements-installed.txt`.

## Thiết kế thí nghiệm

- **Dữ liệu.** Chọn tối đa 70 ảnh cho mỗi lớp đích. Với nhóm gộp, chọn luân phiên giữa các lớp AID gốc. Loại trùng byte SHA-256 trước khi chia. Giữ cố định 14 ảnh validation và 14 ảnh test mỗi lớp, với 42 ảnh/lớp trong nhóm có thể dùng để huấn luyện.
- **Ít nhãn.** Lấy các tập lồng nhau gồm 5, 10, 20 hoặc 40 ảnh có nhãn/lớp, tương ứng 25, 50, 100 hoặc 200 ảnh huấn luyện. Lặp lại với seed 11, 23 và 37. Ở mỗi cấu hình, ba backbone dùng chính xác cùng tập ảnh huấn luyện, validation và test. Dùng nhãn validation/test để đánh giá theo giao thức học có giám sát.
- **Học chuyển giao.** Chuẩn hóa RGB theo ImageNet và đổi kích thước về 128 × 128. Đóng băng backbone ở chế độ đánh giá, kể cả BatchNorm. VGG16 dùng phần tích chập, cả ba dùng global average pooling và chuẩn hóa L2 vector đặc trưng với hệ số 10 trước head tuyến tính 5 lớp. Chỉ tăng cường trên train, mỗi ảnh thêm một bản lật ngang và một bản xoay 90°. Lưu đặc trưng trong bộ nhớ theo mô hình rồi dùng lại cho các seed và ngân sách.
- **Huấn luyện và chọn checkpoint.** Head tuyến tính dùng cross-entropy, AdamW, LR 0,01, batch 32, tối đa 40 epoch và patience 8. Chọn epoch theo macro-F1 validation, dùng validation loss để phân hạng khi hòa. Test chỉ dùng để tính chỉ số cuối cùng. Các checkpoint và ma trận nhầm lẫn mặc định dùng seed đầu tiên và ngân sách lớn nhất.
- **Diễn giải.** Báo cáo trung bình và độ lệch chuẩn mẫu qua ba lần lấy tập train. Ba lần dùng chung test nên độ lệch chuẩn mô tả độ nhạy với việc chọn ảnh train, không phải khoảng tin cậy địa lý. Ở mẫu cân bằng này, balanced accuracy bằng macro recall và bằng accuracy. Chia ngẫu nhiên theo ảnh, không có kiểm chứng tách vùng và vẫn có thể có ảnh gần nhau về địa lý hoặc gần trùng. Kết quả áp dụng cho mẫu năm lớp AID đã chọn.

## Đọc kết quả

Trong thí nghiệm đã chạy, ResNet50 đạt macro-F1 **84,49%** ở 5 ảnh/lớp và **94,30%** ở 20 ảnh/lớp. Tại 40 ảnh/lớp, DenseNet121 có macro-F1 cao nhất trong ba mô hình (**94,73%**) trên tập test này. Báo cáo PDF kèm biểu đồ và phân tích kết quả theo lớp.

Đối chứng cùng dữ liệu với backbone ResNet50 khởi tạo ngẫu nhiên và đóng băng nằm ở `results/aid_resnet50_random/`. Để chạy lại đối chứng, thêm `--models resnet50_random` vào lệnh huấn luyện và dùng đường dẫn đầu ra mới.

| Tệp hoặc thư mục | Nội dung |
| --- | --- |
| `results/aid_5class/comparison.csv` | Bảng tổng hợp theo mô hình và số nhãn trên mỗi lớp |
| `charts/` | Đường accuracy và macro-F1, ma trận nhầm lẫn, đường loss và macro-F1 validation |
| `metrics.csv`, `history.csv`, `per_class.csv` | Điểm từng lần chạy, lịch sử từng epoch, precision/recall/F1 theo lớp |
| `predictions.csv` | Nhãn thực, nhãn dự đoán và điểm softmax theo ảnh test |
| `split_manifest.csv`, `train_manifest.csv`, `source_manifest.csv` | Nguồn, tập dữ liệu, và ảnh đã dùng cho từng ngân sách và seed |
| `checkpoints/`, `config.json` | Head suy luận và cấu hình đã dùng |

## Tài liệu tham khảo

- Xia và cộng sự (2017), *AID: A Benchmark Data Set for Performance Evaluation of Aerial Scene Classification*. [Trang bộ dữ liệu](https://captain-whu.github.io/AID/)
- PyTorch, *Models and pre-trained weights*. [Torchvision](https://docs.pytorch.org/vision/stable/models.html)
