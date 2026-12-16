"""Kiểm tra PyTorch có dùng được GPU không."""
import sys

import torch

print("PyTorch:", torch.__version__, "| CUDA đi kèm:", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("CHƯA dùng được GPU. Xem HUONG_DAN_GPU.md, mục 1.")
x = torch.randn(1, 3, 64, 64, device="cuda")
torch.nn.Conv2d(3, 8, 3).cuda()(x).sum().backward()
memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"OK: {torch.cuda.get_device_name(0)} ({memory:.1f} GB)")
