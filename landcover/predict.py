"""Dự đoán nhãn cho một hoặc nhiều ảnh RGB."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from .data import image_transform, open_rgb
from .labels import CLASSES
from .models import LandcoverCNN, build_backbone, device_for, normalize_features, seed_torch


def load_predictor(checkpoint, device_name="auto"):
    device = device_for(device_name)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    keys = saved["classes"]
    if list(CLASSES) != keys:
        raise ValueError("Danh sách lớp của checkpoint khác danh sách lớp trong dự án.")
    seed_torch(saved["split_seed"])
    if saved["model"] == "custom_cnn":
        network = LandcoverCNN(len(keys)).to(device)
        network.load_state_dict(saved["model_state"])
        network.eval()
        forward = network
    else:
        backbone, width, weights = build_backbone(saved["model"])
        if weights != saved["weights"]:
            raise ValueError("Checkpoint yêu cầu bộ trọng số backbone khác.")
        backbone = backbone.to(device)
        head = nn.Linear(width, len(keys)).to(device)
        head.load_state_dict(saved["head_state"])
        head.eval()
        forward = lambda x: head(normalize_features(backbone(x)))
    transform = image_transform(saved["image_size"], saved.get("normalization", "imagenet"))

    def classify(image, top_k=5):
        if not 1 <= top_k <= len(keys):
            raise ValueError(f"--top-k cần nằm trong khoảng 1–{len(keys)}.")
        with torch.inference_mode():
            x = transform(image).unsqueeze(0).to(device)
            probabilities = forward(x).softmax(dim=1)[0]
            values, indices = probabilities.topk(top_k)
        return [
            {"label": keys[index], "nhan": CLASSES[keys[index]], "diem_softmax": round(value, 6)}
            for value, index in zip(values.tolist(), indices.tolist())
        ]

    classify.model_name = saved["model"]
    return classify


def predict(checkpoint, images, top_k, device_name):
    classify = load_predictor(checkpoint, device_name)
    results = []
    for path in images:
        scores = classify(open_rgb(path), top_k)
        results.append({"anh": str(path), "nhan_du_doan": scores[0]["nhan"], "top_k": scores})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, help="Tùy chọn lưu JSON, mặc định in ra màn hình.")
    args = parser.parse_args()
    result = predict(args.checkpoint, args.images, args.top_k, args.device)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
