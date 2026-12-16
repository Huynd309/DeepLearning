"""Đánh giá checkpoint: accuracy, precision, recall, F1, ROC-AUC, ma trận nhầm lẫn."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)

from .data import load_split, open_rgb
from .labels import CLASSES
from .predict import load_predictor
from .train import write_csv


def plot_matrix(matrix, keys, path):
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, values, title, fmt in zip(axes, [matrix, share], ["Số ảnh", "Tỷ lệ theo lớp thật"],
                                        ["d", ".0%"]):
        axis.imshow(values, cmap="Blues", vmin=0)
        for (i, j), value in np.ndenumerate(values):
            axis.text(j, i, format(value, fmt), ha="center", va="center",
                      color="white" if value > values.max() * 0.6 else "black")
        axis.set(title=title, xlabel="Dự đoán", ylabel="Thực tế")
        axis.set_xticks(range(len(keys)), keys, rotation=30, ha="right")
        axis.set_yticks(range(len(keys)), keys)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--subset", choices=["test", "val", "train_pool"], default="test")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, help="Mặc định: <thư mục lần chạy>/eval_<subset>")
    args = parser.parse_args()
    samples, parts = load_split(args.data, args.split)
    classify = load_predictor(args.checkpoint, args.device)
    keys = list(CLASSES)
    actual, predicted, scores, rows = [], [], [], []
    for index in parts[args.subset]:
        sample = samples[index]
        result = classify(open_rgb(args.data / sample.path), len(keys))
        by_label = {r["label"]: r["diem_softmax"] for r in result}
        best = result[0]["label"]
        actual.append(sample.label)
        predicted.append(keys.index(best))
        scores.append([by_label[k] for k in keys])
        rows.append({"path": sample.path, "actual": keys[sample.label], "predicted": best,
                     "confidence": by_label[best], "correct": keys[sample.label] == best})
    labels = list(range(len(keys)))
    metrics = {"subset": args.subset, "images": len(actual),
               "accuracy": accuracy_score(actual, predicted),
               "balanced_accuracy": balanced_accuracy_score(actual, predicted),
               "cohen_kappa": cohen_kappa_score(actual, predicted)}
    for average in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            actual, predicted, labels=labels, average=average, zero_division=0)
        metrics.update({f"precision_{average}": p, f"recall_{average}": r, f"f1_{average}": f})
    scores = np.asarray(scores, dtype=float)
    scores /= scores.sum(axis=1, keepdims=True)
    metrics["roc_auc_ovr_macro"] = roc_auc_score(actual, scores, multi_class="ovr", labels=labels)
    report = classification_report(actual, predicted, labels=labels, target_names=keys,
                                   digits=4, zero_division=0)
    out = args.out or args.checkpoint.parent.parent / f"eval_{args.subset}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    write_csv(out / "predictions.csv", rows)
    plot_matrix(confusion_matrix(actual, predicted, labels=labels), keys, out / "confusion_matrix.png")
    print(report)
    for name, value in metrics.items():
        print(f"{name:<22}{value:.4f}" if isinstance(value, float) else f"{name:<22}{value}")
    print(f"\nĐã lưu vào: {out.resolve()}")


if __name__ == "__main__":
    main()
