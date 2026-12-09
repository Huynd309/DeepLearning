"""Tạo bảng tổng hợp và biểu đồ từ số liệu đã ghi của một thí nghiệm."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from .labels import CLASSES

NAMES = {
    "custom_cnn": "CNN tự viết (từ đầu)",
    "resnet50": "ResNet50",
    "vgg16": "VGG16",
    "densenet121": "DenseNet121",
    "resnet50_random": "ResNet50 (ngẫu nhiên)",
}
COLORS = {
    "custom_cnn": "#006B61",
    "resnet50": "#006B61",
    "vgg16": "#A04326",
    "densenet121": "#3857A1",
    "resnet50_random": "#716583",
}
MARKERS = {"custom_cnn": "o", "resnet50": "o", "vgg16": "s", "densenet121": "D", "resnet50_random": "^"}
INK = "#142F33"
MUTED = "#4E6669"
GRID = "#DCE7E5"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def summarize(metrics, names, budgets):
    scores = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]
    result = []
    for name in names:
        for budget in budgets:
            runs = [row for row in metrics if row["model"] == name and int(row["budget"]) == budget]
            row = {"model": name, "budget": budget, "runs": len(runs)}
            for score in scores:
                values = [float(run[score]) for run in runs]
                row[f"{score}_mean"] = float(np.mean(values))
                row[f"{score}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            for key in ("backbone_params", "head_params", "test_count", "weights"):
                row[key] = runs[0][key]
            result.append(row)
    return result


def save(figure, out, name):
    figure.savefig(out / f"{name}.png", dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(length=0, labelcolor=MUTED, pad=7)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_budget(summary, names, budgets, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), layout="constrained")
    for axis, (score, title) in zip(axes, [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1")]):
        for name in names:
            rows = [row for row in summary if row["model"] == name]
            middle = np.array([row[f"{score}_mean"] for row in rows])
            spread = np.array([row[f"{score}_sd"] for row in rows])
            axis.errorbar(budgets, middle, yerr=np.vstack([np.minimum(spread, middle),
                          np.minimum(spread, 1 - middle)]), capsize=3, color=COLORS[name],
                          linewidth=1.8, marker=MARKERS[name], markersize=5, label=NAMES[name])
        axis.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=10)
        axis.set_xticks(budgets)
        axis.set_xlabel("Ảnh huấn luyện có nhãn mỗi lớp", color=MUTED, labelpad=8)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        lower = min(row[f"{score}_mean"] - row[f"{score}_sd"] for row in summary)
        axis.set_ylim(max(0, min(0.8, np.floor((lower - 0.04) * 10) / 10)), 1.025)
        style_axis(axis)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=min(len(names), 4), frameon=False)
    save(fig, out, "01_hieu_nang_theo_so_nhan")


def plot_matrix(predictions, names, budget, seed, out):
    keys = tuple(CLASSES)
    display = ["Rừng", "Nông nghiệp", "Dân cư", "Mặt nước", "Đất trống"]
    matrices = []
    for name in names:
        matrix = np.zeros((len(keys), len(keys)), dtype=int)
        selected = [row for row in predictions if row["model"] == name
                    and int(row["budget"]) == budget and int(row["seed"]) == seed]
        for row in selected:
            matrix[keys.index(row["actual"]), keys.index(row["predicted"])] += 1
        matrices.append(matrix)
    top = max(matrix.max() for matrix in matrices)
    cmap = LinearSegmentedColormap.from_list("matrix", ["#F4F8F7", "#9CCBC3", "#00655C"])
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.45), squeeze=False, layout="constrained")
    for axis, matrix, name in zip(axes[0], matrices, names):
        axis.imshow(matrix, cmap=cmap, vmin=0, vmax=top)
        for (row, col), count in np.ndenumerate(matrix):
            color = "white" if count > top * 0.60 else (MUTED if count == 0 else INK)
            axis.text(col, row, str(count), ha="center", va="center", color=color, fontsize=10,
                      fontweight="bold" if count else "normal")
        axis.set_title(NAMES[name], color=INK, fontsize=12, fontweight="bold", pad=9)
        axis.set_xticks(range(len(keys)), display, rotation=33, ha="right", rotation_mode="anchor")
        axis.set_yticks(range(len(keys)), display if axis is axes[0, 0] else [])
        axis.tick_params(length=0, labelcolor=MUTED, labelsize=8, pad=4)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_xlabel("Nhãn dự đoán", color=MUTED)
    axes[0, 0].set_ylabel("Nhãn thực tế", color=MUTED)
    save(fig, out, "02_ma_tran_nham_lan")


def plot_history(history, name, budget, seed, best_epoch, out):
    rows = [row for row in history if row["model"] == name and int(row["budget"]) == budget
            and int(row["seed"]) == seed]
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), layout="constrained")
    for axis, title in zip(axes, ["Cross-entropy loss", "Macro-F1 trên validation"]):
        axis.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK)
        axis.set_xlabel("Epoch", color=MUTED)
        axis.axvline(best_epoch, color="#756884", linestyle="--", linewidth=1.1,
                     label=f"Epoch được chọn ({best_epoch})")
        style_axis(axis)
    axes[0].plot(epochs, [float(row["train_loss"]) for row in rows], color=COLORS["resnet50"], label="Train")
    axes[0].plot(epochs, [float(row["val_loss"]) for row in rows], color=COLORS["densenet121"], label="Validation")
    axes[1].plot(epochs, [float(row["val_f1_macro"]) for row in rows], color=COLORS["resnet50"])
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for axis in axes:
        axis.legend(frameon=False, fontsize=9)
    save(fig, out, "03_lich_su_huan_luyen")


def generate(run_dir):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    names, budgets = config["models"], config["budgets"]
    first_seed = config["seeds"][0]
    metrics = read_csv(run_dir / "metrics.csv")
    summary = summarize(metrics, names, budgets)
    with (run_dir / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    out = run_dir / "charts"
    out.mkdir(exist_ok=True)
    plot_budget(summary, names, budgets, out)
    plot_matrix(read_csv(run_dir / "predictions.csv"), names, budgets[-1], first_seed, out)
    name = "resnet50" if "resnet50" in names else names[0]
    reference = next(row for row in metrics if row["model"] == name and int(row["budget"]) == budgets[-1]
                     and int(row["seed"]) == first_seed)
    plot_history(read_csv(run_dir / "history.csv"), name, budgets[-1], first_seed,
                 int(reference["best_epoch"]), out)
    print(f"Bảng so sánh và biểu đồ: {run_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    generate(parser.parse_args().run)
