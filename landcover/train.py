"""Chạy thí nghiệm ít nhãn, lưu dự đoán, chỉ số và head để suy luận."""
import argparse
import csv
import json
import os
import platform
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import device, nn
from torch.utils.data import DataLoader

from .data import ImageDataset, holdout, load_split, scan, split_counts, training_indices, write_split
from .labels import CLASSES
from .models import MODEL_NAMES, build_backbone, device_for, normalize_features, seed_torch


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(backbone, loader, device):
    features = []
    indices = []
    labels = []
    with torch.no_grad():
        for images, target, index in loader:
            features.append(normalize_features(backbone(images.to(device))).cpu())
            indices.extend(index.tolist())
            labels.append(target)
    return torch.cat(features), torch.cat(labels), np.asarray(indices)


def fit_head(width, train_x, train_y, val_x, val_y, args, seed):
    seed_torch(seed)
    shuffle = torch.Generator().manual_seed(seed)
    # Head rất nhẹ. Giữ trên CPU sau khi backbone đã trích xuất đặc trưng.
    model = nn.Linear(width, len(CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss()
    best_state = None
    best_rank = (-1.0, float("-inf"))
    best_epoch = 0
    history = []
    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(train_y), generator=shuffle)
        sum_loss = 0.0
        model.train()
        for batch in order.split(args.batch_size):
            loss = loss_fn(model(train_x[batch]), train_y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sum_loss += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            logits = model(val_x)
            val_loss = loss_fn(logits, val_y).item()
            val_pred = logits.argmax(1)
        _, _, f1, _ = precision_recall_fscore_support(
            val_y, val_pred, labels=list(range(len(CLASSES))), average="macro", zero_division=0
        )
        history.append({
            "epoch": epoch,
            "train_loss": sum_loss / len(train_y),
            "val_loss": val_loss,
            "val_accuracy": accuracy_score(val_y, val_pred),
            "val_f1_macro": f1,
        })
        rank = (f1, -val_loss)
        if rank > best_rank:
            best_rank = rank
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch, perf_counter() - start


def evaluate(model, test_x, test_y):
    with torch.no_grad():
        probabilities = model(test_x).softmax(1)
        confidence, predictions = probabilities.max(1)
    precision, recall, f1, support = precision_recall_fscore_support(
        test_y, predictions, labels=list(range(len(CLASSES))), zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(test_y, predictions),
        "balanced_accuracy": float(recall.mean()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
    }
    per_class = [
        {"label": label, "precision": p, "recall": r, "f1": score, "support": n}
        for label, p, r, score, n in zip(CLASSES, precision, recall, f1, support)
    ]
    return metrics, per_class, predictions.tolist(), confidence.tolist()


def experiment(args):
    if args.split:
        data, parts = load_split(args.data, args.split)
        duplicates = 0
        if args.budgets is None:  # mặc định: dùng toàn bộ tập train
            args.budgets = [max(sum(data[i].label == c for i in parts["train_pool"])
                                for c in range(len(CLASSES)))]
    budgets = sorted(set(args.budgets or [5, 10, 20, 40]))
    seeds = list(dict.fromkeys(args.seeds))
    names = list(dict.fromkeys(args.models))
    keys = list(CLASSES)
    if (min(budgets) < 1 or args.batch_size < 1 or args.epochs < 1 or args.patience < 1
            or args.workers < 0 or args.threads < 1 or args.lr <= 0 or args.size < 32
            or min([args.split_seed, *seeds]) < 0):
        raise ValueError("Kiểm tra các tham số dương, kích thước ảnh >= 32 và seed không âm.")
    if min(args.val_fraction, args.test_fraction) <= 0 or args.val_fraction + args.test_fraction >= 1:
        raise ValueError("Tỷ lệ validation/test phải dương và có tổng nhỏ hơn 1.")
    device = device_for(args.device)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not args.split:
        data, duplicates = scan(args.data)
        parts = holdout(data, args.split_seed, args.val_fraction, args.test_fraction, budgets[-1])
    chosen = {
        (budget, seed): training_indices(data, parts["train_pool"], budget, seed)
        for budget in budgets for seed in seeds
    }
    union = sorted({index for selection in chosen.values() for index in selection})
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir()
    write_split(out / "split_manifest.csv", data, parts)
    write_csv(out / "train_manifest.csv", (
        {"budget": budget, "seed": seed, "path": data[index].path, "label": keys[data[index].label]}
        for (budget, seed), selected in chosen.items() for index in selected
    ))
    if (args.data / "source_manifest.csv").is_file():
        shutil.copyfile(args.data / "source_manifest.csv", out / "source_manifest.csv")
    config = {
        "dataset": args.dataset_name,
        "models": names,
        "budgets": budgets,
        "seeds": seeds,
        "split_seed": args.split_seed,
        "split_file": str(args.split) if args.split else None,
        "val_fraction": None if args.split else args.val_fraction,
        "test_fraction": None if args.split else args.test_fraction,
        "image_size": args.size,
        "views": args.views,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "learning_rate": args.lr,
        "workers": args.workers,
        "threads": args.threads,
        "device": str(device),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "split_counts": split_counts(data, parts),
        "exact_duplicates_removed": duplicates,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    def loader(indices, views=1, augment=False):
        ds = ImageDataset(
            args.data,
            data,
            indices,
            args.size,
            views=views,
            augment=augment
    )

    return DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.workers
    )

    runs = []
    predictions = []
    classifications = []
    all_history = []
    for name in names:
        print(f"{MODEL_NAMES[name]}: trích xuất đặc trưng ({str(device)})", flush=True)
        seed_torch(args.split_seed)
        backbone, width, weights = build_backbone(name)
        backbone = backbone.to(device)
        parameters = sum(parameter.numel() for parameter in backbone.parameters())
        started = perf_counter()
        # Train: bật Data Augmentation
        train_x, train_y, train_order = extract(
    backbone,
    loader(union, args.views, augment=True),
    device
)

        # Validation: không tăng cường dữ liệu
        val_x, val_y, _ = extract(
    backbone,
    loader(parts["val"], augment=False),
    device
)

        # Test: không tăng cường dữ liệu
        test_x, test_y, test_order = extract(
    backbone,
    loader(parts["test"], augment=False),
    device
)
        
        extract_seconds = perf_counter() - started
        del backbone
        offsets = {index: start for start, index in enumerate(train_order[::args.views].tolist())}
        for (budget, seed), selected in chosen.items():
            rows = [offsets[index] * args.views + view for index in selected for view in range(args.views)]
            head, history, best_epoch, fit_seconds = fit_head(
                width, train_x[rows], train_y[rows], val_x, val_y, args, seed
            )
            metrics, per_class, predicted, confidence = evaluate(head, test_x, test_y)
            identity = {"model": name, "budget": budget, "seed": seed}
            runs.append({
                **identity, **metrics, "best_epoch": best_epoch, "test_count": len(test_y),
                "backbone_params": parameters, "head_params": len(keys) * (width + 1),
                "extraction_seconds": extract_seconds, "head_fit_seconds": fit_seconds, "weights": weights,
            })
            all_history.extend({**identity, **row} for row in history)
            classifications.extend({**identity, **row} for row in per_class)
            predictions.extend({
                **identity, "path": data[index].path, "actual": keys[data[index].label],
                "predicted": keys[pred], "confidence": conf,
            } for index, pred, conf in zip(test_order, predicted, confidence))
            if budget == budgets[-1] and seed == seeds[0]:
                torch.save({
                    "model": name, "weights": weights, "classes": keys,
                    "image_size": args.size, "budget": budget, "seed": seed,
                    "split_seed": args.split_seed, "best_epoch": best_epoch,
                    "dataset": args.dataset_name, "head_state": head.state_dict(),
                }, checkpoint_dir / f"{name}.pt")
            print(f"  {budget} ảnh/lớp | seed {seed} | accuracy {metrics['accuracy']:.3f} | "
                  f"macro-F1 {metrics['f1_macro']:.3f}", flush=True)
    write_csv(out / "metrics.csv", runs)
    write_csv(out / "history.csv", all_history)
    write_csv(out / "per_class.csv", classifications)
    write_csv(out / "predictions.csv", predictions)
    print(f"Kết quả: {out.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Đường dẫn mới cho lần chạy.")
    parser.add_argument("--dataset-name", default="Bộ dữ liệu tùy chỉnh")
    parser.add_argument("--models", nargs="+", default=["resnet50", "vgg16", "densenet121"], choices=MODEL_NAMES)
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--split", type=Path, help="CSV do landcover.split tạo ra.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--split-seed", type=int, default=417)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--views", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    experiment(parser.parse_args())


if __name__ == "__main__":
    main()
