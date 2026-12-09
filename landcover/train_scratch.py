"""Huấn luyện toàn bộ CNN tự viết từ đầu, không dùng pretrained."""
import argparse
import json
import shutil
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import ImageDataset, holdout, image_transform, scan, split_counts, training_indices, write_split
from .labels import CLASSES
from .models import LandcoverCNN, device_for, seed_torch
from .train import evaluate, write_csv


def experiment(args):
    if (args.budget < 1 or args.size < 32 or args.epochs < 1 or args.patience < 1
            or args.batch_size < 2 or args.lr <= 0 or args.threads < 1
            or min(args.seed, args.split_seed) < 0):
        raise ValueError("Kiểm tra budget, epoch, patience, lr, threads > 0; batch >= 2, size >= 32, seed >= 0.")
    torch.set_num_threads(args.threads)
    seed_torch(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = device_for(args.device)
    samples, duplicates = scan(args.data)
    parts = holdout(samples, args.split_seed, 0.2, 0.2, args.budget)
    selected = training_indices(samples, parts["train_pool"], args.budget, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "checkpoints").mkdir()
    write_split(args.out / "split_manifest.csv", samples, parts)
    write_csv(args.out / "train_manifest.csv", (
        {"budget": args.budget, "seed": args.seed, "path": samples[i].path,
         "label": list(CLASSES)[samples[i].label]} for i in selected
    ))
    if (args.data / "source_manifest.csv").is_file():
        shutil.copyfile(args.data / "source_manifest.csv", args.out / "source_manifest.csv")

    # Cache ảnh đã resize trên CPU, không cache đặc trưng: mọi lớp CNN vẫn học.
    def cache(indices, views=1):
        dataset = ImageDataset(args.data, samples, indices, args.size, views)
        dataset.transform = image_transform(args.size, "rgb_half")
        images, labels = [], []
        for image, label, _ in dataset:
            images.append(image)
            labels.append(label)
        return TensorDataset(torch.stack(images), torch.tensor(labels, dtype=torch.long))

    print("Đọc và resize ảnh; chỉ tăng cường ảnh train…", flush=True)
    train_set = cache(selected, views=3)
    val_set = cache(parts["val"])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    model = LandcoverCNN(len(CLASSES)).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    assert all(p.requires_grad for p in model.parameters())
    config = {
        "dataset": args.dataset_name, "models": ["custom_cnn"],
        "budgets": [args.budget], "seeds": [args.seed], "split_seed": args.split_seed,
        "image_size": args.size, "normalization": "rgb_half", "views": 3,
        "val_fraction": 0.2, "test_fraction": 0.2,
        "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
        "learning_rate": args.lr, "weight_decay": 0.001, "device": str(device),
        "threads": args.threads, "torch": str(torch.__version__),
        "pretrained": False, "trainable_parameters": parameters,
        "split_counts": split_counts(samples, parts), "exact_duplicates_removed": duplicates,
    }
    (args.out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"LandcoverCNN: {parameters:,} tham số; train toàn bộ từ khởi tạo ngẫu nhiên ({device}).", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)
    loss_fn = nn.CrossEntropyLoss()
    identity = {"model": "custom_cnn", "budget": args.budget, "seed": args.seed}
    history, best_rank, best_epoch = [], (-1.0, float("-inf")), 0
    checkpoint = args.out / "checkpoints/custom_cnn.pt"

    def collect(loader):
        model.eval()
        logits, labels = [], []
        with torch.inference_mode():
            for x, y in loader:
                logits.append(model(x.to(device)).cpu())
                labels.append(y)
        return torch.cat(logits), torch.cat(labels)

    start = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        val_logits, val_y = collect(val_loader)
        val_loss = loss_fn(val_logits, val_y).item()
        val_metrics, _, _, _ = evaluate(nn.Identity(), val_logits, val_y)
        f1 = val_metrics["f1_macro"]
        history.append({**identity, "epoch": epoch, "train_loss": total_loss / len(train_set),
                        "val_loss": val_loss, "val_accuracy": val_metrics["accuracy"], "val_f1_macro": f1})
        write_csv(args.out / "history.csv", history)
        if (f1, -val_loss) > best_rank:
            best_rank, best_epoch = (f1, -val_loss), epoch
            torch.save({
                "model": "custom_cnn", "weights": "RANDOM_TRAINED_FROM_SCRATCH",
                "classes": list(CLASSES), "image_size": args.size, "normalization": "rgb_half",
                "budget": args.budget, "seed": args.seed, "split_seed": args.split_seed,
                "best_epoch": epoch, "dataset": args.dataset_name,
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }, checkpoint)
        print(f"Epoch {epoch:02d} | train loss {history[-1]['train_loss']:.3f} | "
              f"val loss {val_loss:.3f} | val F1 {f1:.3f} | best {best_epoch}", flush=True)
        if epoch - best_epoch >= args.patience:
            break
    fit_seconds = perf_counter() - start
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["model_state"])
    # Test chỉ được dùng sau khi đã chọn checkpoint bằng validation.
    test_logits, test_y = collect(DataLoader(cache(parts["test"]), batch_size=args.batch_size))
    metrics, per_class, predicted, confidence = evaluate(nn.Identity(), test_logits, test_y)
    write_csv(args.out / "metrics.csv", [{
        **identity, **metrics, "best_epoch": best_epoch, "test_count": len(test_y),
        "backbone_params": sum(p.numel() for p in model.features.parameters()),
        "head_params": sum(p.numel() for p in model.classifier.parameters()),
        "extraction_seconds": 0.0, "head_fit_seconds": fit_seconds,
        "weights": "RANDOM_TRAINED_FROM_SCRATCH", "total_fit_seconds": fit_seconds,
    }])
    write_csv(args.out / "per_class.csv", ({**identity, **row} for row in per_class))
    write_csv(args.out / "predictions.csv", (
        {**identity, "path": samples[index].path, "actual": list(CLASSES)[samples[index].label],
         "predicted": list(CLASSES)[pred], "confidence": conf}
        for index, pred, conf in zip(parts["test"], predicted, confidence)
    ))
    print(f"Test accuracy {metrics['accuracy']:.3f} | macro-F1 {metrics['f1_macro']:.3f}", flush=True)
    print(f"Checkpoint: {checkpoint.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset-name", default="AID-5 · CNN tự viết")
    parser.add_argument("--budget", type=int, default=40, help="Số ảnh gốc train mỗi lớp.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--split-seed", type=int, default=417)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    experiment(parser.parse_args())


if __name__ == "__main__":
    main()
