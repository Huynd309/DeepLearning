"""Chia lại train/val/test (phân tầng theo lớp). Chỉ ghi CSV, không di chuyển hay sửa ảnh."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from .labels import AID_GROUPS, CLASSES
from .prepare import EXTENSIONS

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT.parent / "data"


def layout(folder):
    """Trả về {nhãn: [thư mục]} nếu folder đúng cấu trúc 5 lớp hoặc AID gốc."""
    children = {p.name.lower(): p for p in folder.iterdir() if p.is_dir()}
    if all(key in children for key in CLASSES):
        return {key: [children[key]] for key in CLASSES}
    if all(name.lower() in children for names in AID_GROUPS.values() for name in names):
        return {key: [children[n.lower()] for n in names] for key, names in AID_GROUPS.items()}
    return None


def find_data(start):
    if not start.is_dir():
        raise SystemExit(f"Không thấy thư mục dữ liệu: {start}\nHãy chỉ định bằng --data")
    folders = [start] + sorted(
        p for pattern in ("*", "*/*", "*/*/*") for p in start.glob(pattern) if p.is_dir())
    found = [f for f in folders if layout(f)]
    if len(found) == 1:
        return found[0]
    if found:
        raise SystemExit("Có nhiều thư mục phù hợp, hãy chọn một bằng --data:\n  "
                         + "\n  ".join(map(str, found)))
    tree = "\n  ".join(str(f.relative_to(start)) for f in folders[1:41])
    raise SystemExit(f"Không tìm thấy 5 thư mục lớp ({', '.join(CLASSES)}) trong {start}.\n"
                     f"Các thư mục đang có:\n  {tree or '(không có thư mục con)'}")


def collect(root):
    mapping, seen, samples, duplicates = layout(root), {}, [], 0
    for key, folders in mapping.items():
        for folder in folders:
            for file in sorted(folder.rglob("*")):
                if not file.is_file() or file.suffix.lower() not in EXTENSIONS:
                    continue
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                if digest in seen:
                    if seen[digest] != key:
                        raise SystemExit(f"Ảnh giống hệt nhau nằm ở hai lớp: {file}")
                    duplicates += 1
                    continue
                seen[digest] = key
                samples.append((file.relative_to(root).as_posix(), key, digest))
    return samples, duplicates


def split(samples, val, test, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for key in CLASSES:
        group = [s for s in samples if s[1] == key]
        if len(group) < 3:
            raise SystemExit(f"Lớp {key} chỉ có {len(group)} ảnh, cần ít nhất 3.")
        order = rng.permutation(len(group)).tolist()
        n_val = max(1, round(len(group) * val))
        n_test = max(1, round(len(group) * test))
        if n_val + n_test >= len(group):
            raise SystemExit(f"Lớp {key} không còn ảnh để train, hãy giảm --val/--test.")
        for position, index in enumerate(order):
            name = "val" if position < n_val else "test" if position < n_val + n_test else "train_pool"
            rows.append((name, *group[index]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=ROOT / "splits/split.csv")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=417)
    args = parser.parse_args()
    if min(args.train, args.val, args.test) <= 0 or abs(args.train + args.val + args.test - 1) > 1e-6:
        raise SystemExit("--train, --val, --test phải dương và có tổng bằng 1.")
    if args.out.exists():
        raise SystemExit(f"{args.out} đã tồn tại. Dùng --out với tên khác để không ghi đè.")
    data = find_data(args.data.resolve())
    samples, duplicates = collect(data)
    rows = split(samples, args.val, args.test, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "path", "label", "sha256"])
        writer.writerows(rows)
    print(f"Dữ liệu: {data}\nĐã bỏ {duplicates} ảnh trùng.\n")
    print(f"{'lớp':<14}{'train':>8}{'val':>8}{'test':>8}")
    for key in CLASSES:
        counts = [sum(r[0] == s and r[2] == key for r in rows) for s in ("train_pool", "val", "test")]
        print(f"{key:<14}" + "".join(f"{c:>8}" for c in counts))
    print(f'\nBước tiếp theo:\npython -m landcover.train_scratch --data "{data}" --split "{args.out}" '
          f'--out results/gpu_cnn_01 --device cuda')
    print(f'python -m landcover.evaluate --data "{data}" --split "{args.out}" '
          f'--checkpoint results/gpu_cnn_01/checkpoints/custom_cnn.pt')


if __name__ == "__main__":
    main()
