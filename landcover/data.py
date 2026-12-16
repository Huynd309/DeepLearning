"""Tạo các tập dữ liệu phân tầng và tiền xử lý ảnh RGB."""
import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from .labels import CLASSES
from .prepare import EXTENSIONS


@dataclass(frozen=True)
class Sample:
    path: str
    label: int
    sha256: str


def scan(root):
    data = []
    seen = {}
    duplicates = 0

    for label, key in enumerate(CLASSES):
        folder = root / key

        if not folder.is_dir():
            raise ValueError(f"Thiếu thư mục dữ liệu: {folder}")

        for file in sorted(folder.rglob("*")):
            if not file.is_file() or file.suffix.lower() not in EXTENSIONS:
                continue

            digest = hashlib.sha256(file.read_bytes()).hexdigest()

            if digest in seen:
                if seen[digest].label != label:
                    raise ValueError(
                        f"Ảnh giống hệt được gán hai nhãn: "
                        f"{file} và {seen[digest].path}"
                    )

                duplicates += 1
                continue

            sample = Sample(
                file.relative_to(root).as_posix(),
                label,
                digest
            )

            seen[digest] = sample
            data.append(sample)

    return data, duplicates


def holdout(samples, seed, val_fraction, test_fraction, max_budget):
    rng = np.random.default_rng(seed)
    parts = {"train_pool": [], "val": [], "test": []}

    for label, key in enumerate(CLASSES):
        group = [
            i for i, sample in enumerate(samples)
            if sample.label == label
        ]

        order = rng.permutation(group).tolist()

        val_size = max(1, int(len(group) * val_fraction))
        test_size = max(1, int(len(group) * test_fraction))

        if len(group) < val_size + test_size + max_budget:
            raise ValueError(
                f"{key}: có {len(group)} ảnh, cần ít nhất "
                f"{val_size + test_size + max_budget} "
                f"cho cấu hình hiện tại."
            )

        parts["val"].extend(order[:val_size])
        parts["test"].extend(
            order[val_size:val_size + test_size]
        )
        parts["train_pool"].extend(
            order[val_size + test_size:]
        )

    return parts


def training_indices(samples, indices, budget, seed):
    rng = np.random.default_rng(seed)
    chosen = []

    for label in range(len(CLASSES)):
        group = [
            index for index in indices
            if samples[index].label == label
        ]

        chosen.extend(
            rng.permutation(group)[:budget].tolist()
        )

    return chosen


def load_split(root, path):
    """Đọc CSV do landcover.split tạo ra."""
    keys = list(CLASSES)

    samples = []
    parts = {
        "train_pool": [],
        "val": [],
        "test": []
    }

    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if not (root / row["path"]).is_file():
                raise ValueError(
                    f"Không thấy ảnh {root / row['path']}. "
                    f"Kiểm tra --data."
                )

            parts[row["split"]].append(len(samples))

            samples.append(
                Sample(
                    row["path"],
                    keys.index(row["label"]),
                    row["sha256"]
                )
            )

    return samples, parts


def write_split(path, samples, parts):
    names = list(CLASSES)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "split",
            "path",
            "label",
            "sha256"
        ])

        for split, indices in parts.items():
            for index in indices:
                sample = samples[index]

                writer.writerow([
                    split,
                    sample.path,
                    names[sample.label],
                    sample.sha256
                ])


def split_counts(samples, parts):
    keys = list(CLASSES)

    return {
        split: dict(
            Counter(
                keys[samples[index].label]
                for index in indices
            )
        )
        for split, indices in parts.items()
    }


def image_transform(size, normalization="imagenet"):
    if normalization == "rgb_half":
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)

    elif normalization == "imagenet":
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

    else:
        raise ValueError(
            f"Chuẩn hóa không hợp lệ: {normalization}"
        )

    return transforms.Compose([
        transforms.Resize(
            (size, size),
            antialias=True
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=mean,
            std=std
        ),
    ])


def augmentation_transform():
    """
    Các phép tăng cường dữ liệu áp dụng ngẫu nhiên
    cho ảnh thuộc tập train.
    """

    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),

        transforms.RandomVerticalFlip(p=0.5),

        transforms.RandomChoice([
            transforms.Lambda(
                lambda image: image
            ),
            transforms.Lambda(
                lambda image: image.transpose(
                    Image.Transpose.ROTATE_90
                )
            ),
            transforms.Lambda(
                lambda image: image.transpose(
                    Image.Transpose.ROTATE_180
                )
            ),
            transforms.Lambda(
                lambda image: image.transpose(
                    Image.Transpose.ROTATE_270
                )
            ),
        ]),

        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.10,
            hue=0.02
        ),
    ])


def open_rgb(path: Path):
    try:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    except OSError as error:
        raise ValueError(
            f"Không đọc được ảnh {path}: {error}"
        ) from error


class ImageDataset(Dataset):
    def __init__(
        self,
        root,
        samples,
        indices,
        size,
        views=1,
        augment=False,
        normalization="imagenet"
    ):
        self.root = root
        self.samples = samples
        self.indices = indices
        self.views = views

        self.transform = image_transform(
            size,
            normalization
        )

        self.augment = (
            augmentation_transform()
            if augment
            else None
        )

    def __len__(self):
        return len(self.indices) * self.views

    def __getitem__(self, item):
        offset, view = divmod(item, self.views)

        index = self.indices[offset]
        sample = self.samples[index]

        image = open_rgb(
            self.root / sample.path
        )

        # Giữ lại các view cũ để tương thích với train.py.
        if view == 1:
            image = image.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        elif view == 2:
            image = image.transpose(
                Image.Transpose.ROTATE_90
            )

        # Chỉ tăng cường dữ liệu khi augment=True.
        if self.augment is not None:
            image = self.augment(image)

        image = self.transform(image)

        return image, sample.label, index