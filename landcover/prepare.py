"""Tải một mẫu AID tái lập hoặc chuẩn hóa AID đã giải nén."""
import argparse
import csv
import json
import random
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image

from .labels import AID_GROUPS

REPO = "blanchon/AID"
REVISION = "d9b5531544523f29d365a77a007b2ace3cea6882"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=35) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code in {401, 403, 404}):
                raise
            time.sleep(1 + attempt)


def catalog(source):
    if source is not None:
        return {
            folder: sorted(str(p.relative_to(source)) for p in (source / folder).rglob("*")
                           if p.is_file() and p.suffix.lower() in EXTENSIONS)
            for folders in AID_GROUPS.values() for folder in folders
        }
    siblings = json.loads(fetch(f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}"))["siblings"]
    by_folder = {folder: [] for folders in AID_GROUPS.values() for folder in folders}
    for item in siblings:
        path = PurePosixPath(item["rfilename"])
        if len(path.parts) == 3 and path.parts[0] == "data" and path.suffix.lower() in EXTENSIONS:
            if path.parts[1] in by_folder:
                by_folder[path.parts[1]].append(str(path))
    return {folder: sorted(paths) for folder, paths in by_folder.items()}


def select(by_folder, maximum, seed):
    rng = random.Random(seed)
    for key, folders in AID_GROUPS.items():
        groups = [list(by_folder[folder]) for folder in folders]
        if any(not group for group in groups):
            raise ValueError(f"Thiếu thư mục gốc cho {key}. Cần: {', '.join(folders)}")
        for group in groups:
            rng.shuffle(group)
        count = sum(map(len, groups))
        if maximum and count < maximum:
            raise ValueError(f"{key} chỉ có {count} ảnh, cần {maximum}.")
        emitted = 0
        while emitted < (maximum or count):
            for folder, group in zip(folders, groups):
                if group and emitted < (maximum or count):
                    yield key, folder, group.pop()
                    emitted += 1


def prepare(args):
    if args.per_class < 0 or args.workers < 1:
        raise ValueError("--per-class phải >= 0 và --workers phải >= 1.")
    rows = list(select(catalog(args.aid_dir), args.per_class, args.seed))
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    expected = {f"{key}/{kind}_{PurePosixPath(path).name}" for key, kind, path in rows}
    existing = {
        file.relative_to(root).as_posix()
        for key in AID_GROUPS for file in (root / key).glob("*")
        if file.is_file() and file.suffix.lower() in EXTENSIONS
    }
    if existing - expected:
        raise ValueError("Thư mục đích đã có một mẫu khác. Hãy chọn thư mục đích mới.")
    for key in AID_GROUPS:
        (root / key).mkdir(exist_ok=True)

    def copy(row):
        key, kind, path = row
        destination = root / key / f"{kind}_{PurePosixPath(path).name}"
        if not destination.is_file():
            temp = destination.with_suffix(destination.suffix + ".part")
            try:
                if args.aid_dir is None:
                    content = fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quote(path)}")
                    with Image.open(BytesIO(content)) as image:
                        image.verify()
                    temp.write_bytes(content)
                else:
                    shutil.copyfile(args.aid_dir / path, temp)
                temp.replace(destination)
            finally:
                temp.unlink(missing_ok=True)
        return (
            destination.relative_to(root).as_posix(), key, kind, path,
            f"{REPO}@{REVISION}" if args.aid_dir is None else "AID (local)",
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with (root / "source_manifest.tmp").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["path", "label", "aid_class", "aid_path", "source"])
            for index, row in enumerate(pool.map(copy, rows), start=1):
                writer.writerow(row)
                if index % 25 == 0 or index == len(rows):
                    print(f"Ảnh đã chuẩn bị: {index}/{len(rows)}", flush=True)
    (root / "source_manifest.tmp").replace(root / "source_manifest.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--aid-dir", type=Path, help="Thư mục AID gốc sau khi giải nén.")
    parser.add_argument("--per-class", type=int, default=70, help="0 lấy tất cả, mặc định 70 ảnh/lớp đích.")
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--workers", type=int, default=12)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
