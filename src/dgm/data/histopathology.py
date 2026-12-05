"""Histopathology images from Kaggle, prepared for generative modeling.

AI-assisted supporting code for downloading, splitting, and preprocessing the data.

Source: https://www.kaggle.com/datasets/rushilprajapati/data-final (the Histopathology
collection: 5,179 RGB images under ``data/Histopathology/`` inside the 2.4 GB archive).

Download once (resumes after network errors; no Kaggle account needed), extract only the
Histopathology collection, and cache resized RGB arrays:

    uv run python -m dgm.data.histopathology --sizes 64

Splits used in this repo
- The collection has no official train/val/test split. Images are grouped by a 64-bit
  difference hash (dHash), taken as the smallest over the 8 rotations / mirrors of the image,
  so exact copies (such as ``image_0.png`` and ``image_0 (2).png``) and rotated or mirrored
  copies always land in the same split and never leak into validation or test. (Copies
  that differ in other ways, e.g. crops or color changes, are not caught.)
- Default group split (seeded, recorded in ``meta.json``): 70% train / 10% val / 20% test.
  Hold out ``test`` as the reference set for final FID and Inception Score.

Preprocessing: RGB, center crop to a square, resize to ``size x size`` (Lanczos).
Saved as ``data/processed/histopathology/<size>px/<split>.npz`` with ``images``
``(N, 3, H, W)`` uint8, ``labels`` ``(N,)`` int64 zeros (unconditional single collection),
``files`` ``(N,)`` str, and ``orig_sizes`` ``(N, 2)`` int32 ``(width, height)``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from tqdm import tqdm

from dgm.data.download import download_file, extract_zip
from dgm.training.runs import read_json, write_json
from dgm.utils.paths import data_dir

KAGGLE_DATASET = "rushilprajapati/data-final"
DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
COLLECTION = "Histopathology"
SPLITS = ("train", "val", "test")
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def archive_path() -> Path:
    return data_dir() / "downloads" / "histopathology-data-final.zip"


def raw_dir() -> Path:
    return data_dir() / "raw" / "histopathology"


def processed_dir(image_size: int) -> Path:
    return data_dir() / "processed" / "histopathology" / f"{image_size}px"


# --- Download --------------------------------------------------------------------


def is_histopathology_member(name: str) -> bool:
    """True for image files inside the archive's ``Histopathology/`` folder."""
    path = PurePosixPath(name)
    parts = path.parts
    if not parts or name.endswith("/") or "__MACOSX" in parts:
        return False
    in_collection = any(part.lower() == COLLECTION.lower() for part in parts[:-1])
    return in_collection and path.suffix.lower() in IMAGE_SUFFIXES


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and "__MACOSX" not in path.parts


def find_image_root(root: Path) -> Path:
    """Return the folder under ``root`` that holds the histopathology images.

    Prefers the shallowest folder named ``Histopathology`` with images anywhere below it (so
    images in sub-folders are not lost); else the shallowest folder that directly holds images.
    """
    if root.is_dir():
        folders = [p for p in root.rglob("*") if p.is_dir() and "__MACOSX" not in p.parts]
        named = sorted(
            (p for p in folders if p.name.lower() == COLLECTION.lower()),
            key=lambda p: len(p.parts),
        )
        for folder in named:
            if any(_is_image(p) for p in folder.rglob("*")):
                return folder
        for folder in sorted([root, *folders], key=lambda p: len(p.parts)):
            if any(_is_image(p) for p in folder.iterdir()):
                return folder
    raise FileNotFoundError(
        f"No histopathology images under {root}. Run:\n"
        "    uv run python -m dgm.data.histopathology --sizes 64"
    )


def download(*, keep_archive: bool = False) -> Path:
    """Download the zip and extract only ``Histopathology/`` into ``data/raw/histopathology``."""
    try:
        return find_image_root(raw_dir())
    except FileNotFoundError:
        pass
    archive = download_file(
        DOWNLOAD_URL,
        archive_path(),
        desc="Histopathology zip (2.4 GB)",
    )
    extract_zip(archive, raw_dir(), keep=is_histopathology_member)
    if not keep_archive:
        archive.unlink()
    return find_image_root(raw_dir())


# --- Indexing, hashing, and splitting --------------------------------------------


def list_images(image_root: Path) -> list[Path]:
    """All histopathology image files under ``image_root`` (sub-folders too), sorted."""
    return sorted(p for p in image_root.rglob("*") if _is_image(p))


def compute_dhash(img: Image.Image) -> str:
    """64-bit horizontal difference hash (16 hex chars); equal for exact / resaved copies."""
    small = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(small, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
    packed = np.packbits(bits)
    return packed.tobytes().hex()


# The 8 symmetries of the square (D4): identity, 3 rotations, 4 mirrors.
_D4 = (
    None,
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
    Image.Transpose.FLIP_LEFT_RIGHT,
    Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.TRANSPOSE,
    Image.Transpose.TRANSVERSE,
)


def compute_dhash_d4(img: Image.Image) -> str:
    """Smallest dHash over the 8 rotations / mirrors of ``img``.

    Rotated or mirrored copies of one patch (common in augmented Kaggle sets) get the same key,
    so they land in the same split. Training uses dihedral augmentation, so such a copy in the
    test split would otherwise be a leaked training image.
    """
    gray = img.convert("L")
    return min(compute_dhash(gray if op is None else gray.transpose(op)) for op in _D4)


def split_groups(
    group_keys: Sequence[str],
    val_fraction: float = 0.10,
    test_fraction: float = 0.20,
    seed: int = 0,
) -> dict[str, list[int]]:
    """Split indices into train/val/test so every duplicate group stays in one split."""
    if not (0.0 <= val_fraction < 1.0 and 0.0 <= test_fraction < 1.0):
        raise ValueError("val_fraction and test_fraction must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1")
    groups = sorted(set(group_keys))
    n_groups = len(groups)
    n_test = round(n_groups * test_fraction)
    n_val = round(n_groups * val_fraction)
    if test_fraction > 0 and n_test == 0 and n_groups >= 3:
        n_test = 1
    if val_fraction > 0 and n_val == 0 and n_groups - n_test >= 2:
        n_val = 1
    if n_test + n_val >= n_groups:
        raise ValueError(f"too few unique groups ({n_groups}) for train/val/test split")

    order = np.random.default_rng(seed).permutation(n_groups)
    test_keys = {groups[i] for i in order[:n_test]}
    val_keys = {groups[i] for i in order[n_test : n_test + n_val]}
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for idx, key in enumerate(group_keys):
        if key in test_keys:
            splits["test"].append(idx)
        elif key in val_keys:
            splits["val"].append(idx)
        else:
            splits["train"].append(idx)
    return splits


# --- Preprocessing ---------------------------------------------------------------


def load_image(path: Path, size: int) -> tuple[np.ndarray, tuple[int, int], str, str]:
    """Decode one image -> ``(rgb [3, size, size] uint8, (orig_w, orig_h), sha256, dhash_d4)``."""
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    with Image.open(path) as img:
        orig_size = img.size  # (width, height)
        rgb = img.convert("RGB")
        h = compute_dhash_d4(rgb)
        square = ImageOps.fit(rgb, (size, size), method=Image.Resampling.LANCZOS)
        arr = np.asarray(square, dtype=np.uint8).transpose(2, 0, 1)
    return arr, orig_size, sha, h


def load_images(
    paths: Sequence[Path], size: int, desc: str = ""
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Decode all images in threads -> ``(images, orig_sizes, sha256s, dhashes)``."""
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
        results = list(
            tqdm(
                pool.map(lambda p: load_image(p, size), paths),
                total=len(paths),
                desc=desc,
                unit="img",
            )
        )
    if not results:
        return (
            np.zeros((0, 3, size, size), dtype=np.uint8),
            np.zeros((0, 2), dtype=np.int32),
            [],
            [],
        )
    images = np.stack([r[0] for r in results])
    orig_sizes = np.asarray([r[1] for r in results], dtype=np.int32)
    shas = [r[2] for r in results]
    dhashes = [r[3] for r in results]
    return images, orig_sizes, shas, dhashes


def prepare(
    image_size: int = 64,
    *,
    val_fraction: float = 0.10,
    test_fraction: float = 0.20,
    seed: int = 0,
    force: bool = False,
) -> Path:
    """Build ``<split>.npz`` for train/val/test at one resolution (skipped if present)."""
    out = processed_dir(image_size)
    if not force and all((out / f"{split}.npz").exists() for split in SPLITS):
        return out
    src = find_image_root(raw_dir())
    paths = list_images(src)
    if not paths:
        raise FileNotFoundError(f"No histopathology images found in {src}")

    images, orig_sizes, shas, dhashes = load_images(
        paths, image_size, desc=f"histopathology {image_size}px"
    )
    splits = split_groups(
        dhashes, val_fraction=val_fraction, test_fraction=test_fraction, seed=seed
    )

    out.mkdir(parents=True, exist_ok=True)
    n_sha = len(set(shas))
    n_dhash = len(set(dhashes))
    meta: dict = {
        "source": f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}",
        "collection": COLLECTION,
        "image_size": image_size,
        "preprocessing": "RGB, center crop to square, Lanczos resize, uint8, channels first",
        "split": (
            f"split grouped by rotation/mirror-invariant dHash (val_fraction={val_fraction}, "
            f"test_fraction={test_fraction}, seed={seed}); {len(paths)} files, "
            f"{n_sha} unique SHA-256, {n_dhash} unique dHash groups"
        ),
        "total_files": len(paths),
        "unique_sha256": n_sha,
        "unique_dhash_groups": n_dhash,
        "counts": {},
    }
    rel_files = np.asarray([p.relative_to(src).as_posix() for p in paths])
    for split in SPLITS:
        idx = splits[split]
        split_images = images[idx]
        split_labels = np.zeros(len(idx), dtype=np.int64)
        split_files = rel_files[idx]
        split_sizes = orig_sizes[idx]
        np.savez(
            out / f"{split}.npz",
            images=split_images,
            labels=split_labels,
            files=split_files,
            orig_sizes=split_sizes,
        )
        meta["counts"][split] = {"total": len(idx)}
    write_json(out / "meta.json", meta)
    return out


# --- PyTorch dataset -------------------------------------------------------------


class Histopathology(Dataset):
    """A prepared split. Items are ``(image, label)`` with image ``[3, H, W]`` float in [0, 1]."""

    def __init__(self, split: str, image_size: int = 64) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        path = processed_dir(image_size) / f"{split}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Prepare the data first:\n"
                f"    uv run python -m dgm.data.histopathology --sizes {image_size}"
            )
        with np.load(path) as data:
            self.images = torch.from_numpy(data["images"])  # uint8 [N, 3, H, W]
            self.labels = torch.from_numpy(data["labels"])  # int64 [N] (zeros)
            self.files: list[str] = data["files"].tolist()
            self.orig_sizes: np.ndarray = data["orig_sizes"]  # int32 [N, 2] (w, h)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index].float().div_(255), self.labels[index]

    def as_float(self) -> torch.Tensor:
        """The whole split as one ``[N, 3, H, W]`` float tensor in [0, 1]."""
        return self.images.float().div_(255)


def describe(image_size: int) -> str:
    meta = read_json(processed_dir(image_size) / "meta.json")
    lines = [
        f"Histopathology {image_size}px -> {processed_dir(image_size)} "
        f"({meta['total_files']} files, {meta['unique_sha256']} unique SHA-256, "
        f"{meta['unique_dhash_groups']} dHash groups)"
    ]
    for split in SPLITS:
        lines.append(f"  {split:<5} {meta['counts'][split]['total']:>5} images")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download and prepare the Kaggle Histopathology collection (data-final)."
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[64], help="square image sizes to cache"
    )
    parser.add_argument(
        "--val-fraction", type=float, default=0.10, help="fraction of dHash groups for validation"
    )
    parser.add_argument(
        "--test-fraction", type=float, default=0.20, help="fraction of dHash groups for test"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the train/val/test split")
    parser.add_argument("--force", action="store_true", help="rebuild the processed arrays")
    parser.add_argument("--keep-archive", action="store_true", help="keep the downloaded zip")
    parser.add_argument(
        "--redownload", action="store_true", help="delete the raw images and download again"
    )
    args = parser.parse_args(argv)

    if args.redownload:
        shutil.rmtree(raw_dir(), ignore_errors=True)
    print(f"raw images: {download(keep_archive=args.keep_archive)}")
    for size in args.sizes:
        prepare(
            size,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
            force=args.force,
        )
        print(describe(size))


if __name__ == "__main__":
    main()
