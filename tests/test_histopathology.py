import numpy as np
import pytest
import torch
from PIL import Image

from dgm.data import histopathology
from dgm.data.download import extract_zip
from dgm.data.histopathology import (
    Histopathology,
    find_image_root,
    is_histopathology_member,
    load_image,
    prepare,
    split_groups,
)
from dgm.data.synthetic import make_fake_histopathology, make_fake_histopathology_zip
from dgm.training.runs import read_json


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("data/Histopathology/image_0.png", True),
        ("data/Histopathology/image_0 (2).jpg", True),
        ("data/Non-scientific/foo.png", False),
        ("data/Macroscopy/bar.jpeg", False),
        ("__MACOSX/data/Histopathology/._image_0.png", False),
        ("data/Histopathology/", False),
        ("data/Histopathology/readme.txt", False),
    ],
)
def test_is_histopathology_member(name, expected):
    assert is_histopathology_member(name) is expected


def test_extract_keeps_only_histopathology_collection(tmp_path):
    archive = make_fake_histopathology_zip(tmp_path / "data-final.zip", count=10)
    dest = tmp_path / "extracted"
    extract_zip(archive, dest, keep=is_histopathology_member)
    root = find_image_root(dest)
    assert root.name == "Histopathology"
    assert len(histopathology.list_images(root)) == 10
    assert not (dest / "data" / "Non-scientific").exists()
    assert not (dest / "data" / "Macroscopy").exists()


def test_split_groups_keeps_duplicates_together_and_is_deterministic():
    keys = [f"g{i // 2}" for i in range(40)]  # 20 groups x 2 images each
    splits = split_groups(keys, val_fraction=0.15, test_fraction=0.25, seed=0)
    all_idx = sorted(splits["train"] + splits["val"] + splits["test"])
    assert all_idx == list(range(40))
    group_sets = {name: {keys[i] for i in idx} for name, idx in splits.items()}
    assert not (group_sets["train"] & group_sets["val"])
    assert not (group_sets["train"] & group_sets["test"])
    assert not (group_sets["val"] & group_sets["test"])
    assert len(group_sets["test"]) == round(20 * 0.25)
    assert len(group_sets["val"]) == round(20 * 0.15)
    assert split_groups(keys, val_fraction=0.15, test_fraction=0.25, seed=0) == splits


def test_prepare_and_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("DGM_DATA_DIR", str(tmp_path))
    make_fake_histopathology(histopathology.raw_dir(), count=40)
    out = prepare(32, val_fraction=0.15, test_fraction=0.20, seed=0)

    meta = read_json(out / "meta.json")
    assert meta["total_files"] == 40
    assert meta["unique_sha256"] == 39  # image 0 and image 1 are identical
    assert meta["unique_dhash_groups"] == 39
    total = sum(meta["counts"][s]["total"] for s in histopathology.SPLITS)
    assert total == 40

    # Duplicate pair (image_0.png and image_0 (2).png) must sit in the exact same split.
    dup_splits = []
    for split in histopathology.SPLITS:
        with np.load(out / f"{split}.npz") as data:
            assert data["images"].dtype == np.uint8 and data["images"].shape[1:] == (3, 32, 32)
            assert data["orig_sizes"].shape == (len(data["images"]), 2)
            assert set(data["labels"].tolist()) <= {0}
            files = set(data["files"].tolist())
            if "image_0.png" in files or "image_0 (2).png" in files:
                assert {"image_0.png", "image_0 (2).png"} <= files
                dup_splits.append(split)
    assert len(dup_splits) == 1

    dataset = Histopathology("val", image_size=32)
    image, label = dataset[0]
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    assert image.min() >= 0.0 and image.max() <= 1.0
    assert label.item() == 0
    assert dataset.as_float().shape == (len(dataset), 3, 32, 32)
    assert "Histopathology 32px" in histopathology.describe(32)


def test_dataset_explains_missing_data(tmp_path, monkeypatch):
    monkeypatch.setenv("DGM_DATA_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"dgm\.data\.histopathology"):
        Histopathology("train", image_size=64)
    with pytest.raises(FileNotFoundError, match=r"dgm\.data\.histopathology"):
        prepare(64)


def test_dhash_d4_is_the_same_for_rotated_and_mirrored_copies():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (40, 56, 3), dtype=np.uint8))
    other = Image.fromarray(rng.integers(0, 256, (40, 56, 3), dtype=np.uint8))
    key = histopathology.compute_dhash_d4(img)
    for op in histopathology._D4[1:]:
        assert histopathology.compute_dhash_d4(img.transpose(op)) == key
    assert histopathology.compute_dhash_d4(other) != key
    assert len(key) == 16


def test_images_in_sub_folders_are_found(tmp_path):
    for sub, name in (("a", "x.png"), ("b", "y.png"), ("b/c", "z.jpg")):
        folder = tmp_path / "data" / "Histopathology" / sub
        folder.mkdir(parents=True)
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(folder / name)
    (tmp_path / "data" / "Macroscopy").mkdir()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(
        tmp_path / "data" / "Macroscopy" / "m.png"
    )
    root = find_image_root(tmp_path)
    assert root.name == "Histopathology"
    found = histopathology.list_images(root)
    assert found == sorted(found)  # deterministic order
    assert sorted(p.name for p in found) == ["x.png", "y.png", "z.jpg"]


def test_load_image_crops_non_square_rgb(tmp_path):
    path = tmp_path / "rect.png"
    Image.fromarray(np.zeros((70, 120, 3), dtype=np.uint8)).save(path)
    arr, orig_size, sha, h = load_image(path, 24)
    assert arr.shape == (3, 24, 24) and arr.dtype == np.uint8
    assert orig_size == (120, 70)
    assert len(sha) == 64 and len(h) == 16
