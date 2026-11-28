"""Inria Aerial Image Labeling: 5000x5000 px tiles at 0.3 m/px, binary building masks.

Splits are by whole tile, so no part of a test tile is ever seen in training.

    val   tiles 1-2 of each city      (the old model also validated on these)
    train tiles 3-8                   (exactly the old model's training tiles: "old")
          + tiles 14-21               ("extended": more data, same cities)
          + tiles 22-36               ("all": v2, every remaining labelled tile)
    test  tiles 9-13                  (never seen by the old model or the new ones)

Only the 180 public training tiles have labels; the official test tiles do not.
"""
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ID = "blanchon/INRIA-Aerial-Image-Labeling"
CITIES = ["austin", "chicago", "kitsap", "tyrol-w", "vienna"]
GSD_M = 0.3

TILE_IDS = {
    "val": list(range(1, 3)),
    "test": list(range(9, 14)),
    "train_old": list(range(3, 9)),
    "train_extended": list(range(3, 9)) + list(range(14, 22)),
    "train_all": list(range(3, 9)) + list(range(14, 37)),  # v2 (E6): every labelled tile not in val/test
}


def tile_names(split: str) -> list:
    """split: val | test | train_old | train_extended"""
    return [f"{c}{i}" for c in CITIES for i in TILE_IDS[split]]


def city_of(name: str) -> str:
    return name.rstrip("0123456789")


def _paths(root: Path, name: str):
    base = Path(root) / "data" / "train"
    return base / "images" / f"{name}.tif", base / "gt" / f"{name}.tif"


def download(names, root, workers: int = 8) -> None:
    from huggingface_hub import snapshot_download
    want = [f"data/train/{k}/{n}.tif" for n in names for k in ("images", "gt")]
    missing = [w for w in want if not (Path(root) / w).exists()]
    if missing:
        snapshot_download(REPO_ID, repo_type="dataset", local_dir=str(root),
                          allow_patterns=missing, max_workers=workers)


def load_tile(root, name: str):
    """-> (HxWx3 uint8 RGB, HxW uint8 mask with 1 = building)"""
    img_p, gt_p = _paths(root, name)
    img = np.array(Image.open(img_p).convert("RGB"))
    gt = (np.array(Image.open(gt_p).convert("L")) > 127).astype(np.uint8)
    return img, gt


def assert_disjoint() -> None:
    """No tile may be in two of train / val / test."""
    val, test = set(tile_names("val")), set(tile_names("test"))
    for tr in ("train_old", "train_extended", "train_all"):
        t = set(tile_names(tr))
        assert not (t & val) and not (t & test), tr
    assert not (val & test)
