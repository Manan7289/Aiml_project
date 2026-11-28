"""UAVid 2020: oblique 4K drone video frames of street scenes, 8 classes.

The official splits are by video sequence (10 labelled frames per sequence), so frames
from one flight never appear in two splits. The mirror used here includes the test
labels, so the test split is the official one:

    train  20 sequences, 200 frames   (the old model used every second frame: 100)
    val     7 sequences,  70 frames   (the old model picked its best epoch on these)
    test   15 sequences, 150 frames   (never seen by the old model or the new ones)

Frames are halved to 1920x1080 before use, as the old pipeline did, so a 512 px window
still shows whole buildings and roads. Scores are computed at that resolution.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .common import IGNORE

REPO_ID = "dronefreak/UAVid-2020"
CLASSES = ["Clutter", "Building", "Road", "Static Car", "Tree", "Vegetation", "Human", "Moving Car"]
PALETTE = np.array([[0, 0, 0], [128, 0, 0], [128, 64, 128], [192, 0, 192],
                    [0, 128, 0], [128, 128, 0], [64, 64, 0], [64, 0, 128]], dtype=np.uint8)
DOWNSCALE = 2

SEQUENCES = {
    "train": list(range(1, 16)) + list(range(31, 36)),
    "val": list(range(16, 21)) + [36, 37],
    "test": list(range(21, 31)) + list(range(38, 43)),
}


def frame_names(split: str, stride: int = 1) -> list:
    """seqN_000000 .. seqN_000900 for every sequence of the split; stride 2 = every second frame."""
    return [f"seq{s}_{k * 100:06d}" for s in SEQUENCES[split] for k in range(0, 10, stride)]


def sequence_of(name: str) -> str:
    return name.split("_")[0]


def download(split: str, names, root, workers: int = 8) -> None:
    from huggingface_hub import snapshot_download
    want = [f"{k}/{split}/{n}.png" for n in names for k in ("images", "masks")]
    missing = [w for w in want if not (Path(root) / w).exists()]
    if missing:
        snapshot_download(REPO_ID, repo_type="dataset", local_dir=str(root),
                          allow_patterns=missing, max_workers=workers)


def load_frame(root, split: str, name: str, downscale: int = DOWNSCALE):
    """-> (HxWx3 uint8 RGB, HxW uint8 labels 0-7, IGNORE elsewhere), both downscaled."""
    img = np.array(Image.open(Path(root) / "images" / split / f"{name}.png").convert("RGB"))
    m = np.array(Image.open(Path(root) / "masks" / split / f"{name}.png"))
    if m.ndim == 3:
        m = m[:, :, 0]
    m = np.where(m > 7, IGNORE, m).astype(np.uint8)
    if downscale > 1:
        h, w = img.shape[0] // downscale, img.shape[1] // downscale
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return img, m


def colourise(labels: np.ndarray) -> np.ndarray:
    out = PALETTE[np.clip(labels, 0, len(CLASSES) - 1)]
    out[labels == IGNORE] = 255
    return out


def assert_disjoint() -> None:
    s = {k: set(v) for k, v in SEQUENCES.items()}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
