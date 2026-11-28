"""Unit tests for the ml package: run with  python -m pytest tests/test_ml.py -q"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import configs, tasks  # noqa: E402
from ml.data import inria, uavid  # noqa: E402
from ml.data.augment import affine_crop, augment  # noqa: E402
from ml.data.common import IGNORE  # noqa: E402
from ml.data.dataset import CropDataset  # noqa: E402
from ml.infer import predict_probs, window_starts  # noqa: E402
from ml.losses import bce_dice, ce_dice  # noqa: E402
from ml.metrics import BinaryStats, ConfusionMatrix  # noqa: E402


# ---------------------------------------------------------------- splits
def test_inria_splits_disjoint_and_sized():
    inria.assert_disjoint()
    assert len(inria.tile_names("test")) == 25
    assert len(inria.tile_names("val")) == 10
    assert len(inria.tile_names("train_old")) == 30
    assert len(inria.tile_names("train_extended")) == 70


def test_inria_test_tiles_unseen_by_old_model():
    # the hackathon model used tiles 1-8 of each city (prepare_inria --tiles-per-city 8)
    old = {f"{c}{i}" for c in inria.CITIES for i in range(1, 9)}
    assert not old & set(inria.tile_names("test"))


def test_uavid_splits_match_official_counts():
    uavid.assert_disjoint()
    assert len(uavid.frame_names("train")) == 200
    assert len(uavid.frame_names("val")) == 70
    assert len(uavid.frame_names("test")) == 150
    assert len(uavid.frame_names("train", 2)) == 100
    seq = {uavid.sequence_of(n) for n in uavid.frame_names("test")}
    assert not seq & {uavid.sequence_of(n) for n in uavid.frame_names("train")}


def test_every_experiment_config_is_complete():
    need = {"task", "arch", "encoder", "num_classes", "iters", "batch", "lr", "aug", "loss"}
    for name in configs.EXPERIMENTS:
        assert need <= set(configs.get(name)), name


# ---------------------------------------------------------------- metrics
def test_binary_stats_matches_hand_count():
    prob = np.array([0.9, 0.8, 0.2, 0.6, 0.1, 0.4])
    tgt = np.array([1, 1, 1, 0, 0, IGNORE])
    s = BinaryStats()
    s.update(prob, tgt)
    tp, fp, fn, tn = s.counts(0.5)
    assert (tp, fp, fn, tn) == (2, 1, 1, 1)
    sc = s.scores(0.5)
    assert sc["iou"] == pytest.approx(2 / 4)
    assert sc["precision"] == pytest.approx(2 / 3)
    assert sc["recall"] == pytest.approx(2 / 3)


def test_binary_best_threshold_finds_separating_cut():
    s = BinaryStats()
    s.update(np.array([0.3, 0.35, 0.1, 0.05]), np.array([1, 1, 0, 0]))
    t = s.best_threshold()
    assert 0.1 < t <= 0.3 and s.scores(t)["iou"] == 1.0


def test_confusion_matrix_iou():
    cm = ConfusionMatrix(3)
    cm.update(np.array([0, 1, 1, 2, 2]), np.array([0, 1, 2, 2, IGNORE]))
    iou = cm.per_class_iou()
    assert iou[0] == 1.0 and iou[1] == pytest.approx(0.5) and iou[2] == pytest.approx(0.5)
    assert cm.miou() == pytest.approx(2 / 3)


# ---------------------------------------------------------------- losses
def test_losses_ignore_and_perfect_prediction():
    t = torch.tensor([[[1, 0], [IGNORE, 1]]])
    good = torch.tensor([[[[20.0, -20.0], [0.0, 20.0]]]])
    bad = -good
    assert bce_dice(good, t) < 0.01 < bce_dice(bad, t)
    t3 = torch.tensor([[[0, 1], [2, IGNORE]]])
    logits = torch.full((1, 3, 2, 2), -20.0)
    for (y, x), c in {(0, 0): 0, (0, 1): 1, (1, 0): 2}.items():
        logits[0, c, y, x] = 20.0
    assert ce_dice(logits, t3) < 0.01


# ---------------------------------------------------------------- augmentation / dataset
def test_affine_crop_identity_and_border_ignored():
    img = np.random.default_rng(0).integers(0, 255, (100, 120, 3), dtype=np.uint8)
    m = (img[:, :, 0] > 128).astype(np.uint8)
    ci, cm = affine_crop(img, m, 40, center=(60, 50))
    assert np.array_equal(ci, img[30:70, 40:80]) and np.array_equal(cm, m[30:70, 40:80])
    _, cm2 = affine_crop(img, m, 40, center=(0, 0))
    assert (cm2[:15, :15] == IGNORE).all()


def test_augment_keeps_labels_valid():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    m = rng.integers(0, 8, (300, 300), dtype=np.uint8)
    a_img, a_m = augment(img, m, 128, (150, 150), rng, configs.UAVID_BASE["aug"])
    assert a_img.shape == (128, 128, 3) and a_img.dtype == np.uint8
    assert set(np.unique(a_m)) <= set(range(8)) | {IGNORE}


def test_dataset_is_deterministic_and_centres_rare_class():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 255, (400, 400, 3), dtype=np.uint8)
    m = np.zeros((400, 400), np.uint8)
    m[390:, 390:] = 1  # a tiny rare object in one corner
    ds = CropDataset([img], [m], 2, 64, 20, {"scale": (1, 1)}, center_p=1.0, center_weights=[0, 1], seed=3)
    x1, y1 = ds[5]
    x2, y2 = ds[5]
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert all((ds[i][1] == 1).any() for i in range(10))  # every crop shows the rare object


# ---------------------------------------------------------------- inference
def test_windows_cover_every_pixel():
    for size in (300, 512, 513, 1080, 5000):
        starts = window_starts(size, 512, 256)
        covered = np.zeros(max(size, 512), bool)
        for s in starts:
            covered[s:s + 512] = True
        assert covered[:size].all()


class _Const(torch.nn.Module):
    """Predicts a fixed logit per class everywhere, so stitching can be checked exactly."""
    def __init__(self, logits):
        super().__init__()
        self.l = torch.tensor(logits, dtype=torch.float32)

    def forward(self, x):
        return self.l.view(1, -1, 1, 1).expand(x.shape[0], -1, x.shape[2], x.shape[3]).clone()


def test_predict_probs_shape_and_values():
    img = np.zeros((700, 900, 3), np.uint8)
    p = predict_probs(_Const([0.0]), img, 1, window=256, overlap=128, tta=("h", "v"))
    assert p.shape == (1, 700, 900) and np.allclose(p, 0.5, atol=1e-5)
    p8 = predict_probs(_Const([0, 5, 0, 0, 0, 0, 0, 0]), img[:200, :300], 8, window=256)
    assert p8.shape == (8, 200, 300) and (p8.argmax(0) == 1).all()


@pytest.mark.parametrize("arch,enc", [("unet", "resnet34"), ("segformer", "mit_b2")])
def test_models_output_full_resolution(arch, enc):
    pytest.importorskip("segmentation_models_pytorch")
    from ml.models import build_model
    m = build_model(arch, enc, 8, pretrained=False).eval()
    with torch.no_grad():
        y = m(torch.zeros(1, 3, 128, 128))
    assert y.shape == (1, 8, 128, 128)


def test_old_checkpoints_load_if_present():
    from ml.models import load_model
    base = Path(__file__).resolve().parent.parent / "models" / "baseline"
    if not (base / "inria_unet.pt").exists():
        pytest.skip("baseline weights not copied in")
    m, info = load_model(base / "inria_unet.pt")
    assert info["num_classes"] == 1
    m8, info8 = load_model(base / "uavid_unet.pt")
    assert info8["num_classes"] == 8


def test_group_names():
    assert tasks.group_of("inria", "tyrol-w12") == "tyrol-w"
    assert tasks.group_of("uavid", "seq21_000300") == "seq21"
