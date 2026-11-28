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


# ---------------------------------------------------------------- v2: buildings, edge head, study
def _two_roofs(gap):
    """Two 20x20 roofs side by side, `gap` px apart (gap=0: touching)."""
    m = np.zeros((40, 60), np.uint8)
    m[10:30, 5:25] = 1
    m[10:30, 25 + gap:45 + gap] = 1
    return m


def test_object_matching_counts():
    from ml.instances import components, match
    gt = components(_two_roofs(3))
    assert gt.max() == 2
    assert match(gt, gt) == (2, 0, 0, 2, 2)
    merged = components(_two_roofs(0))  # one blob covering both roofs: IoU 0.5 or less with each
    assert match(gt, merged) == (0, 1, 2, 2, 1)


def test_watershed_splits_roofs_joined_by_a_thin_strip():
    from ml.instances import components, watershed_split
    m = _two_roofs(4)
    m[18:21, 25:29] = 1  # 3 px bridge between them
    assert components(m).max() == 1
    assert watershed_split(m, core_px=3, min_seed_px=5).max() == 2


def test_edge_split_uses_the_edge_channel():
    from ml.instances import edge_split
    m = _two_roofs(0).astype(np.float32)  # touching: no gap in the mask at all
    edge = np.zeros_like(m)
    edge[:, 24:27] = 1  # the model says there is an outline between them
    assert edge_split(m, edge, min_seed_px=5).max() == 2


def test_edge_targets_and_loss():
    from ml.losses import bce_dice_edge, edge_targets
    t = torch.from_numpy(_two_roofs(3).astype(np.int64))[None]
    edge, gaps = edge_targets(t)
    assert edge[0, 20, 5] == 1 and edge[0, 20, 15] == 0  # outline yes, roof middle no
    assert gaps[0, 20, 26] == 1 and gaps[0, 2, 2] == 0  # strip between roofs yes, open ground no
    good = torch.stack([(t[0] == 1).float() * 20 - 10, edge[0] * 20 - 10])[None]
    bad = -good
    assert bce_dice_edge(good, t) < 0.1 < bce_dice_edge(bad, t)
    t[0, :2] = IGNORE
    assert torch.isfinite(bce_dice_edge(good, t))


def test_edge_head_model_and_checkpoint(tmp_path):
    pytest.importorskip("segmentation_models_pytorch")
    from ml.models import build_model, load_model, save_checkpoint
    m = build_model("segformer", "mit_b2", 1, pretrained=False, edge_head=True).eval()
    with torch.no_grad():
        assert m(torch.zeros(1, 3, 128, 128)).shape == (1, 2, 128, 128)
    save_checkpoint(tmp_path / "x.pt", m, "segformer", "mit_b2", 1, edge_head=True)
    m2, info = load_model(tmp_path / "x.pt")
    assert info["edge_head"] and info["num_classes"] == 1


def test_predict_probs_edge_channels_and_scales():
    from ml.infer import labels_from_probs
    img = np.zeros((300, 400, 3), np.uint8)
    p = predict_probs(_Const([2.0, -2.0]), img, 1, window=256, tta=("h",), scales=(0.75, 1.0, 1.25))
    assert p.shape == (2, 300, 400)
    assert np.allclose(p[0], 1 / (1 + np.exp(-2)), atol=1e-4) and np.allclose(p[1], 1 / (1 + np.exp(2)), atol=1e-4)
    assert (labels_from_probs(p, binary=True) == 1).all()


def test_new_configs_and_all_tile_split():
    assert len(inria.tile_names("train_all")) == 145
    inria.assert_disjoint()
    e6 = configs.get("inria_e6_segformer_b4_edge_alldata")
    assert e6["encoder"] == "mit_b4" and e6["edge_head"] and e6["train_split"] == "train_all"


def test_study_variants_are_fixed_without_test_scores():
    from ml.study import plan_variants
    v = plan_variants({k: None for k in ("e1", "e2", "e3", "e5", "e6")},
                      {"e1": None, "e2": 0.76, "e3": 0.78, "e5": 0.79, "e6": 0.81})
    assert v["ens_e2_e3"][0] == ["e2", "e3"]
    assert v["ens_all_new"][0] == ["e2", "e3", "e5", "e6"]
    assert v["ms_e6"] == (["e6"], (0.75, 1.0, 1.25))


def test_bootstrap_ci_contains_point_and_detects_clear_gain():
    from ml.stats import bootstrap
    rng = np.random.default_rng(1)
    per = lambda f: [{"name": f"austin{i}", "pixels": [int(f * 900 + rng.integers(0, 50)), 100, int((1 - f) * 900)]}  # noqa: E731
                     for i in range(25)]
    study = {"task": "inria", "test": {"e1": {"per_image": per(0.70)}, "e3": {"per_image": per(0.85)}}}
    b = bootstrap(study, reps=500)
    e3 = b["variants"]["e3"]
    assert e3["ci95"][0] <= e3["score"] <= e3["ci95"][1]
    assert e3["gain_vs_e1_ci95"][0] > 0 and e3["p_no_gain_vs_e1"] == 0


def test_clean_mask_fills_holes_and_drops_specks():
    from ml.postprocess import clean_mask
    m = np.zeros((100, 100), bool)
    m[20:60, 20:60] = True
    m[38:42, 38:42] = False  # 16 px hole = 1.4 m2 at 0.3 m/px
    m[90, 90] = True  # speck
    c = clean_mask(m)
    assert c[40, 40] and not c[90, 90] and c[20, 20]


def test_regularise_snaps_a_wobbly_rectangle():
    from ml.postprocess import rasterise, regularise
    lab = np.zeros((80, 80), np.int32)
    lab[20:60, 10:70] = 1
    lab[20, 30:33] = 0  # pixel wobble on one wall
    polys = regularise(lab)
    p = polys[1]
    assert len(p.exterior.coords) == 5  # a rectangle
    back = rasterise(polys, lab.shape)
    inter = ((back > 0) & (lab > 0)).sum() / ((back > 0) | (lab > 0)).sum()
    assert inter > 0.95


def test_preprocess_auto_levels_undoes_haze():
    from ml.preprocess import auto_levels, degrade
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    hazy = degrade(img, "haze")
    assert hazy.std() < img.std() * 0.7
    fixed = auto_levels(hazy)
    assert fixed.std() > hazy.std() * 1.4
    for c in ("clean", "dark", "blur"):
        assert degrade(img, c).shape == img.shape
