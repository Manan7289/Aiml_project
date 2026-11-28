"""Every experiment in the study, in one place. A run is fully described by its entry here
plus the seed, so the report's numbers can be traced back to exact settings.

E0  classical ML baseline (RandomForest on pixel colour + texture)     -> ml/classical.py
E1  the hackathon checkpoints, re-scored on the new test sets          -> models/baseline/
E2a new training pipeline, SAME data as the old model (isolates the pipeline)
E2  new training pipeline + more training data
E3  transformer encoder (SegFormer MiT-B2) on the E2 pipeline
E4  best of the above + test-time augmentation + threshold tuned on val (evaluation only)

v2 (after the v1.0 submission):
E5  E3 + an edge head: a second output for roof outlines, and gaps between roofs weigh
    more in the loss, so touching buildings come out separate (building-level scores)
E6  E5 with the larger SegFormer MiT-B4 encoder and, for Inria, every remaining labelled
    tile (22-36 too); 6,000 steps (GPU time). uavid_e6 is defined but was not run
E7  evaluation only (ml/study.py): ensembles, multi-scale inference, building-level
    scores and bootstrap confidence intervals over test tiles / flights
"""

INRIA_BASE = dict(
    task="inria", num_classes=1, classes=["background", "building"],
    window=512, batch=16, iters=8000, eval_every=1000,
    lr=3e-4, enc_lr_mult=0.25, weight_decay=1e-4, warmup=400, min_lr_ratio=0.01,
    ema=0.998, amp=True, clip=1.0, workers=4, seed=42,
    loss="bce_dice", class_weights=None,
    train_split="train_extended",
    # nadir imagery: any rotation and both flips are physically valid views
    aug=dict(scale=(0.7, 1.4), rot=180, hflip=True, vflip=True, color=0.3, gray=0.1, degrade=0.3, noise=0.1),
    center_p=0.5, center_weights=[0.0, 1.0],  # half the crops centred on a building pixel
    tta=("h", "v", "hv"),
    max_minutes=600,
)

UAVID_BASE = dict(
    task="uavid", num_classes=8,
    classes=["Clutter", "Building", "Road", "Static Car", "Tree", "Vegetation", "Human", "Moving Car"],
    window=512, batch=16, iters=6000, eval_every=1000,
    lr=3e-4, enc_lr_mult=0.25, weight_decay=1e-4, warmup=400, min_lr_ratio=0.01,
    ema=0.998, amp=True, clip=1.0, workers=4, seed=42,
    loss="ce_dice",
    # inverse square-root pixel frequency, as the old run used, so people and cars are not ignored
    class_weights="inv_sqrt_freq",
    train_stride=1,
    # oblique views: sky-to-ground direction matters, so no vertical flip and only small tilts
    aug=dict(scale=(0.75, 1.5), rot=10, hflip=True, vflip=False, color=0.3, gray=0.05, degrade=0.2, noise=0.1),
    center_p=0.5, center_weights=[1, 1, 1, 3, 1, 1, 5, 3],  # people 5x, cars 3x as often
    tta=("h",),
    max_minutes=600,
)

SEGFORMER = dict(arch="segformer", encoder="mit_b2", batch=8, iters=10000, lr=2e-4, enc_lr_mult=0.3, weight_decay=1e-2)
UNET_R34 = dict(arch="unet", encoder="resnet34")
EDGE = dict(edge_head=True, loss="bce_dice_edge", gap_weight=5.0)
# B4 has 64M parameters; batch 8 at 512 px fits a 16 GB T4 with mixed precision
SEGFORMER_B4 = dict(SEGFORMER, encoder="mit_b4", iters=16000, warmup=800)

EXPERIMENTS = {
    "inria_e2a_unet_r34_samedata": {**INRIA_BASE, **UNET_R34, "train_split": "train_old"},
    "inria_e2_unet_r34": {**INRIA_BASE, **UNET_R34},
    "inria_e3_segformer_b2": {**INRIA_BASE, **SEGFORMER},
    "uavid_e2a_unet_r34_samedata": {**UAVID_BASE, **UNET_R34, "train_stride": 2},
    "uavid_e2_unet_r34": {**UAVID_BASE, **UNET_R34},
    "uavid_e3_segformer_b2": {**UAVID_BASE, **SEGFORMER},
    "inria_e5_segformer_b2_edge": {**INRIA_BASE, **SEGFORMER, **EDGE},
    "inria_e6_segformer_b4_edge_alldata": {**INRIA_BASE, **SEGFORMER_B4, **EDGE, "train_split": "train_all",
                                            "mmap": True, "iters": 10000, "warmup": 400,
                                            "max_minutes": 600},  # same step count as E5 (v1 run: 6000)
    "uavid_e6_segformer_b4": {**UAVID_BASE, **SEGFORMER_B4, "max_minutes": 600},
}

# the hackathon checkpoints (E1). The colour-biased one is, judging by its name and the
# note in legacy/backend/ml/train_inria.py, the run from before the colour-invariance
# augmentation was added (unconfirmed; no metrics file was kept for it).
BASELINES = {
    "inria_e1_hackathon_unet_r34": dict(task="inria", file="inria_unet.pt", tta=INRIA_BASE["tta"]),
    "inria_e1b_hackathon_colourbiased": dict(task="inria", file="inria_unet_colourbiased.pt", tta=INRIA_BASE["tta"]),
    "uavid_e1_hackathon_unet_r34": dict(task="uavid", file="uavid_unet.pt", tta=UAVID_BASE["tta"]),
}


def get(name: str) -> dict:
    cfg = dict(EXPERIMENTS[name])
    cfg["name"] = name
    return cfg
