"""E0: the classical machine-learning baseline, a RandomForest pixel classifier.

This is the approach the hackathon prototype started from (legacy/backend/model.py):
each pixel is described by hand-made features (its colour in RGB and HSV, a local
texture measure, and blurred colour around it for context) and a RandomForest decides
its class from those numbers alone. It shows what deep learning adds: the CNN learns
its own features over a 512 px view instead of looking at a few numbers per pixel.

Trained on a balanced sample of pixels from the training images; scored on every 4th
pixel (every 2nd for UAVid) of the full test images, which estimates the same IoU
with far less compute.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from . import tasks
from .data.common import IGNORE
from .metrics import BinaryStats, ConfusionMatrix
from .evaluate import _r, summarise_binary, summarise_multi
from .data import uavid

FEATURE_NAMES = ["R", "G", "B", "H", "S", "V", "texture",
                 "R_blur3", "G_blur3", "B_blur3", "R_blur9", "G_blur9", "B_blur9", "texture_blur9"]


def pixel_features(img):
    """RGB + HSV + local texture, as in legacy/backend/model.py::pixel_features, plus
    the same colours blurred over ~1 m and ~3 m so each pixel knows a little about its
    surroundings. Returns HxWxF float32."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    tex = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)), (5, 5), 0)
    f = img.astype(np.float32)
    b3 = cv2.GaussianBlur(f, (0, 0), 3)
    b9 = cv2.GaussianBlur(f, (0, 0), 9)
    t9 = cv2.GaussianBlur(tex, (0, 0), 9)
    return np.dstack([f, hsv.astype(np.float32), tex, b3, b9, t9]).astype(np.float32)


def sample_pixels(imgs, masks, num_labels, per_image, rng):
    X, y = [], []
    for img, m in zip(imgs, masks):
        feats = pixel_features(img).reshape(-1, len(FEATURE_NAMES))
        flat = m.ravel()
        # balanced: equal share per label present, so rare classes are learned at all
        present = [c for c in range(num_labels) if (flat == c).any()]
        for c in present:
            idx = np.flatnonzero(flat == c)
            take = rng.choice(idx, min(len(idx), per_image // len(present)), replace=False)
            X.append(feats[take])
            y.append(np.full(len(take), c, np.uint8))
    return np.concatenate(X), np.concatenate(y)


def score(clf, task, names, root, split, nc, stride, log=print):
    total = BinaryStats() if nc == 1 else ConfusionMatrix(nc)
    groups = {}
    for i, n in enumerate(names):
        img, m = tasks.load(task, split, n, root)
        feats = pixel_features(img)[::stride, ::stride].reshape(-1, len(FEATURE_NAMES))
        truth = m[::stride, ::stride].ravel()
        keep = truth != IGNORE
        g = tasks.group_of(task, n)
        st = groups.setdefault(g, BinaryStats() if nc == 1 else ConfusionMatrix(nc))
        if nc == 1:
            p = clf.predict_proba(feats[keep])[:, 1]
            total.update(p, truth[keep])
            st.update(p, truth[keep])
        else:
            p = clf.predict(feats[keep])
            total.update(p, truth[keep])
            st.update(p, truth[keep])
        if i % 5 == 0:
            log(f"    {split} {i + 1}/{len(names)}")
    return total, groups


def run(task, root, out_json, per_image=None, seed=0, log=print):
    rng = np.random.default_rng(seed)
    nc = 1 if task == "inria" else 8
    num_labels = 2 if nc == 1 else 8
    per_image = per_image or (6000 if task == "inria" else 3000)
    stride = 4 if task == "inria" else 2
    cfg = {"train_split": "train_extended", "train_stride": 1}

    t0 = time.time()
    names = tasks.split_names(task, "train", cfg)
    tasks.download(task, "train", names, root)
    X, y = [], []
    for n in names:  # one image at a time keeps memory low
        img, m = tasks.load(task, "train", n, root)
        xi, yi = sample_pixels([img], [m], num_labels, per_image, rng)
        X.append(xi)
        y.append(yi)
    X, y = np.concatenate(X), np.concatenate(y)
    log(f"  {len(y)} training pixels from {len(names)} images")
    clf = RandomForestClassifier(n_estimators=100, max_depth=18, min_samples_leaf=5,
                                 n_jobs=-1, random_state=seed, class_weight="balanced")
    clf.fit(X, y)
    fit_min = (time.time() - t0) / 60

    val_names, test_names = tasks.split_names(task, "val"), tasks.split_names(task, "test")
    tasks.download(task, "val", val_names, root)
    tasks.download(task, "test", test_names, root)
    res = {"name": f"{task}_e0_random_forest", "task": task, "model": "RandomForest(100 trees, depth 18)",
           "features": FEATURE_NAMES, "train_pixels": int(len(y)), "fit_minutes": round(fit_min, 1),
           "feature_importance": {f: round(float(v), 4) for f, v in zip(FEATURE_NAMES, clf.feature_importances_)},
           "eval_pixel_stride": stride}
    log("  val")
    v, _ = score(clf, task, val_names, root, "val", nc, stride * 2, log)
    log("  test")
    s, g = score(clf, task, test_names, root, "test", nc, stride, log)
    if nc == 1:
        thr = v.best_threshold("iou")
        res["val"] = {"plain@0.5": _r(v.scores(0.5)), "best_threshold_plain": thr}
        res["test"] = {"plain@0.5": summarise_binary(s, g, 0.5), "plain@val_threshold": summarise_binary(s, g, thr)}
    else:
        res["val"] = {"plain": {"miou": round(v.miou(), 4)}}
        res["test"] = {"plain": summarise_multi(s, g, uavid.CLASSES)}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
