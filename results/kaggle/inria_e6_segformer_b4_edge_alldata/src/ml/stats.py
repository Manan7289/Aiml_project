"""Bootstrap confidence intervals for the test scores (v2, item 6).

Test scores come from a sample: 25 Inria tiles, 150 UAVid frames from 15 flights. To
show that a gain is not luck, the test set is resampled with replacement many times and
the score (and the gain over a reference model) recomputed each time; the middle 95% of
those values is the 95% confidence interval. The resampling is PAIRED: both models are
scored on the same resampled set, as they were on the real one.

Resampling unit: a whole Inria tile, and a whole UAVid flight (frames of one flight look
alike, so resampling frames would overstate certainty).

    python -m ml.stats results/kaggle/study_inria/out/study_inria.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from .data import uavid

REPS = 5000
SEED = 0


def _units(task, per_image):
    names = [r["name"] for r in per_image]
    if task == "inria":
        keys = names
    else:
        keys = [uavid.sequence_of(n) for n in names]
    order = sorted(set(keys))
    return np.array([order.index(k) for k in keys]), len(order)


def _unit_sums(task, per_image, unit_idx, n_units):
    """Sum each image's counts into its unit: (n_units, ...) array."""
    if task == "inria":
        x = np.array([r["pixels"] for r in per_image], dtype=np.float64)  # tp, fp, fn
    else:
        x = np.array([r["confusion"] for r in per_image], dtype=np.float64)
    out = np.zeros((n_units,) + x.shape[1:])
    np.add.at(out, unit_idx, x)
    return out


def _metric(task, s):
    """s: summed counts over the resample, with a leading batch axis."""
    if task == "inria":
        tp, fp, fn = s[..., 0], s[..., 1], s[..., 2]
        return tp / np.maximum(tp + fp + fn, 1)
    d = np.diagonal(s, axis1=-2, axis2=-1)
    union = s.sum(-2) + s.sum(-1) - d
    iou = np.where(union > 0, d / np.maximum(union, 1), np.nan)
    return np.nanmean(iou, axis=-1)


def bootstrap(study, references=("e1", "e3"), reps=REPS, seed=SEED):
    task = study["task"]
    variants = list(study["test"])
    unit_idx, n_units = _units(task, study["test"][variants[0]]["per_image"])
    sums = {v: _unit_sums(task, study["test"][v]["per_image"], unit_idx, n_units) for v in variants}
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_units, size=(reps, n_units))  # the same resamples for every variant
    counts = np.stack([np.bincount(d, minlength=n_units) for d in draw])  # (reps, n_units)
    boot = {v: _metric(task, np.tensordot(counts, sums[v], axes=(1, 0))) for v in variants}
    point = {v: float(_metric(task, sums[v].sum(0))) for v in variants}
    out = {"task": task, "unit": "tile" if task == "inria" else "flight", "n_units": n_units, "reps": reps,
           "metric": "IoU" if task == "inria" else "mIoU", "variants": {}}
    for v in variants:
        row = {"score": round(point[v], 4), "ci95": [round(float(x), 4) for x in np.percentile(boot[v], [2.5, 97.5])]}
        for ref in references:
            if ref in boot and ref != v:
                d = boot[v] - boot[ref]
                row[f"gain_vs_{ref}"] = round(point[v] - point[ref], 4)
                row[f"gain_vs_{ref}_ci95"] = [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
                row[f"p_no_gain_vs_{ref}"] = round(float((d <= 0).mean()), 4)  # share of resamples with no gain
        out["variants"][v] = row
    return out


def main():
    for f in sys.argv[1:]:
        study = json.loads(Path(f).read_text(encoding="utf-8"))
        res = bootstrap(study)
        dest = Path(f).with_name(Path(f).stem + "_bootstrap.json")
        dest.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
