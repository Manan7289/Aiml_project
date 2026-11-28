"""From a building mask to individual buildings, and building-level scores.

Pixel IoU says how much roof area is right, not how many buildings were found: two row
houses merged into one blob still score well. Land records count buildings, so the
study also scores them one by one.

Ways to split the predicted mask into buildings (all return an int32 label map, 0 = none):
    cc         connected components of the thresholded mask (what v1 did)
    watershed  seeds are the parts of each blob more than `core_px` from its outline, so
               two roofs joined by a thin strip split along the strip; no training needed
    edge       seeds are building pixels the model's edge channel says are NOT on an
               outline or in a gap between roofs (models trained with an edge head, E5/E6)

Matching: a predicted building and a true building match when their IoU > 0.5. At that
level each pair is unique, so precision / recall / F1 follow directly (the SpaceNet rule).
"""
import cv2
import numpy as np


def _relabel_small(lab, min_px):
    """Drop labels smaller than min_px and renumber 1..N."""
    if lab.max() == 0:
        return lab
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    remap = np.zeros(len(sizes), dtype=np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1, dtype=np.int32)
    return remap[lab]


def components(mask, min_px=1):
    _, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    return _relabel_small(lab.astype(np.int32), min_px)


def _grow(seeds, mask, elevation):
    """Grow seed labels over `mask` (marker watershed); blobs without a seed keep their own label."""
    from skimage.segmentation import watershed
    lab = watershed(elevation, seeds, mask=mask.astype(bool)).astype(np.int32)
    rest = components(mask.astype(bool) & (lab == 0))
    if rest.max():
        lab[rest > 0] = rest[rest > 0] + lab.max()
    return lab


def watershed_split(mask, core_px=4, min_seed_px=20, min_px=1):
    mask = mask.astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    seeds = components(dist > core_px, min_seed_px)
    return _relabel_small(_grow(seeds, mask, -dist), min_px)


def edge_split(prob_building, prob_edge, threshold=0.5, edge_threshold=0.5, min_seed_px=20, min_px=1):
    mask = prob_building >= threshold
    seeds = components(mask & (prob_edge < edge_threshold), min_seed_px)
    return _relabel_small(_grow(seeds, mask, prob_edge.astype(np.float32)), min_px)


def split(method, prob, threshold=0.5, min_px=1):
    """prob: (C,H,W) model output; channel 1, if present, is the edge channel."""
    mask = prob[0] >= threshold
    if method == "cc":
        return components(mask, min_px)
    if method == "watershed":
        return watershed_split(mask, min_px=min_px)
    if method == "edge":
        if prob.shape[0] < 2:
            raise ValueError("edge split needs a model with an edge head")
        return edge_split(prob[0], prob[1], threshold, min_px=min_px)
    raise ValueError(method)


def match(gt_lab, pred_lab, iou_thr=0.5):
    """-> (tp, fp, fn, n_gt, n_pred). Labels are int maps with 0 = background."""
    n_gt, n_pred = int(gt_lab.max()), int(pred_lab.max())
    if n_gt == 0 or n_pred == 0:
        return 0, n_pred, n_gt, n_gt, n_pred
    both = (gt_lab > 0) & (pred_lab > 0)
    pair = gt_lab[both].astype(np.int64) * (n_pred + 1) + pred_lab[both]
    keys, inter = np.unique(pair, return_counts=True)
    g, p = keys // (n_pred + 1), keys % (n_pred + 1)
    area_g = np.bincount(gt_lab.ravel(), minlength=n_gt + 1)
    area_p = np.bincount(pred_lab.ravel(), minlength=n_pred + 1)
    iou = inter / (area_g[g] + area_p[p] - inter)
    ok = iou > iou_thr  # IoU > 0.5 pairs are one-to-one, so no assignment step is needed
    tp = int(ok.sum())
    return tp, n_pred - tp, n_gt - tp, n_gt, n_pred


class ObjectStats:
    """Accumulates building-level counts over images."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.n_gt = self.n_pred = 0
        self.abs_count_err = 0

    def update(self, gt_lab, pred_lab):
        tp, fp, fn, n_gt, n_pred = match(gt_lab, pred_lab)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.n_gt += n_gt
        self.n_pred += n_pred
        self.abs_count_err += abs(n_pred - n_gt)
        return tp, fp, fn, n_gt, n_pred

    def scores(self):
        p = self.tp / max(self.tp + self.fp, 1)
        r = self.tp / max(self.tp + self.fn, 1)
        return {"f1": round(2 * p * r / max(p + r, 1e-12), 4), "precision": round(p, 4), "recall": round(r, 4),
                "buildings_true": self.n_gt, "buildings_found": self.n_pred,
                "count_error_pct": round(100 * (self.n_pred - self.n_gt) / max(self.n_gt, 1), 2),
                "abs_count_error_pct": round(100 * self.abs_count_err / max(self.n_gt, 1), 2)}
