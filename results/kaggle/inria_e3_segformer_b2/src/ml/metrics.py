"""Scores. IoU (Jaccard) is the metric both Inria and UAVid use; precision, recall and F1
are reported alongside so a reader can see whether a model misses buildings or invents them.

BinaryStats keeps a 100-bin histogram of predicted probabilities for building and
non-building pixels, so the score at ANY threshold can be read off afterwards without
storing the probability maps. That is how the threshold is tuned on val and then
applied, unchanged, to test.
"""
import numpy as np
import torch

from .data.common import IGNORE

BINS = 100  # threshold k/100 for k = 0..99


def _scores(tp, fp, fn, tn):
    iou = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1, "accuracy": acc}


class BinaryStats:
    def __init__(self):
        self.pos = np.zeros(BINS, dtype=np.int64)  # histogram of p for true building pixels
        self.neg = np.zeros(BINS, dtype=np.int64)

    def update(self, prob, target):
        """prob: float array/tensor in [0,1]; target: 0/1/IGNORE, same shape."""
        prob = torch.as_tensor(prob).flatten().float()
        target = torch.as_tensor(target).flatten().to(prob.device)
        valid = target != IGNORE
        b = (prob[valid] * BINS).long().clamp_(0, BINS - 1)
        t = target[valid] == 1
        self.pos += torch.bincount(b[t], minlength=BINS).cpu().numpy()
        self.neg += torch.bincount(b[~t], minlength=BINS).cpu().numpy()

    def merge(self, other):
        self.pos += other.pos
        self.neg += other.neg
        return self

    def counts(self, threshold=0.5):
        """Pixels with p >= threshold are predicted building."""
        k = int(round(threshold * BINS))
        tp, fn = int(self.pos[k:].sum()), int(self.pos[:k].sum())
        fp, tn = int(self.neg[k:].sum()), int(self.neg[:k].sum())
        return tp, fp, fn, tn

    def scores(self, threshold=0.5):
        s = _scores(*self.counts(threshold))
        s["threshold"] = threshold
        return s

    def best_threshold(self, metric="iou"):
        return max((k / BINS for k in range(1, BINS)), key=lambda t: self.scores(t)[metric])

    def pr_curve(self):
        return [self.scores(k / BINS) for k in range(1, BINS)]


class ConfusionMatrix:
    def __init__(self, num_classes):
        self.n = num_classes
        self.m = np.zeros((num_classes, num_classes), dtype=np.int64)  # rows: truth, cols: prediction

    def update(self, pred, target):
        pred = torch.as_tensor(pred).flatten().long()
        target = torch.as_tensor(target).flatten().long().to(pred.device)
        valid = target != IGNORE
        idx = target[valid] * self.n + pred[valid].clamp(0, self.n - 1)
        self.m += torch.bincount(idx, minlength=self.n * self.n).cpu().numpy().reshape(self.n, self.n)

    def merge(self, other):
        self.m += other.m
        return self

    def per_class_iou(self):
        d = np.diag(self.m).astype(np.float64)
        union = self.m.sum(0) + self.m.sum(1) - d
        return np.where(union > 0, d / np.maximum(union, 1), np.nan)

    def per_class_f1(self):
        d = np.diag(self.m).astype(np.float64)
        denom = self.m.sum(0) + self.m.sum(1)
        return np.where(denom > 0, 2 * d / np.maximum(denom, 1), np.nan)

    def miou(self):
        return float(np.nanmean(self.per_class_iou()))

    def pixel_accuracy(self):
        return float(np.diag(self.m).sum() / max(self.m.sum(), 1))
