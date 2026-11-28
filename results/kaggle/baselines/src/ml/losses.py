"""Losses. Both combine a per-pixel term (cross-entropy) with Dice, which scores overlap
directly and so is not swamped by the many easy background pixels. Labels equal to
IGNORE are left out of both terms."""
import torch
import torch.nn.functional as F

from .data.common import IGNORE


def bce_dice(logits, target, eps=1.0):
    """logits (B,1,H,W); target (B,H,W) with 0/1 and IGNORE."""
    logits = logits[:, 0].float()
    valid = (target != IGNORE).float()
    t = (target == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    dice = 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)
    return bce + dice


def ce_dice(logits, target, class_weights=None, eps=1.0):
    """logits (B,C,H,W); target (B,H,W) with class ids and IGNORE."""
    logits = logits.float()
    ce = F.cross_entropy(logits, target, weight=class_weights, ignore_index=IGNORE)
    c = logits.shape[1]
    valid = (target != IGNORE)
    probs = logits.softmax(1) * valid[:, None]
    onehot = F.one_hot(target.clamp(max=c - 1) * valid, c).permute(0, 3, 1, 2).float() * valid[:, None]
    inter = (probs * onehot).sum((0, 2, 3))
    denom = probs.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0
    dice = 1 - (2 * inter + eps) / (denom + eps)
    dice = dice[present].mean() if present.any() else dice.sum() * 0
    return ce + dice
