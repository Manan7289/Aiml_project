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


def _dilate(x, k):
    return F.max_pool2d(x, k, stride=1, padding=k // 2)


def _erode(x, k):
    return 1 - F.max_pool2d(1 - x, k, stride=1, padding=k // 2)


def edge_targets(target, band=5, gap=9):
    """From a building mask (B,H,W; 0/1/IGNORE) derive, on the GPU:
    edge  the band around every roof outline (about band-1 px wide, ~1.2 m at 0.3 m/px)
    gaps  background pixels that a closing with a gap x gap square fills, i.e. the narrow
          strips between neighbouring roofs, which are what keeps row houses apart."""
    b = (target == 1).float()[:, None]
    edge = _dilate(b, band) - _erode(b, band)
    closed = _erode(_dilate(b, gap), gap)
    gaps = closed * (1 - b)
    return edge[:, 0], gaps[:, 0]


def bce_dice_edge(logits, target, gap_weight=5.0, edge_weight=1.0, eps=1.0):
    """Building + edge head (E5/E6). logits (B,2,H,W): channel 0 building, channel 1 edge.
    Channel 0 gets BCE + Dice as before, but pixels in the gaps between roofs weigh
    gap_weight times more, so the model learns to leave them empty (the idea of the
    weight map in the original U-Net paper). Channel 1 learns the outline band."""
    logits = logits.float()
    valid = (target != IGNORE).float()
    t = (target == 1).float()
    edge, gaps = edge_targets(target)
    w = valid * (1 + (gap_weight - 1) * gaps)
    bce = F.binary_cross_entropy_with_logits(logits[:, 0], t, reduction="none")
    bce = (bce * w).sum() / w.sum().clamp(min=1)
    p = torch.sigmoid(logits[:, 0]) * valid
    dice = 1 - (2 * (p * t).sum() + eps) / (p.sum() + t.sum() + eps)
    e_bce = F.binary_cross_entropy_with_logits(logits[:, 1], edge, reduction="none")
    e_bce = (e_bce * valid).sum() / valid.sum().clamp(min=1)
    pe = torch.sigmoid(logits[:, 1]) * valid
    e_dice = 1 - (2 * (pe * edge).sum() + eps) / (pe.sum() + edge.sum() + eps)
    return bce + dice + edge_weight * (e_bce + e_dice)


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
