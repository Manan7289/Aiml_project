"""Sliding-window inference over images of any size.

The image is covered by overlapping 512 px windows; each window's prediction is weighted
by a cosine (Hann) taper so window edges, where the network sees least context, count
least and no seams show. Optional test-time augmentation (TTA) averages the prediction
over flipped copies of each window.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .data.common import IMAGENET_MEAN, IMAGENET_STD


def hann2d(n: int) -> np.ndarray:
    # Floored at 0.02: a pure Hann window is ~1e-8 at its corners, so on the image border
    # (covered by one window only) the weighted sum fell under the division guard and the
    # prediction faded to zero. The hackathon inference (legacy/backend/ml/infer_*.py) had
    # exactly that bug along every image edge.
    w = np.maximum(np.hanning(n + 2)[1:-1], 0.02).astype(np.float32)
    return np.outer(w, w)


def window_starts(size: int, window: int, stride: int) -> list:
    if size <= window:
        return [0]
    pos = list(range(0, size - window + 1, stride))
    if pos[-1] != size - window:
        pos.append(size - window)
    return pos


def _flip(x, f):
    if f == "h":
        return x.flip(-1)
    if f == "v":
        return x.flip(-2)
    if f == "hv":
        return x.flip(-1).flip(-2)
    return x


@torch.no_grad()
def predict_probs(model, img, num_classes, window=512, overlap=256, batch=8,
                  tta=(), device="cpu", amp=True):
    """img: HxWx3 uint8 RGB. Returns float32 (C,H,W) probabilities on CPU:
    sigmoid for a binary model (C=1), softmax for a multi-class one.
    tta: extra flips to average, e.g. ("h", "v", "hv") for nadir images, ("h",) for oblique."""
    device = torch.device(device)
    h0, w0 = img.shape[:2]
    ph, pw = max(0, window - h0), max(0, window - w0)
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    h, w = img.shape[:2]
    x_all = torch.from_numpy(img).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    out_c = num_classes
    prob = torch.zeros((out_c, h, w), device=device)
    wsum = torch.zeros((h, w), device=device)
    taper = torch.from_numpy(hann2d(window)).to(device)
    stride = window - min(overlap, window // 2)
    coords = [(y, x) for y in window_starts(h, window, stride) for x in window_starts(w, window, stride)]
    flips = ("",) + tuple(tta)
    use_amp = amp and device.type == "cuda"

    for i in range(0, len(coords), batch):
        chunk = coords[i:i + batch]
        t = torch.stack([x_all[y:y + window, x:x + window] for y, x in chunk]).permute(0, 3, 1, 2).float()
        t = (t / 255.0 - mean) / std
        acc = None
        for f in flips:
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(_flip(t, f))
            logits = _flip(logits.float(), f)
            if logits.shape[-2:] != t.shape[-2:]:
                logits = F.interpolate(logits, size=t.shape[-2:], mode="bilinear", align_corners=False)
            p = torch.sigmoid(logits) if out_c == 1 else logits.softmax(1)
            acc = p if acc is None else acc + p
        acc = acc / len(flips)
        for (y, x), p in zip(chunk, acc):
            prob[:, y:y + window, x:x + window] += p * taper
            wsum[y:y + window, x:x + window] += taper

    prob = prob / wsum.clamp(min=1e-6)
    return prob[:, :h0, :w0].cpu().numpy()


def labels_from_probs(prob, threshold=0.5):
    """(C,H,W) probabilities -> HxW labels (0/1 for binary, argmax otherwise)."""
    if prob.shape[0] == 1:
        return (prob[0] >= threshold).astype(np.uint8)
    return prob.argmax(0).astype(np.uint8)
