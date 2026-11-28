"""Training-time augmentation, written with OpenCV/NumPy so it is small, fast and testable.

The old pipeline cut fixed 512 px grid patches once and only flipped / recoloured them.
Here every training sample is a fresh crop taken from the full image at a random
position, zoom and angle, so the network never sees the same patch twice.
"""
import cv2
import numpy as np

from .common import IGNORE


def affine_crop(img, mask, size, center, zoom=1.0, angle=0.0):
    """Crop a size x size window centred on `center` (x, y) in the source, zoomed by `zoom`
    (>1 enlarges objects) and rotated by `angle` degrees. Pixels outside the source are
    reflected in the image and set to IGNORE in the mask, so they never count in the loss."""
    cx, cy = float(center[0]), float(center[1])
    m = cv2.getRotationMatrix2D((cx, cy), angle, zoom)
    m[0, 2] += size / 2.0 - cx
    m[1, 2] += size / 2.0 - cy
    out_img = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    out_mask = cv2.warpAffine(mask, m, (size, size), flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=IGNORE)
    return out_img, out_mask


def colour_jitter(img, rng, strength=0.3, gray_p=0.1):
    """Brightness, contrast, saturation and gamma changes; sometimes grayscale. Keeps the model
    from relying on one roof colour (the old model learned 'terracotta roof' from Vienna)."""
    x = img.astype(np.float32) / 255.0
    if strength > 0:
        x = x * rng.uniform(1 - strength, 1 + strength) + rng.uniform(-strength / 3, strength / 3)
        mean = x.mean()
        x = (x - mean) * rng.uniform(1 - strength, 1 + strength) + mean
        gray = x.mean(axis=2, keepdims=True)
        x = gray + (x - gray) * rng.uniform(1 - strength, 1 + strength)
        x = np.clip(x, 0, 1) ** rng.uniform(1 - strength / 2, 1 + strength / 2)
    if rng.random() < gray_p:
        x = np.repeat(x.mean(axis=2, keepdims=True), 3, axis=2)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def degrade(img, rng, p=0.3, noise_p=0.1):
    """Simulate softer or noisier imagery than the training set: downscale and back up
    (real drone or satellite images are often upsampled to 0.3 m), blur, sensor noise."""
    if rng.random() < p:
        h, w = img.shape[:2]
        if rng.random() < 0.6:
            f = rng.uniform(1.3, 2.2)
            small = cv2.resize(img, (max(8, int(w / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < noise_p:
        img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(2, 8), img.shape), 0, 255).astype(np.uint8)
    return img


def augment(img, mask, size, center, rng, cfg):
    """One training sample. cfg keys: scale (lo, hi), rot (max degrees), hflip, vflip,
    color, gray, degrade, noise."""
    lo, hi = cfg.get("scale", (1.0, 1.0))
    zoom = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    rot = cfg.get("rot", 0)
    angle = float(rng.uniform(-rot, rot)) if rot else 0.0
    img, mask = affine_crop(img, mask, size, center, zoom, angle)
    if cfg.get("hflip") and rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if cfg.get("vflip") and rng.random() < 0.5:
        img, mask = img[::-1], mask[::-1]
    img = colour_jitter(np.ascontiguousarray(img), rng, cfg.get("color", 0.0), cfg.get("gray", 0.0))
    img = degrade(img, rng, cfg.get("degrade", 0.0), cfg.get("noise", 0.0))
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)
