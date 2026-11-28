"""Input preprocessing for imagery that does not look like the training data (v2).

Survey imagery comes darker, hazier or softer than the benchmark tiles. `auto_levels`
stretches each colour channel so its 1st-99th percentile spans the full range, a
standard correction for exposure and haze. `degrade` makes the test conditions used to
check it in ml/study.py: the robustness experiment scores every model on darkened, hazy
and blurred copies of the test tiles, with and without the correction.
"""
import cv2
import numpy as np

CONDITIONS = ("clean", "dark", "haze", "blur")


def auto_levels(img, lo=1.0, hi=99.0):
    """Per-channel percentile stretch. Percentiles come from a subsample, so a 5000 px tile is fast."""
    sub = img[::8, ::8].reshape(-1, 3).astype(np.float32)
    p_lo, p_hi = np.percentile(sub, lo, axis=0), np.percentile(sub, hi, axis=0)
    scale = 255.0 / np.maximum(p_hi - p_lo, 1.0)
    out = (img.astype(np.float32) - p_lo) * scale
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade(img, condition):
    """Deterministic test conditions."""
    if condition == "clean":
        return img
    x = img.astype(np.float32)
    if condition == "dark":  # under-exposed: 55% brightness with a gamma lift, as a camera would record it
        x = 255.0 * (x / 255.0 * 0.55) ** 1.15
    elif condition == "haze":  # 40% of a bright grey veil, lower contrast
        x = 0.6 * x + 0.4 * 200.0
    elif condition == "blur":  # softer optics / lower effective resolution
        x = cv2.GaussianBlur(x, (0, 0), 1.5)
    else:
        raise ValueError(condition)
    return np.clip(x, 0, 255).astype(np.uint8)
