"""Random-crop training dataset over full images held in memory.

Class-aware sampling: with probability `center_p` the crop is centred on a pixel of a
class drawn with `center_weights`, otherwise anywhere. This shows the network rare
things (people, parked cars, buildings in rural Kitsap) far more often than a fixed grid.

Every sample's randomness comes from (seed, epoch, index), so a run is repeatable no
matter how many DataLoader workers are used.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import augment
from .common import to_tensor

COORDS_PER_CLASS = 4096


def class_pixel_index(mask, num_labels, rng):
    """For each label value, up to COORDS_PER_CLASS random (x, y) positions of that label."""
    flat = mask.ravel()
    w = mask.shape[1]
    out = []
    for c in range(num_labels):
        idx = np.flatnonzero(flat == c)
        if len(idx) > COORDS_PER_CLASS:
            idx = rng.choice(idx, COORDS_PER_CLASS, replace=False)
        out.append(np.stack([idx % w, idx // w], axis=1).astype(np.int32))
    return out


class CropDataset(Dataset):
    def __init__(self, images, masks, num_labels, size, length, aug_cfg,
                 center_p=0.0, center_weights=None, seed=0):
        assert len(images) == len(masks) and images
        self.images, self.masks = images, masks
        self.size, self.length, self.aug_cfg = size, length, aug_cfg
        self.center_p = center_p
        self.seed, self.epoch = seed, 0
        area = np.array([m.size for m in masks], dtype=np.float64)
        self.image_p = area / area.sum()
        rng = np.random.default_rng(seed)
        self.index = [class_pixel_index(m, num_labels, rng) for m in masks]
        w = np.ones(num_labels) if center_weights is None else np.asarray(center_weights, dtype=np.float64)
        self.center_weights = w / w.sum()

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.length

    def _center(self, rng, k):
        if self.center_p and rng.random() < self.center_p:
            # pick a class, then an image that has that class, then a pixel of it
            for _ in range(10):
                c = rng.choice(len(self.center_weights), p=self.center_weights)
                have = [j for j in range(len(self.images)) if len(self.index[j][c])]
                if have:
                    j = have[rng.integers(len(have))]
                    pts = self.index[j][c]
                    return j, pts[rng.integers(len(pts))]
        h, w = self.masks[k].shape
        return k, (rng.uniform(0, w), rng.uniform(0, h))

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        k = rng.choice(len(self.images), p=self.image_p)
        k, center = self._center(rng, k)
        img, mask = augment(self.images[k], self.masks[k], self.size, center, rng, self.aug_cfg)
        return to_tensor(img), torch.from_numpy(mask.astype(np.int64))
