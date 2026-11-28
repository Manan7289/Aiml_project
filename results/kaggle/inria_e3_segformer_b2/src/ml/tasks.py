"""Loading the images of a split for either task, behind one interface."""
import numpy as np

from .data import inria, uavid


def split_names(task, split, cfg=None):
    cfg = cfg or {}
    if task == "inria":
        names = inria.tile_names(cfg.get("train_split", "train_extended") if split == "train" else split)
    else:
        names = uavid.frame_names(split, cfg.get("train_stride", 1) if split == "train" else 1)
    limit = cfg.get(f"limit_{split}")  # smoke tests only
    return names[::max(1, len(names) // limit)][:limit] if limit else names


def group_of(task, name):
    """The unit scores are broken down by: city for Inria, flight sequence for UAVid."""
    return inria.city_of(name) if task == "inria" else uavid.sequence_of(name)


def download(task, split, names, root):
    if task == "inria":
        inria.download(names, root)
    else:
        uavid.download("train" if split == "train" else split, names, root)


def load(task, split, name, root):
    if task == "inria":
        return inria.load_tile(root, name)
    return uavid.load_frame(root, "train" if split == "train" else split, name)


def load_split(task, split, root, cfg=None, names=None, log=print):
    names = names or split_names(task, split, cfg)
    download(task, split, names, root)
    imgs, masks = [], []
    for i, n in enumerate(names):
        img, m = load(task, split, n, root)
        imgs.append(img)
        masks.append(m)
        if i % 10 == 0:
            log(f"  loaded {split} {i + 1}/{len(names)}")
    return names, imgs, masks


def class_frequencies(masks, num_labels):
    counts = np.zeros(num_labels, dtype=np.float64)
    for m in masks:
        counts += np.bincount(m.ravel(), minlength=256)[:num_labels]
    return counts / max(counts.sum(), 1)
