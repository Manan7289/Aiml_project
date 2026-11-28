"""Score a model on full val/test images and write a results JSON.

For a binary model the probability threshold is tuned on VAL only and then applied,
unchanged, to TEST, so the test score is never used to make a choice.

    python -m ml.evaluate --ckpt models/baseline/inria_unet.pt --task inria --data /data/inria --out results/x.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import instances, tasks
from .data import uavid
from .infer import labels_from_probs, predict_probs
from .metrics import BinaryStats, ConfusionMatrix
from .models import count_params, load_model


def score_split(model, task, num_classes, names, root, split, device, tta=(), window=512,
                overlap=256, batch=8, images=None, masks=None, on_image=None, log=print):
    """Returns (total stats, {group: stats}, seconds per megapixel). Images are streamed from
    disk unless given."""
    total = BinaryStats() if num_classes == 1 else ConfusionMatrix(num_classes)
    groups = {}
    t_inf, mpx = 0.0, 0.0
    for i, n in enumerate(names):
        if images is not None:
            img, m = images[i], masks[i]
        else:
            img, m = tasks.load(task, split, n, root)
        t0 = time.time()
        prob = predict_probs(model, img, num_classes, window, overlap, batch, tta, device)
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_inf += time.time() - t0
        mpx += img.shape[0] * img.shape[1] / 1e6
        g = tasks.group_of(task, n)
        st = groups.setdefault(g, BinaryStats() if num_classes == 1 else ConfusionMatrix(num_classes))
        if num_classes == 1:
            p = torch.from_numpy(prob[0])
            total.update(p, torch.from_numpy(m))
            st.update(p, torch.from_numpy(m))
        else:
            lab = torch.from_numpy(labels_from_probs(prob))
            total.update(lab, torch.from_numpy(m))
            st.update(lab, torch.from_numpy(m))
        if on_image:
            on_image(n, img, m, prob)
        if i % 5 == 0:
            log(f"    {split} {i + 1}/{len(names)}")
    return total, groups, t_inf / max(mpx, 1e-9)


def _r(d):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def summarise_binary(total, groups, threshold):
    return {"overall": _r(total.scores(threshold)),
            "per_group": {g: _r(s.scores(threshold)) for g, s in sorted(groups.items())}}


def summarise_multi(total, groups, classes):
    iou = total.per_class_iou()
    f1 = total.per_class_f1()
    return {"overall": {"miou": round(total.miou(), 4), "pixel_accuracy": round(total.pixel_accuracy(), 4),
                        "per_class_iou": {c: round(float(v), 4) for c, v in zip(classes, iou)},
                        "per_class_f1": {c: round(float(v), 4) for c, v in zip(classes, f1)}},
            "confusion_matrix": total.m.tolist(),
            "per_group": {g: round(s.miou(), 4) for g, s in sorted(groups.items())}}


def sample_saver(out_dir, task, per_split=6, crop=1024):
    """Saves an image / truth / prediction crop for the first few images (report figures and
    demo samples)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seen = {"n": 0}

    def save(name, img, mask, prob):
        if seen["n"] >= per_split:
            return
        seen["n"] += 1
        h, w = mask.shape
        c = min(crop, h, w)
        y, x = (h - c) // 2, (w - c) // 2
        sl = (slice(y, y + c), slice(x, x + c))
        lab = labels_from_probs(prob, binary=task == "inria")[sl]
        if task == "inria":
            gt_vis = (mask[sl] == 1).astype(np.uint8) * 255
            pr_vis = lab * 255
        else:
            gt_vis, pr_vis = uavid.colourise(mask[sl]), uavid.colourise(lab)
        Image.fromarray(img[sl]).save(out_dir / f"{name}_image.jpg", quality=90)
        Image.fromarray(gt_vis).save(out_dir / f"{name}_truth.png")
        Image.fromarray(pr_vis).save(out_dir / f"{name}_pred.png")
    return save


MIN_BUILDING_M2 = 15  # smaller blobs (true or predicted) are not counted as buildings


def object_scorer(methods, threshold, gsd=0.3):
    """Callback for score_split: splits each prediction into buildings with every method
    in `methods` and matches them against the true buildings. Also keeps per-image counts
    so ml/study.py can bootstrap confidence intervals."""
    min_px = int(round(MIN_BUILDING_M2 / gsd ** 2))
    stats = {m: instances.ObjectStats() for m in methods}
    per_image = []

    def on_image(name, img, mask, prob):
        gt = instances.components(mask == 1, min_px)
        row = {"name": name}
        for m in methods:
            row[m] = stats[m].update(gt, instances.split(m, prob, threshold, min_px))
        per_image.append(row)
    return on_image, stats, per_image


def chain(*fns):
    fns = [f for f in fns if f]
    return (lambda *a: [f(*a) for f in fns]) if fns else None


def evaluate_checkpoint(ckpt, task, root, out_json, device=None, tta=(), samples_dir=None,
                        val_root=None, log=print, name=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_model(ckpt, device)
    nc = info["num_classes"]
    classes = info.get("classes") or (["background", "building"] if nc == 1 else uavid.CLASSES)
    res = {"name": name or Path(ckpt).stem, "checkpoint": str(ckpt), "task": task,
           "arch": info["arch"], "encoder": info["encoder"], "params_m": round(count_params(model) / 1e6, 2),
           "device": str(device), "eval_scale": "full tile, 0.3 m/px" if task == "inria" else "frames halved to 1920x1080"}
    val_names = tasks.split_names(task, "val")
    test_names = tasks.split_names(task, "test")
    tasks.download(task, "val", val_names, val_root or root)
    tasks.download(task, "test", test_names, root)

    if nc == 1:
        log("  val (plain)")
        v_plain, _, _ = score_split(model, task, nc, val_names, val_root or root, "val", device, log=log)
        log("  val (TTA)")
        v_tta, _, _ = score_split(model, task, nc, val_names, val_root or root, "val", device, tta, log=log)
        t_plain_thr = v_plain.best_threshold("iou")
        t_tta_thr = v_tta.best_threshold("iou")
        log("  test (plain)")
        s_plain, g_plain, spm = score_split(model, task, nc, test_names, root, "test", device, log=log)
        log("  test (TTA)")
        saver = sample_saver(samples_dir, task) if samples_dir else None
        methods = ["cc", "watershed"] + (["edge"] if info.get("edge_head") else [])
        obj_cb, obj_stats, obj_rows = object_scorer(methods, t_tta_thr)
        s_tta, g_tta, spm_tta = score_split(model, task, nc, test_names, root, "test", device, tta,
                                            on_image=chain(saver, obj_cb), log=log)
        res["edge_head"] = bool(info.get("edge_head"))
        res["test_buildings"] = {"min_area_m2": MIN_BUILDING_M2, "match": "IoU > 0.5, one to one",
                                 "threshold": t_tta_thr, "tta": list(tta),
                                 "methods": {m: st.scores() for m, st in obj_stats.items()},
                                 "per_image": obj_rows}
        res.update({
            "val": {"plain@0.5": _r(v_plain.scores(0.5)), "tta@0.5": _r(v_tta.scores(0.5)),
                    "best_threshold_plain": t_plain_thr, "best_threshold_tta": t_tta_thr},
            "test": {"plain@0.5": summarise_binary(s_plain, g_plain, 0.5),
                     "plain@val_threshold": summarise_binary(s_plain, g_plain, t_plain_thr),
                     "tta@0.5": summarise_binary(s_tta, g_tta, 0.5),
                     "tta@val_threshold": summarise_binary(s_tta, g_tta, t_tta_thr)},
            "test_pr_curve_tta": [_r(s) for s in s_tta.pr_curve()[::5]],
            "seconds_per_megapixel": {"plain": round(spm, 4), "tta": round(spm_tta, 4)},
        })
    else:
        log("  val (plain)")
        v_plain, _, _ = score_split(model, task, nc, val_names, val_root or root, "val", device, log=log)
        log("  test (plain)")
        s_plain, g_plain, spm = score_split(model, task, nc, test_names, root, "test", device, log=log)
        log("  test (TTA)")
        saver = sample_saver(samples_dir, task) if samples_dir else None
        s_tta, g_tta, spm_tta = score_split(model, task, nc, test_names, root, "test", device, tta,
                                            on_image=saver, log=log)
        res.update({
            "val": {"plain": {"miou": round(v_plain.miou(), 4)}},
            "test": {"plain": summarise_multi(s_plain, g_plain, classes),
                     "tta": summarise_multi(s_tta, g_tta, classes)},
            "seconds_per_megapixel": {"plain": round(spm, 4), "tta": round(spm_tta, 4)},
        })
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", choices=["inria", "uavid"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tta", default="")
    ap.add_argument("--samples", default=None)
    a = ap.parse_args()
    tta = tuple(x for x in a.tta.split(",") if x)
    print(json.dumps(evaluate_checkpoint(a.ckpt, a.task, a.data, a.out, tta=tta, samples_dir=a.samples)["test"], indent=2)[:3000])


if __name__ == "__main__":
    main()
