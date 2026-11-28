"""E7, evaluation only (v2): ensembles, multi-scale inference and building-level scores
for every model on the same test images, plus per-image counts for confidence intervals.

Everything that is chosen is chosen without looking at TEST:
  * the ensembles are fixed in advance: the two v1 models (U-Net E2 + SegFormer E3), and
    all new models together
  * multi-scale inference is applied to the single new model with the best VAL score
  * each variant's building threshold is tuned on VAL

Ensembles average probabilities. Building models with an edge head also average their
edge channel, when every member has one.

    python -m ml.study --task inria --data /data/inria --out results/study_inria.json \\
        --model e1=models/baseline/inria_unet.pt --model e3=models/new/inria_e3_segformer_b2/best.pt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import configs, instances, tasks
from .evaluate import MIN_BUILDING_M2, _r
from .infer import labels_from_probs, predict_probs
from .metrics import BinaryStats, ConfusionMatrix
from .models import count_params, load_model
from .preprocess import CONDITIONS, auto_levels, degrade

MS_SCALES = (0.75, 1.0, 1.25)
NEW = ("e2", "e3", "e5", "e6")


def plan_variants(models, val_metric):
    """models: {short name: (model, info)}. -> {variant: (members, scales)}"""
    v = {k: ([k], (1.0,)) for k in models}
    if "e2" in models and "e3" in models:
        v["ens_e2_e3"] = (["e2", "e3"], (1.0,))
    new = [k for k in NEW if k in models]
    if len(new) > 2:
        v["ens_all_new"] = (new, (1.0,))
    best = best_single(val_metric)
    if best:
        v[f"ms_{best}"] = ([best], MS_SCALES)
    return v


def combine(probs, members):
    ps = [probs[m] for m in members]
    if len(ps) == 1:
        return ps[0]
    if all(p.shape[0] == ps[0].shape[0] for p in ps):
        return sum(ps) / len(ps)
    return sum(p[:1] for p in ps) / len(ps)  # mixed edge / no-edge members: building channel only


def predict_all(models, variants, img, nc, tta, device):
    """Each (model, scale set) is run once per image, then shared by the variants that use it."""
    cache = {}
    for members, scales in variants.values():
        for m in members:
            if (m, scales) not in cache:
                cache[(m, scales)] = predict_probs(models[m][0], img, nc, tta=tta, device=device, scales=scales)
    return {v: combine({m: cache[(m, scales)] for m in members}, members) for v, (members, scales) in variants.items()}


def best_single(val_metric):
    cands = [k for k in NEW if val_metric.get(k) is not None]
    return max(cands, key=lambda k: val_metric[k]) if cands else None


def mask_stats(binary, m):
    """BinaryStats of a finished 0/1 mask (scored at 0.5)."""
    st = BinaryStats()
    st.update(torch.from_numpy(binary.astype(np.float32)), torch.from_numpy(m))
    return st


def post_variants(p, thr, min_px):
    """Post-processed label maps of the best model's prediction p (C,H,W):
    post_clean    holes filled and specks dropped before splitting into buildings
    post_regular  post_clean, then every outline simplified / snapped to a rectangle"""
    from .postprocess import clean_mask, rasterise, regularise
    meth = "edge" if p.shape[0] > 1 else "cc"
    keep = clean_mask(p[0] >= thr)
    pc = p.copy()
    pc[0] = np.where(keep, np.maximum(p[0], thr), 0.0)
    lab_clean = instances.split(meth, pc, thr, min_px)
    lab_reg = rasterise(regularise(lab_clean), lab_clean.shape)
    return {"post_clean": lab_clean, "post_regular": lab_reg}


def run(task, model_paths, root, out_json, device=None, log=print):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    base = configs.INRIA_BASE if task == "inria" else configs.UAVID_BASE
    nc, tta = base["num_classes"], tuple(base["tta"])
    models, val_metric, params = {}, {}, {}
    for k, p in model_paths.items():
        models[k] = load_model(p, device)
        val_metric[k] = (models[k][1].get("meta") or {}).get("val_metric")
        params[k] = round(count_params(models[k][0]) / 1e6, 2)
    variants = plan_variants(models, val_metric)
    log(f"[{task}] variants: {variants}")
    res = {"task": task, "tta": list(tta), "models": {k: str(p) for k, p in model_paths.items()},
           "params_m": params, "val_metric_from_training": val_metric,
           "variants": {v: {"members": m, "scales": list(s)} for v, (m, s) in variants.items()}}
    t0 = time.time()

    if task == "inria":
        names = tasks.split_names(task, "val")
        tasks.download(task, "val", names, root)
        val = {v: BinaryStats() for v in variants}
        for i, n in enumerate(names):
            img, m = tasks.load(task, "val", n, root)
            for v, p in predict_all(models, variants, img, nc, tta, device).items():
                val[v].update(torch.from_numpy(p[0]), torch.from_numpy(m))
            log(f"  val {i + 1}/{len(names)}  {(time.time() - t0) / 60:.1f} min")
        thr = {v: s.best_threshold("iou") for v, s in val.items()}
        res["val"] = {v: {"threshold": thr[v], "iou_at_threshold": round(val[v].scores(thr[v])["iou"], 4)}
                      for v in variants}

        names = tasks.split_names(task, "test")
        tasks.download(task, "test", names, root)
        min_px = int(round(MIN_BUILDING_M2 / 0.3 ** 2))
        best = best_single(val_metric)
        post = ("post_clean", "post_regular") if best else ()
        total = {v: BinaryStats() for v in list(variants) + list(post)}
        objs = {v: {} for v in total}
        per_image = {v: [] for v in total}
        # robustness: plain inference (no TTA, threshold 0.5) on degraded copies, with and without auto-levels
        rob_models = [k for k in ("e1", best) if k in models]
        rob = {(k, c, a): BinaryStats() for k in rob_models for c in CONDITIONS for a in (False, True)}
        for i, n in enumerate(names):
            img, m = tasks.load(task, "test", n, root)
            gt = instances.components(m == 1, min_px)
            preds = predict_all(models, variants, img, nc, tta, device)
            for v, p in preds.items():
                st = BinaryStats()
                st.update(torch.from_numpy(p[0]), torch.from_numpy(m))
                total[v].merge(st)
                tp, fp, fn, _ = st.counts(thr[v])
                row = {"name": n, "pixels": [tp, fp, fn]}
                for meth in ["cc", "watershed"] + (["edge"] if p.shape[0] > 1 else []):
                    o = objs[v].setdefault(meth, instances.ObjectStats())
                    row[meth] = o.update(gt, instances.split(meth, p, thr[v], min_px))
                per_image[v].append(row)
            if best:
                for v, lab in post_variants(preds[best], thr[best], min_px).items():
                    st = mask_stats(lab > 0, m)
                    total[v].merge(st)
                    tp, fp, fn, _ = st.counts(0.5)
                    o = objs[v].setdefault("final", instances.ObjectStats())
                    per_image[v].append({"name": n, "pixels": [tp, fp, fn], "final": o.update(gt, lab)})
            for k in rob_models:
                for c in CONDITIONS:
                    x = degrade(img, c)
                    for a in (False, True):
                        p = predict_probs(models[k][0], auto_levels(x) if a else x, nc, device=device)
                        rob[(k, c, a)].update(torch.from_numpy(p[0]), torch.from_numpy(m))
            log(f"  test {i + 1}/{len(names)}  {(time.time() - t0) / 60:.1f} min")
        res["test"] = {v: {"pixels": _r(total[v].scores(thr[v] if v in thr else 0.5)),
                           "buildings": {k: o.scores() for k, o in objs[v].items()},
                           "per_image": per_image[v]} for v in total}
        res["post_of"] = best
        res["robustness"] = {"threshold": 0.5, "tta": False, "conditions": list(CONDITIONS),
                             "iou": {f"{k}|{c}|{'auto_levels' if a else 'raw'}": round(s.scores(0.5)["iou"], 4)
                                     for (k, c, a), s in rob.items()}}
    else:
        names = tasks.split_names(task, "test")
        tasks.download(task, "test", names, root)
        total = {v: ConfusionMatrix(nc) for v in variants}
        per_image = {v: [] for v in variants}
        for i, n in enumerate(names):
            img, m = tasks.load(task, "test", n, root)
            for v, p in predict_all(models, variants, img, nc, tta, device).items():
                cm = ConfusionMatrix(nc)
                cm.update(torch.from_numpy(labels_from_probs(p)), torch.from_numpy(m))
                total[v].merge(cm)
                per_image[v].append({"name": n, "confusion": cm.m.tolist()})
            if i % 10 == 0:
                log(f"  test {i + 1}/{len(names)}  {(time.time() - t0) / 60:.1f} min")
        res["test"] = {v: {"miou": round(total[v].miou(), 4),
                           "per_class_iou": [round(float(x), 4) for x in total[v].per_class_iou()],
                           "per_image": per_image[v]} for v in variants}
    res["minutes"] = round((time.time() - t0) / 60, 1)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["inria", "uavid"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", default=[], help="short=path, e.g. e3=models/new/x/best.pt")
    a = ap.parse_args()
    run(a.task, dict(kv.split("=", 1) for kv in a.model), a.data, a.out)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
