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
    cands = [k for k in new if val_metric.get(k) is not None]
    if cands:
        best = max(cands, key=lambda k: val_metric[k])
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
        total = {v: BinaryStats() for v in variants}
        objs = {v: {} for v in variants}
        per_image = {v: [] for v in variants}
        for i, n in enumerate(names):
            img, m = tasks.load(task, "test", n, root)
            gt = instances.components(m == 1, min_px)
            for v, p in predict_all(models, variants, img, nc, tta, device).items():
                st = BinaryStats()
                st.update(torch.from_numpy(p[0]), torch.from_numpy(m))
                total[v].merge(st)
                tp, fp, fn, _ = st.counts(thr[v])
                row = {"name": n, "pixels": [tp, fp, fn]}
                for meth in ["cc", "watershed"] + (["edge"] if p.shape[0] > 1 else []):
                    o = objs[v].setdefault(meth, instances.ObjectStats())
                    row[meth] = o.update(gt, instances.split(meth, p, thr[v], min_px))
                per_image[v].append(row)
            log(f"  test {i + 1}/{len(names)}  {(time.time() - t0) / 60:.1f} min")
        res["test"] = {v: {"pixels": _r(total[v].scores(thr[v])),
                           "buildings": {k: o.scores() for k, o in objs[v].items()},
                           "per_image": per_image[v]} for v in variants}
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
