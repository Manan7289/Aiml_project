"""Train one experiment from ml/configs.py.

What changed from the hackathon scripts (legacy/backend/ml/train_*.py), and why:
  * random crops from full images with zoom/rotation/colour/blur, class-aware centring
    (instead of fixed grid patches), so the model sees far more variety
  * pretrained encoder trained at a lower learning rate than the new decoder
  * linear warm-up then cosine decay, gradient clipping
  * an exponential moving average (EMA) of the weights is what gets evaluated and saved:
    it is smoother and usually scores higher than the raw weights
  * fixed seeds; resumable from the last checkpoint (Kaggle sessions end)
  * the best checkpoint is picked on VAL; TEST is only touched afterwards by ml.evaluate

    python -m ml.train --exp inria_e2_unet_r34 --data /kaggle/tmp/inria --out /kaggle/working/out
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from . import configs, tasks
from .data.dataset import CropDataset
from .evaluate import score_split
from .losses import bce_dice, bce_dice_edge, ce_dice
from .models import build_model, save_checkpoint


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda(cfg):
    warm, total, floor = cfg["warmup"], cfg["iters"], cfg["min_lr_ratio"]

    def f(it):
        if it < warm:
            return (it + 1) / warm
        p = min(1.0, (it - warm) / max(1, total - warm))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))
    return f


def param_groups(model, cfg):
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    return [{"params": enc, "lr": cfg["lr"] * cfg["enc_lr_mult"]}, {"params": rest, "lr": cfg["lr"]}]


def val_metric(stats, num_classes):
    return stats.scores(0.5)["iou"] if num_classes == 1 else stats.miou()


def train(cfg, data_root, out_dir, device=None, resume_from=None, log=print, val_overlap=128):
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg["seed"])
    task, nc = cfg["task"], cfg["num_classes"]
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=list), encoding="utf-8")

    log(f"[{cfg['name']}] loading data")
    _, tr_imgs, tr_masks = tasks.load_split(task, "train", data_root, cfg, log=log)
    val_names, va_imgs, va_masks = tasks.load_split(task, "val", data_root, cfg, log=log)
    num_labels = 2 if nc == 1 else nc
    freq = tasks.class_frequencies(tr_masks, num_labels)
    log(f"  {len(tr_imgs)} train images, {len(va_imgs)} val images; label frequencies {np.round(freq, 4).tolist()}")

    ds = CropDataset(tr_imgs, tr_masks, num_labels, cfg["window"], cfg["eval_every"] * cfg["batch"],
                     cfg["aug"], cfg["center_p"], cfg["center_weights"], cfg["seed"])
    dl = DataLoader(ds, batch_size=cfg["batch"], shuffle=False, drop_last=True,
                    num_workers=cfg["workers"], pin_memory=device == "cuda",
                    persistent_workers=False)

    edge_head = bool(cfg.get("edge_head", False))
    model = build_model(cfg["arch"], cfg["encoder"], nc, pretrained=cfg.get("pretrained", True),
                        edge_head=edge_head).to(device)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg["ema"]), use_buffers=True)
    opt = torch.optim.AdamW(param_groups(model, cfg), weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg))
    use_amp = cfg["amp"] and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    weights = None
    if nc > 1 and cfg.get("class_weights") == "inv_sqrt_freq":
        w = 1.0 / np.sqrt(np.maximum(freq, 1e-4))
        weights = torch.tensor(w / w.mean(), dtype=torch.float32, device=device)
        log(f"  class weights {np.round(w / w.mean(), 3).tolist()}")
    if cfg["loss"] == "bce_dice_edge":
        loss_fn = lambda lo, t: bce_dice_edge(lo, t, cfg.get("gap_weight", 5.0))  # noqa: E731
    elif cfg["loss"] == "bce_dice":
        loss_fn = lambda lo, t: bce_dice(lo, t)  # noqa: E731
    else:
        loss_fn = lambda lo, t: ce_dice(lo, t, weights)  # noqa: E731

    it, best, history = 0, -1.0, []
    last = Path(resume_from) if resume_from else out_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        it, best, history = ck["iter"], ck["best"], ck["history"]
        prev_best = last.parent / "best.pt"  # resuming from an earlier Kaggle run's output
        if prev_best.exists() and not (out_dir / "best.pt").exists():
            (out_dir / "best.pt").write_bytes(prev_best.read_bytes())
        log(f"  resumed at iteration {it}, best so far {best:.4f}")

    while it < cfg["iters"]:
        model.train()
        ds.set_epoch(it // cfg["eval_every"])
        running, n, t0 = 0.0, 0, time.time()
        for img, mask in dl:
            img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp):
                logits = model(img)
            loss = loss_fn(logits, mask)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            running += loss.item()
            n += 1
            it += 1
            if it % 100 == 0:
                log(f"  it {it}/{cfg['iters']} loss {running / n:.4f} lr {sched.get_last_lr()[-1]:.2e} "
                    f"{n * cfg['batch'] / (time.time() - t0):.1f} img/s")
            if it >= cfg["iters"]:
                break

        ema.module.eval()
        stats, _, _ = score_split(ema.module, task, nc, val_names, data_root, "val", device,
                                  overlap=val_overlap, images=va_imgs, masks=va_masks, log=lambda *a: None)
        metric = val_metric(stats, nc)
        minutes = (time.time() - t_start) / 60
        history.append({"iter": it, "train_loss": round(running / max(n, 1), 5),
                        "val_metric": round(metric, 5), "lr": sched.get_last_lr()[-1], "minutes": round(minutes, 1)})
        log(f"  [val] it {it}: {'IoU' if nc == 1 else 'mIoU'} {metric:.4f} (best {max(best, metric):.4f})")
        if metric > best:
            best = metric
            save_checkpoint(out_dir / "best.pt", ema.module, cfg["arch"], cfg["encoder"], nc, cfg["classes"],
                            {"experiment": cfg["name"], "iter": it, "val_metric": metric}, edge_head=edge_head)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "iter": it,
                    "best": best, "history": history}, out_dir / "last.pt")
        (out_dir / "history.json").write_text(json.dumps({"experiment": cfg["name"], "best_val": best,
                                                          "done": it >= cfg["iters"], "history": history},
                                                         indent=2), encoding="utf-8")
        if minutes > cfg["max_minutes"]:
            log("  time cap reached; stopping (resume from last.pt)")
            break
    return out_dir / "best.pt", best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=sorted(configs.EXPERIMENTS))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. iters=20 batch=2 workers=0")
    a = ap.parse_args()
    cfg = configs.get(a.exp)
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    train(cfg, a.data, Path(a.out) / a.exp, resume_from=a.resume)


if __name__ == "__main__":
    main()
