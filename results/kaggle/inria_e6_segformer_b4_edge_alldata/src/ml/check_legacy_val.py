"""Sanity check of the new loader + metric code: re-score a hackathon checkpoint on the
hackathon's own val patches exactly as its training script did (each 512 px patch on
its own, threshold 0.5, pixels pooled). It should reproduce the reported number
(Inria val IoU 0.7401, UAVid val mIoU 0.682) up to CPU-vs-GPU rounding.

    python -m ml.check_legacy_val --task inria --ckpt models/baseline/inria_unet.pt --patches <.../inria_patches/val>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data.common import to_tensor
from .metrics import BinaryStats, ConfusionMatrix
from .models import load_model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["inria", "uavid"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--patches", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    model, info = load_model(a.ckpt)
    stems = sorted(p.stem for p in (Path(a.patches) / "images").glob("*.jpg"))
    stats = BinaryStats() if info["num_classes"] == 1 else ConfusionMatrix(info["num_classes"])
    for i in range(0, len(stems), 8):
        chunk = stems[i:i + 8]
        x = torch.stack([to_tensor(np.array(Image.open(Path(a.patches) / "images" / f"{s}.jpg").convert("RGB"))) for s in chunk])
        m = [np.array(Image.open(Path(a.patches) / "masks" / f"{s}.png")) for s in chunk]
        m = np.stack([mm[:, :, 0] if mm.ndim == 3 else mm for mm in m])
        out = model(x)
        if info["num_classes"] == 1:
            stats.update(torch.sigmoid(out[:, 0]), torch.from_numpy((m > 127).astype(np.uint8)))
        else:
            stats.update(out.argmax(1), torch.from_numpy(m))
        if i % 80 == 0:
            print(f"{i}/{len(stems)}", flush=True)
    res = {"checkpoint": a.ckpt, "patches": len(stems),
           "metric": stats.scores(0.5)["iou"] if info["num_classes"] == 1 else stats.miou(),
           "reported": info["meta"].get("val_iou", info["meta"].get("val_miou"))}
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
