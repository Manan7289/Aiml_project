"""CadastraAI live demo (laptop CPU, works offline).

    .venv\\Scripts\\python demo\\app.py        then open http://127.0.0.1:7860

Upload an aerial / drone image, pick a task, and compare the hackathon model with the
retrained one side by side: overlay, building count and area, class shares.
"""
import json
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.data import uavid  # noqa: E402
from ml.infer import labels_from_probs, predict_probs  # noqa: E402
from ml.models import load_model  # noqa: E402

MAX_SIDE = 2048
NEW = ROOT / "models" / "new"
BASE = ROOT / "models" / "baseline"


def find_models():
    """name -> (path, task). New models come from results fetched off Kaggle."""
    m = {}
    if (BASE / "inria_unet.pt").exists():
        m["Buildings · hackathon U-Net (old)"] = (BASE / "inria_unet.pt", "inria")
    if (BASE / "uavid_unet.pt").exists():
        m["Drone scene · hackathon U-Net (old)"] = (BASE / "uavid_unet.pt", "uavid")
    for p in sorted(NEW.glob("*/best.pt")):
        task = "inria" if p.parent.name.startswith("inria") else "uavid"
        label = ("Buildings" if task == "inria" else "Drone scene") + " · " + p.parent.name + " (new)"
        m[label] = (p, task)
    return m


MODELS = find_models()
_cache = {}


def get(name):
    if name not in _cache:
        path, task = MODELS[name]
        model, info = load_model(path, "cpu")
        thr = 0.5
        res = path.parent / "results.json"
        if res.exists():  # the threshold tuned on the validation set
            thr = json.loads(res.read_text()).get("val", {}).get("best_threshold_plain", 0.5)
        _cache[name] = (model, info, task, thr)
    return _cache[name]


def resize_for(img, task, gsd):
    """Bring the image to the scale the model was trained at, capped at MAX_SIDE px."""
    h, w = img.shape[:2]
    f = gsd / 0.3 if task == "inria" else min(1.0, 1920 / max(h, w))
    if max(h, w) * f > MAX_SIDE:
        f = MAX_SIDE / max(h, w)
    if abs(f - 1) > 0.02:
        img = cv2.resize(img, (max(32, int(w * f)), max(32, int(h * f))),
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    return img, gsd / f


def run_one(name, img, gsd, tta):
    model, info, task, thr = get(name)
    work, work_gsd = resize_for(img, task, gsd)
    flips = (("h", "v", "hv") if task == "inria" else ("h",)) if tta else ()
    prob = predict_probs(model, work, info["num_classes"], overlap=128, batch=4, tta=flips)
    lab = labels_from_probs(prob, thr)
    if task == "inria":
        _, _, stats, _ = cv2.connectedComponentsWithStats(lab, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA] * work_gsd ** 2
        keep = areas >= 15  # ignore specks smaller than a garden shed
        overlay = work.copy()
        overlay[lab == 1] = (0.5 * overlay[lab == 1] + 0.5 * np.array([255, 60, 40])).astype(np.uint8)
        contours, _ = cv2.findContours(lab, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 230, 0), 1)
        txt = (f"**{int(keep.sum())} buildings** (≥ 15 m²) · built-up area **{areas[keep].sum():,.0f} m²** "
               f"({100 * lab.mean():.1f}% of image) · threshold {thr:.2f}")
        return overlay, txt
    overlay = (0.45 * work + 0.55 * uavid.colourise(lab)).astype(np.uint8)
    share = np.bincount(lab.ravel(), minlength=8) / lab.size
    txt = " · ".join(f"{c} {100 * s:.1f}%" for c, s in zip(uavid.CLASSES, share) if s > 0.002)
    return overlay, txt


def compare(img, left, right, gsd, tta):
    if img is None:
        raise gr.Error("Upload an image first.")
    outs = []
    for name in (left, right):
        if not name:
            outs += [None, ""]
            continue
        outs += list(run_one(name, img, gsd, tta))
    return outs


def results_md():
    p = ROOT / "results" / "summary.md"
    return p.read_text(encoding="utf-8") if p.exists() else "_Results appear here once the Kaggle runs are fetched (results/summary.md)._"


def legend_md():
    return "Scene colours: " + " · ".join(
        f"<span style='background:rgb{tuple(int(v) for v in uavid.PALETTE[i])};color:white;padding:1px 6px;border-radius:3px'>{c}</span>"
        for i, c in enumerate(uavid.CLASSES))


samples = sorted(str(p) for p in (ROOT / "demo" / "samples").glob("*.jpg"))
names = list(MODELS)
old = [n for n in names if "(old)" in n]
new = [n for n in names if "(new)" in n]
_best_file = ROOT / "results" / "best_models.json"
_best = json.loads(_best_file.read_text()) if _best_file.exists() else {}
# the best new model (chosen on test results by ml/report.py) goes first, so it is the default
new.sort(key=lambda n: not any(b in n for b in _best.values()))

with gr.Blocks(title="CadastraAI demo") as app:
    gr.Markdown("# CadastraAI · buildings and land cover from aerial imagery\n"
                "Deep-learning segmentation for cadastral mapping. Compare the hackathon model with the retrained one.")
    with gr.Tab("Try it"):
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="numpy", label="Aerial or drone image")
                left = gr.Dropdown(names, value=old[0] if old else None, label="Left model")
                right = gr.Dropdown(names, value=new[0] if new else (names[1] if len(names) > 1 else None), label="Right model")
                gsd = gr.Slider(0.05, 1.0, value=0.3, step=0.05, label="Ground resolution (metres per pixel; buildings only)")
                tta = gr.Checkbox(False, label="Test-time augmentation (slower, a little more accurate)")
                btn = gr.Button("Run", variant="primary")
                if samples:
                    gr.Examples(samples, inputs=img, label="Sample images (never used for training)")
            with gr.Column(scale=2):
                with gr.Row():
                    o1 = gr.Image(label="Left")
                    o2 = gr.Image(label="Right")
                with gr.Row():
                    t1 = gr.Markdown()
                    t2 = gr.Markdown()
                gr.Markdown(legend_md())
        btn.click(compare, [img, left, right, gsd, tta], [o1, t1, o2, t2])
    with gr.Tab("Results"):
        gr.Markdown(results_md())
        for fig in sorted((ROOT / "results" / "figures").glob("*.png")):
            gr.Image(str(fig), label=fig.stem)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7860)
