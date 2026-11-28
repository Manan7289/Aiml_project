"""CadastraAI live demo (laptop CPU, works offline).

    .venv\\Scripts\\python demo\\app.py        then open http://127.0.0.1:7860

Upload an aerial / drone image (or a GeoTIFF), pick a task, and compare the hackathon
model with a retrained one side by side: overlay, building count and area, class shares,
time taken, and the buildings as a GeoJSON file a GIS (QGIS, ArcGIS) can open.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import instances  # noqa: E402
from ml.data import uavid  # noqa: E402
from ml.infer import labels_from_probs, predict_probs  # noqa: E402
from ml.models import load_model  # noqa: E402

MAX_SIDE = 2048
NEW = ROOT / "models" / "new"
BASE = ROOT / "models" / "baseline"
ONNX = ROOT / "models" / "onnx"
MIN_M2 = 15  # ignore specks smaller than a garden shed
SPLITS = {"Auto (edge head if the model has one)": "auto", "None: touching roofs stay one": "cc",
          "Watershed (no training needed)": "watershed"}


def find_models():
    """name -> (checkpoint, task, key for models/onnx/<key>.int8.onnx)."""
    m = {}
    if (BASE / "inria_unet.pt").exists():
        m["Buildings · hackathon U-Net (old)"] = (BASE / "inria_unet.pt", "inria", "inria_e1_hackathon_unet")
    if (BASE / "uavid_unet.pt").exists():
        m["Drone scene · hackathon U-Net (old)"] = (BASE / "uavid_unet.pt", "uavid", "uavid_e1_hackathon_unet")
    for p in sorted(NEW.glob("*/best.pt")):
        task = "inria" if p.parent.name.startswith("inria") else "uavid"
        label = ("Buildings" if task == "inria" else "Drone scene") + " · " + p.parent.name + " (new)"
        m[label] = (p, task, p.parent.name)
    return m


MODELS = find_models()
_cache = {}


def get(name, engine):
    if (name, engine) not in _cache:
        path, task, key = MODELS[name]
        model, info = load_model(path, "cpu")
        int8 = ONNX / f"{key}.int8.onnx"
        used = engine
        if engine == "onnx" and int8.exists():
            from ml.export_onnx import OnnxModel
            model = OnnxModel(int8)
        else:
            used = "pytorch"  # not exported; fall back
        thr = 0.5
        res = path.parent / "results.json"
        if res.exists():  # the threshold tuned on the validation set
            thr = json.loads(res.read_text()).get("val", {}).get("best_threshold_plain", 0.5)
        _cache[(name, engine)] = (model, info, task, thr, used)
    return _cache[(name, engine)]


def resize_for(img, task, gsd):
    """Bring the image to the scale the model was trained at, capped at MAX_SIDE px.
    -> (image, its ground resolution, resize factor)"""
    h, w = img.shape[:2]
    f = gsd / 0.3 if task == "inria" else min(1.0, 1920 / max(h, w))
    if max(h, w) * f > MAX_SIDE:
        f = MAX_SIDE / max(h, w)
    if abs(f - 1) > 0.02:
        img = cv2.resize(img, (max(32, int(w * f)), max(32, int(h * f))),
                         interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
    else:
        f = 1.0
    return img, gsd / f, f


def read_geotiff(path):
    """-> (RGB uint8 image, affine transform, CRS, metres per pixel or None)"""
    import rasterio
    with rasterio.open(path) as src:
        bands = src.read(list(range(1, min(3, src.count) + 1)))
        tr, crs = src.transform, src.crs
    if bands.shape[0] == 1:
        bands = np.repeat(bands, 3, 0)
    img = np.moveaxis(bands, 0, -1)
    if img.dtype != np.uint8:  # stretch 16-bit or float imagery to 0-255
        lo, hi = np.percentile(img, (1, 99))
        img = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    gsd = abs(tr.a) if (crs is not None and crs.is_projected) else None
    return np.ascontiguousarray(img), tr, crs, gsd


def to_geojson(lab, gsd, scale, geo, model_name):
    """Buildings as polygons. With a GeoTIFF the coordinates are longitude / latitude;
    otherwise metres from the image's top-left corner (x east, y north)."""
    from affine import Affine
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    if geo:
        tr = geo["transform"] * Affine.scale(1 / scale)
    else:
        tr = Affine(gsd, 0, 0, 0, -gsd, 0)
    areas = np.bincount(lab.ravel())
    feats = []
    for geom, v in shapes(lab.astype(np.int32), mask=lab > 0, transform=tr, connectivity=8):
        if geo and geo["crs"] is not None:
            geom = transform_geom(geo["crs"], "EPSG:4326", geom)
        feats.append({"type": "Feature", "geometry": geom,
                      "properties": {"building": int(v), "area_m2": round(float(areas[int(v)]) * gsd ** 2, 1),
                                     "model": model_name}})
    fc = {"type": "FeatureCollection", "features": feats,
          "properties": {"coordinates": "WGS84 lon/lat" if geo and geo["crs"] is not None
                         else "metres from the image's top-left corner (y up)"}}
    f = Path(tempfile.mkdtemp()) / "buildings.geojson"
    f.write_text(json.dumps(fc), encoding="utf-8")
    return str(f)


def run_one(name, img, gsd, tta, engine="pytorch", split="auto", geo=None):
    """-> (overlay image, summary markdown, GeoJSON path or None)"""
    model, info, task, thr, used = get(name, engine)
    work, work_gsd, f = resize_for(img, task, gsd)
    flips = (("h", "v", "hv") if task == "inria" else ("h",)) if tta else ()
    t0 = time.time()
    prob = predict_probs(model, work, info["num_classes"], overlap=128, batch=4, tta=flips)
    secs = time.time() - t0
    timing = f"{secs:.1f} s on CPU ({'ONNX int8' if used == 'onnx' else 'PyTorch'}{', TTA' if tta else ''})"
    if task == "inria":
        method = split if split != "auto" else ("edge" if prob.shape[0] > 1 else "cc")
        if method == "edge" and prob.shape[0] < 2:
            method = "cc"
        min_px = max(1, int(round(MIN_M2 / work_gsd ** 2)))
        lab = instances.split(method, prob, thr, min_px)
        overlay = work.copy()
        roof = lab > 0
        overlay[roof] = (0.5 * overlay[roof] + 0.5 * np.array([255, 60, 40])).astype(np.uint8)
        from skimage.segmentation import find_boundaries
        overlay[find_boundaries(lab, mode="inner")] = (255, 230, 0)  # each building's own outline
        txt = (f"**{int(lab.max())} buildings** (≥ {MIN_M2} m², split: {method}) · built-up area "
               f"**{roof.sum() * work_gsd ** 2:,.0f} m²** ({100 * roof.mean():.1f}% of image) · "
               f"threshold {thr:.2f} · {timing}")
        return overlay, txt, to_geojson(lab, work_gsd, f, geo, name)
    lab = labels_from_probs(prob)
    overlay = (0.45 * work + 0.55 * uavid.colourise(lab)).astype(np.uint8)
    share = np.bincount(lab.ravel(), minlength=8) / lab.size
    txt = " · ".join(f"{c} {100 * s:.1f}%" for c, s in zip(uavid.CLASSES, share) if s > 0.002) + f" · {timing}"
    return overlay, txt, None


def compare(img, geotiff, left, right, gsd, tta, fast, split):
    geo = None
    if geotiff is not None:
        img, tr, crs, g = read_geotiff(geotiff if isinstance(geotiff, str) else geotiff.name)
        geo = {"transform": tr, "crs": crs}
        gsd = g or gsd
    if img is None:
        raise gr.Error("Upload an image first.")
    outs = []
    for name in (left, right):
        if not name:
            outs += [None, "", None]
            continue
        outs += list(run_one(name, img, gsd, tta, "onnx" if fast else "pytorch", SPLITS[split], geo))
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
# the best new model (chosen by ml/report.py) goes first, so it is the default
new.sort(key=lambda n: not any(b in n for b in _best.values()))

with gr.Blocks(title="CadastraAI demo") as app:
    gr.Markdown("# CadastraAI · buildings and land cover from aerial imagery\n"
                "Deep-learning segmentation for cadastral mapping. Compare the hackathon model with the retrained one.")
    with gr.Tab("Try it"):
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(type="numpy", label="Aerial or drone image")
                geotiff = gr.File(label="…or a GeoTIFF (the GeoJSON then has map coordinates)",
                                  file_types=[".tif", ".tiff"])
                left = gr.Dropdown(names, value=old[0] if old else None, label="Left model")
                right = gr.Dropdown(names, value=new[0] if new else (names[1] if len(names) > 1 else None), label="Right model")
                gsd = gr.Slider(0.05, 1.0, value=0.3, step=0.05, label="Ground resolution (metres per pixel; buildings only)")
                split = gr.Radio(list(SPLITS), value=list(SPLITS)[0], label="Separating touching buildings")
                tta = gr.Checkbox(False, label="Test-time augmentation (slower, a little more accurate)")
                fast = gr.Checkbox(False, label="Fast CPU engine (ONNX Runtime, int8)",
                                   interactive=any(ONNX.glob("*.int8.onnx")))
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
                with gr.Row():
                    g1 = gr.File(label="Left buildings (GeoJSON)")
                    g2 = gr.File(label="Right buildings (GeoJSON)")
                gr.Markdown(legend_md())
        btn.click(compare, [img, geotiff, left, right, gsd, tta, fast, split], [o1, t1, g1, o2, t2, g2])
    with gr.Tab("Results"):
        gr.Markdown(results_md())
        for fig in sorted((ROOT / "results" / "figures").glob("*.png")):
            gr.Image(str(fig), label=fig.stem)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7860)
