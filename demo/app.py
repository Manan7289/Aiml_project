"""CadastraAI live demo (laptop CPU, works offline).

    .venv\\Scripts\\python demo\\app.py        then open http://127.0.0.1:7860

Two tasks, each in its own tab so a model is never run on the wrong kind of image:
  Buildings    nadir aerial / satellite imagery (or a GeoTIFF): building footprints, each
               building separated, counted and measured, downloadable as GeoJSON / CSV
  Drone scene  oblique drone frames: 8 land-cover classes and their shares
Each tab compares the hackathon model with a retrained one on a drag slider.
"""
import csv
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
from ml.models import count_params, load_model  # noqa: E402
from ml.preprocess import auto_levels  # noqa: E402

MAX_SIDE = 2048
NEW = ROOT / "models" / "new"
BASE = ROOT / "models" / "baseline"
ONNX = ROOT / "models" / "onnx"
MIN_M2 = 15  # ignore specks smaller than a garden shed
SPLITS = {"Auto (edge head if the model has one)": "auto", "Watershed (splits at narrow joins)": "watershed",
          "None (touching roofs stay one)": "cc"}
ROOF, OUTLINE = np.array([255, 60, 40]), (255, 230, 0)


# ------------------------------------------------------------------ models
OLD = "E1 hackathon U-Net (old)"


def find_models():
    """{task: {label: (checkpoint, key for models/onnx/<key>.int8.onnx)}}"""
    m = {"inria": {}, "uavid": {}}
    for task in m:
        if (BASE / f"{task}_unet.pt").exists():
            m[task][OLD] = (BASE / f"{task}_unet.pt", f"{task}_e1_hackathon_unet")
    for p in sorted(NEW.glob("*/best.pt")):
        task, exp = p.parent.name.split("_", 1)
        m[task][pretty(exp) + " (new)"] = (p, p.parent.name)
    return m


def pretty(exp):
    """e6_segformer_b4_edge_alldata -> 'E6 SegFormer-B4 + edge head, all tiles'"""
    code, rest = exp.split("_", 1)
    words = {"segformer_b2": "SegFormer-B2", "segformer_b4": "SegFormer-B4", "unet_r34": "U-Net R34",
             "_edge": " + edge head", "_alldata": ", all tiles", "_samedata": ", old data"}
    for k, v in words.items():
        rest = rest.replace(k, v)
    return f"{code.upper()} {rest}"


def results_for(task, path):
    """results.json of a model: next to the checkpoint, or (hackathon models) from the Kaggle re-scoring run."""
    for f in (path.parent / "results.json",
              ROOT / "results" / "kaggle" / "baselines" / "out" / f"{task}_e1_hackathon_unet_r34" / "results.json"):
        if f.exists() and (f.parent.name.startswith(task) or f.parent == path.parent):
            return json.loads(f.read_text())
    return {}


MODELS = find_models()
_cache = {}
_bench = ROOT / "results" / "onnx_benchmark.json"
ENGINES = {r["model"]: r.get("recommended", "onnx_fp32")
           for r in (json.loads(_bench.read_text())["rows"] if _bench.exists() else [])}
_best_file = ROOT / "results" / "best_models.json"
BEST = json.loads(_best_file.read_text()) if _best_file.exists() else {}


def names_for(task):
    """Old model first, then new ones with the best (chosen on validation) first."""
    best = pretty(BEST[task]) if task in BEST else "-"
    # buildings: the demo counts buildings, so a model with an edge head (E5: count within 1% on test,
    # against -16% without) is the default; its pixel score ties the val-chosen best model
    return sorted(MODELS[task], key=lambda n: ("(old)" not in n, "edge head" not in n, not n.startswith(best), n))


def model_card(task, name):
    if not name:
        return ""
    path, _ = MODELS[task][name]
    r = results_for(task, path)
    key = "tta@val_threshold" if task == "inria" else "tta"
    o = r.get("test", {}).get(key, {}).get("overall", {})
    score = o.get("iou") if task == "inria" else o.get("miou")
    model, info = load_model(path, "cpu")
    bits = [f"{info['arch']} / {info['encoder']}", f"{count_params(model) / 1e6:.1f} M parameters"]
    if score is not None:
        bits.append(f"test {'IoU' if task == 'inria' else 'mIoU'} **{score:.3f}**")
    if info.get("edge_head"):
        bits.append("edge head")
    return " · ".join(bits)


def get(task, name, engine):
    if (task, name, engine) not in _cache:
        path, key = MODELS[task][name]
        model, info = load_model(path, "cpu")
        used = "pytorch"
        if engine == "onnx":  # the engine ml/export_onnx.py measured fastest without changing the masks
            rec = ENGINES.get(key, "onnx_fp32")
            f = ONNX / {"onnx_fp32": f"{key}.onnx", "onnx_int8_static": f"{key}.int8.onnx",
                        "onnx_int8_dynamic": f"{key}.int8dyn.onnx"}.get(rec, f"{key}.onnx")
            if rec != "pytorch_fp32" and f.exists():
                from ml.export_onnx import OnnxModel
                model, used = OnnxModel(f), {"onnx_fp32": "ONNX fp32", "onnx_int8_static": "ONNX int8"}.get(rec, rec)
        # the threshold tuned on the validation set (0.5 if none was recorded)
        thr = results_for(task, path).get("val", {}).get("best_threshold_plain", 0.5)
        _cache[(task, name, engine)] = (model, info, thr, used)
    return _cache[(task, name, engine)]


# ------------------------------------------------------------------ input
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


# ------------------------------------------------------------------ analysis
def analyse(task, name, img, gsd=0.3, tta=False, engine="pytorch", split="auto", colour_fix=False):
    model, info, thr, used = get(task, name, engine)
    work, work_gsd, f = resize_for(img, task, gsd)
    x = auto_levels(work) if colour_fix else work
    flips = (("h", "v", "hv") if task == "inria" else ("h",)) if tta else ()
    t0 = time.time()
    prob = predict_probs(model, x, info["num_classes"], overlap=128, batch=4, tta=flips)
    r = {"name": name, "task": task, "work": work, "prob": prob, "gsd": work_gsd, "scale": f, "thr": thr,
         "secs": time.time() - t0, "engine": used, "tta": tta}
    if task == "inria":
        method = split if split != "auto" else ("edge" if prob.shape[0] > 1 else "cc")
        if method == "edge" and prob.shape[0] < 2:
            method = "cc"
        r["method"] = method
        r["lab"] = instances.split(method, prob, thr, max(1, int(round(MIN_M2 / work_gsd ** 2))))
    else:
        r["lab"] = labels_from_probs(prob)
    return r


def outline_polys(r, straighten):
    from ml.postprocess import polygons, regularise
    return regularise(r["lab"], r["gsd"]) if straighten else polygons(r["lab"])


def render(r, view="Result", polys=None):
    work = r["work"]
    if view == "Confidence":  # sequential single-hue ramp: white (sure: no) -> deep blue (sure: yes)
        p = r["prob"][0] if r["task"] == "inria" else r["prob"].max(0)
        ramp = np.stack([255 - 225 * p, 255 - 170 * p, 255 - 40 * p], -1)
        return (0.35 * work + 0.65 * ramp).astype(np.uint8)
    if r["task"] == "uavid":
        return (0.45 * work + 0.55 * uavid.colourise(r["lab"])).astype(np.uint8)
    out = work.copy()
    roof = r["lab"] > 0
    out[roof] = (0.5 * out[roof] + 0.5 * ROOF).astype(np.uint8)
    if polys is not None:  # draw the (possibly straightened) outlines that will be exported
        for p in polys.values():
            pts = np.array(p.exterior.coords, dtype=np.float32)
            cv2.polylines(out, [np.round(pts).astype(np.int32)], True, OUTLINE, 1, cv2.LINE_AA)
    return out


def summary(r):
    eng = f"{r['secs']:.1f} s on CPU, {'PyTorch' if r['engine'] == 'pytorch' else r['engine']}{' + TTA' if r['tta'] else ''}"
    if r["task"] == "inria":
        roof = r["lab"] > 0
        return (f"### {int(r['lab'].max())} buildings\n"
                f"built-up **{roof.sum() * r['gsd'] ** 2:,.0f} m²** ({100 * roof.mean():.1f}% of the image) · "
                f"split: {r['method']} · threshold {r['thr']:.2f} · {eng}")
    share = np.bincount(r["lab"].ravel(), minlength=8) / r["lab"].size
    top = sorted(zip(uavid.CLASSES, share), key=lambda t: -t[1])[:3]
    return "### " + ", ".join(f"{c} {100 * s:.0f}%" for c, s in top) + f"\n{eng}"


def building_rows(r, polys):
    rows = []
    g2 = r["gsd"] ** 2
    for k, p in sorted(polys.items(), key=lambda kv: -kv[1].area):
        rect = p.minimum_rotated_rectangle
        rows.append([k, round(p.area * g2, 1), round(p.length * r["gsd"], 1),
                     "rectangular" if rect.area and p.area / rect.area > 0.97 else "irregular"])
    return rows


def write_exports(r, polys, geo, model_name):
    """GeoJSON (lon/lat with a GeoTIFF, else metres from the image corner) and a CSV table."""
    from affine import Affine
    from rasterio.warp import transform_geom
    from shapely.affinity import affine_transform
    from shapely.geometry import mapping
    tr = geo["transform"] * Affine.scale(1 / r["scale"]) if geo else Affine(r["gsd"], 0, 0, 0, -r["gsd"], 0)
    feats = []
    for k, p in polys.items():
        g = mapping(affine_transform(p, [tr.a, tr.b, tr.d, tr.e, tr.c, tr.f]))
        if geo and geo["crs"] is not None:
            g = transform_geom(geo["crs"], "EPSG:4326", g)
        feats.append({"type": "Feature", "geometry": g,
                      "properties": {"building": k, "area_m2": round(p.area * r["gsd"] ** 2, 1), "model": model_name}})
    d = Path(tempfile.mkdtemp())
    gj = d / f"buildings_{r['name'].split(' ')[0]}.geojson"
    gj.write_text(json.dumps({"type": "FeatureCollection", "features": feats,
                              "properties": {"coordinates": "WGS84 lon/lat" if geo and geo["crs"] is not None
                                             else "metres from the image's top-left corner (y up)"}}), encoding="utf-8")
    cs = d / f"buildings_{r['name'].split(' ')[0]}.csv"
    with cs.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["building", "area_m2", "perimeter_m", "shape"])
        w.writerows(building_rows(r, polys))
    return str(gj), str(cs)


def run_one(task, name, img, gsd, tta, engine="pytorch", split="auto", geo=None, straighten=True, colour_fix=False):
    """One model, no UI (report/demo_figure.py): -> (overlay, summary markdown, GeoJSON path or None)."""
    r = analyse(task, name, img, gsd, tta, engine, split, colour_fix)
    if r["task"] != "inria":
        return render(r), summary(r), None
    polys = outline_polys(r, straighten)
    return render(r, polys=polys), summary(r), write_exports(r, polys, geo, name)[0]


# ------------------------------------------------------------------ UI callbacks
def buildings(img, geotiff, left, right, gsd, split, tta, fast, colour_fix, straighten, view):
    geo = None
    if geotiff is not None:
        img, tr, crs, g = read_geotiff(geotiff if isinstance(geotiff, str) else geotiff.name)
        geo = {"transform": tr, "crs": crs}
        gsd = g or gsd
    if img is None:
        raise gr.Error("Add an image first: upload one, pick a sample, or drop a GeoTIFF.")
    out = {}
    for side, name in (("L", left), ("R", right)):
        r = analyse("inria", name, img, gsd, tta, "onnx" if fast else "pytorch", SPLITS[split], colour_fix)
        polys = outline_polys(r, straighten)
        out[side] = (r, polys, write_exports(r, polys, geo, name))
    (rl, pl, el), (rr, pr, er) = out["L"], out["R"]
    if rl["work"].shape != rr["work"].shape:
        raise gr.Error("The two models resized the image differently; pick models of the same task.")
    return ((render(rl, view, pl), render(rr, view, pr)), summary(rl), summary(rr),
            building_rows(rr, pr)[:200], [el[0], el[1], er[0], er[1]])


def scene(img, left, right, tta, fast, colour_fix, view):
    if img is None:
        raise gr.Error("Add a drone image first: upload one or pick a sample.")
    rl = analyse("uavid", left, img, 0.3, tta, "onnx" if fast else "pytorch", colour_fix=colour_fix)
    rr = analyse("uavid", right, img, 0.3, tta, "onnx" if fast else "pytorch", colour_fix=colour_fix)
    sl = np.bincount(rl["lab"].ravel(), minlength=8) / rl["lab"].size
    sr = np.bincount(rr["lab"].ravel(), minlength=8) / rr["lab"].size
    rows = [[c, f"{100 * a:.1f}%", f"{100 * b:.1f}%"] for c, a, b in zip(uavid.CLASSES, sl, sr)]
    return (render(rl, view), render(rr, view)), summary(rl), summary(rr), rows


# ------------------------------------------------------------------ layout
def legend_md():
    return " ".join(
        f"<span style='background:rgb{tuple(int(v) for v in uavid.PALETTE[i])};color:white;padding:2px 8px;"
        f"border-radius:4px;margin-right:4px'>{c}</span>" for i, c in enumerate(uavid.CLASSES))


def results_md():
    p = ROOT / "results" / "summary.md"
    return p.read_text(encoding="utf-8") if p.exists() else "_No results yet (results/summary.md)._"


HOW = """
**What happens to an image**

1. **Rescale** to the ground resolution the model learned (0.3 m per pixel for buildings; drone frames at most 1920 px wide).
   Optional **auto colour correction** stretches each colour channel, which helps on dark or hazy imagery.
2. **Sliding window**: the image is cut into overlapping 512 px windows; each window's prediction is weighted
   by a smooth taper so the seams vanish. **TTA** also averages flipped copies.
3. **Buildings**: the probability map is thresholded (threshold tuned on validation images), touching roofs are
   separated (edge head or watershed), and each building's outline can be **straightened** into the
   map-style polygon a surveyor would draw.
4. **Export**: polygons with their areas as **GeoJSON** (opens in QGIS / ArcGIS; real coordinates when the
   upload is a GeoTIFF) and **CSV**.

Models were trained on Inria Aerial (5 cities) and UAVid (drone flights); test images were never used for
training. Scores and confidence intervals are in the Results tab and the project report.
"""

CSS = """
.gradio-container {max-width: 1320px !important}
#hdr h1 {margin-bottom: 0}
.card {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 10px 14px}
"""

samples = sorted((ROOT / "demo" / "samples").glob("*.jpg"))
s_inria = [str(p) for p in samples if p.name.startswith("inria")]
s_uavid = [str(p) for p in samples if p.name.startswith("uavid")]
fast_ok = any(ONNX.glob("*.onnx"))

with gr.Blocks(title="CadastraAI demo") as app:
    gr.Markdown("# CadastraAI\nBuilding footprints and land cover from aerial and drone imagery, for cadastral "
                "mapping. Drag the slider to compare the hackathon model (left) with a retrained one (right).",
                elem_id="hdr")
    with gr.Tab("Buildings"):
        bn = names_for("inria")
        with gr.Row():
            with gr.Column(scale=4, min_width=320):
                with gr.Tab("Image"):
                    b_img = gr.Image(type="numpy", label="Aerial or satellite image (straight down)", height=300)
                    if s_inria:
                        gr.Examples(s_inria, inputs=b_img, label="Samples (validation tiles, not used for training)")
                with gr.Tab("GeoTIFF"):
                    b_geo = gr.File(label="GeoTIFF: outlines are exported in longitude / latitude",
                                    file_types=[".tif", ".tiff"])
                b_left = gr.Dropdown(bn, value=bn[0] if bn else None, label="Left model")
                b_lcard = gr.Markdown(model_card("inria", bn[0]) if bn else "", elem_classes="card")
                b_right = gr.Dropdown(bn, value=bn[1] if len(bn) > 1 else None, label="Right model")
                b_rcard = gr.Markdown(model_card("inria", bn[1]) if len(bn) > 1 else "", elem_classes="card")
                with gr.Accordion("Settings", open=False):
                    b_gsd = gr.Slider(0.05, 1.0, value=0.3, step=0.05, label="Ground resolution (m per pixel)",
                                      info="Read from the file for a GeoTIFF")
                    b_split = gr.Radio(list(SPLITS), value=list(SPLITS)[0], label="Separating touching buildings")
                    b_straight = gr.Checkbox(True, label="Straighten outlines (map-style polygons)")
                    b_colour = gr.Checkbox(False, label="Auto colour correction (dark or hazy imagery)")
                    b_tta = gr.Checkbox(False, label="Test-time augmentation (about 4x slower, slightly more accurate)")
                    b_fast = gr.Checkbox(False, label="Fast CPU engine (ONNX Runtime; int8 where it keeps the masks)", interactive=fast_ok,
                                         info=None if fast_ok else "Run python -m ml.export_onnx first")
                b_btn = gr.Button("Find buildings", variant="primary", size="lg")
            with gr.Column(scale=7):
                b_view = gr.Radio(["Result", "Confidence"], value="Result", label="Show", container=False)
                b_slider = gr.ImageSlider(label="Left model  |  Right model", type="numpy", max_height=620)
                with gr.Row():
                    b_lsum = gr.Markdown(elem_classes="card")
                    b_rsum = gr.Markdown(elem_classes="card")
                with gr.Accordion("Buildings found by the right model", open=False):
                    b_table = gr.Dataframe(headers=["building", "area m²", "perimeter m", "shape"], wrap=True,
                                           max_height=260)
                b_files = gr.File(label="Downloads: GeoJSON + CSV (left model, then right model)", file_count="multiple")
        b_left.change(lambda n: model_card("inria", n), b_left, b_lcard)
        b_right.change(lambda n: model_card("inria", n), b_right, b_rcard)
        b_btn.click(buildings, [b_img, b_geo, b_left, b_right, b_gsd, b_split, b_tta, b_fast, b_colour, b_straight, b_view],
                    [b_slider, b_lsum, b_rsum, b_table, b_files])
    with gr.Tab("Drone scene"):
        un = names_for("uavid")
        with gr.Row():
            with gr.Column(scale=4, min_width=320):
                u_img = gr.Image(type="numpy", label="Drone image (oblique view)", height=300)
                if s_uavid:
                    gr.Examples(s_uavid, inputs=u_img, label="Samples (validation flights, not used for training)")
                u_left = gr.Dropdown(un, value=un[0] if un else None, label="Left model")
                u_lcard = gr.Markdown(model_card("uavid", un[0]) if un else "", elem_classes="card")
                u_right = gr.Dropdown(un, value=un[1] if len(un) > 1 else None, label="Right model")
                u_rcard = gr.Markdown(model_card("uavid", un[1]) if len(un) > 1 else "", elem_classes="card")
                with gr.Accordion("Settings", open=False):
                    u_colour = gr.Checkbox(False, label="Auto colour correction (dark or hazy imagery)")
                    u_tta = gr.Checkbox(False, label="Test-time augmentation (about 2x slower)")
                    u_fast = gr.Checkbox(False, label="Fast CPU engine (ONNX Runtime; int8 where it keeps the masks)", interactive=fast_ok)
                u_btn = gr.Button("Map the scene", variant="primary", size="lg")
            with gr.Column(scale=7):
                u_view = gr.Radio(["Result", "Confidence"], value="Result", label="Show", container=False)
                u_slider = gr.ImageSlider(label="Left model  |  Right model", type="numpy", max_height=620)
                gr.Markdown(legend_md())
                with gr.Row():
                    u_lsum = gr.Markdown(elem_classes="card")
                    u_rsum = gr.Markdown(elem_classes="card")
                u_table = gr.Dataframe(headers=["class", "left model", "right model"], label="Share of the image")
        u_left.change(lambda n: model_card("uavid", n), u_left, u_lcard)
        u_right.change(lambda n: model_card("uavid", n), u_right, u_rcard)
        u_btn.click(scene, [u_img, u_left, u_right, u_tta, u_fast, u_colour, u_view], [u_slider, u_lsum, u_rsum, u_table])
    with gr.Tab("Results"):
        gr.Markdown(results_md())
        figs = sorted((ROOT / "results" / "figures").glob("*.png"))
        if figs:
            gr.Gallery([(str(f), f.stem.replace("_", " ")) for f in figs], columns=2, height="auto", label="Figures")
    with gr.Tab("How it works"):
        with gr.Row():
            gr.Markdown(HOW)
            wf = ROOT / "report" / "figures" / "diagram_workflow.png"
            if wf.exists():
                gr.Image(str(wf), show_label=False)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=7860, theme=gr.themes.Soft(primary_hue="orange"), css=CSS)
