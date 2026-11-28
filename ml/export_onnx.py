"""Export models to ONNX, quantise them to 8-bit integers, and time them on this CPU (v2, item 3).

A laptop demo runs on CPU. ONNX Runtime runs the same network with a CPU-tuned engine;
int8 quantisation stores weights as 8-bit integers instead of 32-bit floats (4x smaller)
and uses integer arithmetic. Both are only worth it if the masks stay the same, so the
benchmark also reports how closely each engine's output agrees with PyTorch's.

    python -m ml.export_onnx            -> models/onnx/*.onnx, results/onnx_benchmark.json
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .infer import labels_from_probs, predict_probs
from .models import load_model

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "onnx"
WINDOW = 512


class OnnxModel:
    """Callable like a torch module (tensor in, tensor out), so predict_probs runs unchanged."""

    def __init__(self, path, threads=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def __call__(self, x):
        return torch.from_numpy(self.sess.run(None, {self.name: x.detach().cpu().numpy().astype(np.float32)})[0])

    def eval(self):
        return self


def export(ckpt, name):
    """-> (fp32 path, int8 path)"""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    OUT.mkdir(parents=True, exist_ok=True)
    model, info = load_model(ckpt, "cpu")
    fp32, int8 = OUT / f"{name}.onnx", OUT / f"{name}.int8.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, WINDOW, WINDOW), str(fp32), input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    return fp32, int8, info


def agreement(task, ref, other, thr):
    a = labels_from_probs(ref, thr, binary=task == "inria")
    b = labels_from_probs(other, thr, binary=task == "inria")
    if task == "inria":  # IoU of the two building masks
        return float(((a == 1) & (b == 1)).sum() / max(((a == 1) | (b == 1)).sum(), 1))
    return float((a == b).mean())  # share of pixels given the same class


def benchmark(models, samples, size=1024, repeats=2):
    rows = []
    for name, (ckpt, task) in models.items():
        fp32, int8, info = export(ckpt, name)
        nc = info["num_classes"]
        thr = 0.5
        res_file = Path(ckpt).parent / "results.json"
        if res_file.exists():
            thr = json.loads(res_file.read_text()).get("val", {}).get("best_threshold_plain", 0.5)
        engines = {"pytorch_fp32": load_model(ckpt, "cpu")[0], "onnx_fp32": OnnxModel(fp32), "onnx_int8": OnnxModel(int8)}
        imgs = [np.array(Image.open(s).convert("RGB").resize((size, size))) for s in samples[task]]
        probs, secs = {}, {}
        for e, m in engines.items():
            predict_probs(m, imgs[0][:WINDOW, :WINDOW], nc, overlap=128, batch=4)  # warm-up
            t0 = time.time()
            for _ in range(repeats):
                probs[e] = [predict_probs(m, im, nc, overlap=128, batch=4) for im in imgs]
            secs[e] = (time.time() - t0) / (repeats * len(imgs))
        row = {"model": name, "task": task, "image_px": f"{size}x{size}", "images": len(imgs),
               "size_mb": {"pytorch_fp32": round(Path(ckpt).stat().st_size / 2 ** 20, 1),
                           "onnx_fp32": round(fp32.stat().st_size / 2 ** 20, 1),
                           "onnx_int8": round(int8.stat().st_size / 2 ** 20, 1)},
               "seconds_per_image": {e: round(s, 2) for e, s in secs.items()},
               "speedup_vs_pytorch": {e: round(secs["pytorch_fp32"] / s, 2) for e, s in secs.items()},
               "agreement_with_pytorch": {e: round(float(np.mean([agreement(task, r, o, thr) for r, o in
                                                                   zip(probs["pytorch_fp32"], probs[e])])), 4)
                                          for e in engines},
               "agreement_measure": "IoU between building masks" if task == "inria" else "share of pixels with the same class"}
        print(json.dumps(row))
        rows.append(row)
    return rows


def main():
    new, base = ROOT / "models" / "new", ROOT / "models" / "baseline"
    best = json.loads((ROOT / "results" / "best_models.json").read_text())
    models = {"inria_e1_hackathon_unet": (base / "inria_unet.pt", "inria"),
              "uavid_e1_hackathon_unet": (base / "uavid_unet.pt", "uavid")}
    for task, exp in best.items():  # stored without the task prefix, e.g. "e3_segformer_b2"
        exp = exp if exp.startswith(task) else f"{task}_{exp}"
        models[exp] = (new / exp / "best.pt", task)
    s = sorted((ROOT / "demo" / "samples").glob("*.jpg"))
    samples = {"inria": [p for p in s if p.name.startswith("inria")], "uavid": [p for p in s if p.name.startswith("uavid")]}
    rows = benchmark(models, samples)
    import os
    out = {"cpu_threads": torch.get_num_threads(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""), "rows": rows}
    (ROOT / "results" / "onnx_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
