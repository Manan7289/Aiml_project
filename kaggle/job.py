"""Runs inside a Kaggle kernel. kaggle/push.py prepends two variables to this file:
    BUNDLE  base64 zip of the ml/ package
    JOB     dict describing what to run
so each kernel is one self-contained script and the code that ran is saved with it.
"""
import base64
import io
import json
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

SRC = Path("/kaggle/working/src")
OUT = Path("/kaggle/working/out")
DATA = Path("/tmp/data")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def setup():
    SRC.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall(SRC)  # noqa: F821
    sys.path.insert(0, str(SRC))
    try:
        import segmentation_models_pytorch  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch==0.5.0"], check=True)
    import torch
    log("torch", torch.__version__, "cuda", torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")


def find_input(filename):
    hits = sorted(Path("/kaggle/input").rglob(filename))
    return hits[0] if hits else None


def run_train_eval(job):
    from ml import configs
    from ml.evaluate import evaluate_checkpoint
    from ml.train import train
    cfg = configs.get(job["exp"])
    cfg.update(job.get("overrides", {}))
    out = OUT / cfg["name"]
    root = DATA / cfg["task"]
    resume = find_input("last.pt") if job.get("resume") else None
    best_path, best = train(cfg, root, out, resume_from=resume, log=log)
    log(f"training done, best val {best:.4f}; evaluating on test")
    evaluate_checkpoint(best_path, cfg["task"], root, out / "results.json", tta=tuple(cfg["tta"]),
                        samples_dir=out / "samples", log=log, name=cfg["name"])
    hist = json.loads((out / "history.json").read_text())
    if hist.get("done"):
        (out / "last.pt").unlink(missing_ok=True)  # optimizer state is not needed once finished


def run_baselines(job):
    from ml import configs
    from ml.evaluate import evaluate_checkpoint
    for name, b in configs.BASELINES.items():
        if job.get("task") and b["task"] != job["task"]:
            continue
        ck = find_input(b["file"])
        if ck is None:
            log(f"missing {b['file']} in /kaggle/input; skipping {name}")
            continue
        log(f"== {name}")
        evaluate_checkpoint(ck, b["task"], DATA / b["task"], OUT / name / "results.json", tta=tuple(b["tta"]),
                            samples_dir=OUT / name / "samples", log=log, name=name)


def run_classical(job):
    from ml.classical import run
    for task in job.get("tasks", ["inria", "uavid"]):
        log(f"== RandomForest on {task}")
        run(task, DATA / task, OUT / f"{task}_e0_random_forest" / "results.json", log=log)


def run_study(job):
    """E7: every model of one task on the same test images (ml/study.py). Checkpoints come
    from the baseline-weights dataset (E1) and the training kernels' outputs (E2-E6)."""
    from ml import configs
    from ml.study import run
    task = job["task"]
    paths = {}
    base = {"inria": "inria_unet.pt", "uavid": "uavid_unet.pt"}[task]
    if find_input(base):
        paths["e1"] = find_input(base)
    for exp in configs.EXPERIMENTS:
        if not exp.startswith(task) or "e2a" in exp:
            continue
        hits = sorted(Path("/kaggle/input").rglob(f"{exp}/best.pt"))
        if hits:
            paths[exp.split("_")[1]] = hits[0]
    log("checkpoints:", {k: str(v) for k, v in paths.items()})
    run(task, paths, DATA / task, OUT / f"study_{task}.json", log=log)


if __name__ == "__main__":
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "job.json").write_text(json.dumps(JOB, indent=2))  # noqa: F821
    try:
        {"train_eval": run_train_eval, "baselines": run_baselines, "classical": run_classical,
         "study": run_study}[JOB["kind"]](JOB)  # noqa: F821
        log("JOB OK")
    except Exception:
        traceback.print_exc()
        (OUT / "FAILED.txt").write_text(traceback.format_exc())
        raise
