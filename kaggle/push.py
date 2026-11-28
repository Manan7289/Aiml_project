"""Build and push one Kaggle job, check status, or fetch outputs.

    python kaggle/push.py push inria_e2_unet_r34                # train + evaluate an experiment
    python kaggle/push.py push baselines                         # re-score the hackathon weights (E1)
    python kaggle/push.py push classical                         # RandomForest baseline (E0, CPU)
    python kaggle/push.py push study_inria                       # E7: ensembles, multi-scale, buildings
    python kaggle/push.py status
    python kaggle/push.py fetch                                  # download finished outputs to results/kaggle/

Uses the one working Kaggle token on this machine (~/.kaggle/access_token). A second account was
planned but its token was never installed, so that option was removed.
Kernels are private. Nothing secret is written into the kernel.
"""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build" / "kaggle"
STATE = ROOT / "kaggle" / "jobs.json"  # which job runs under which account
WEIGHTS_DATASET = "cadastrai-baseline-weights"

sys.path.insert(0, str(ROOT))
from ml import configs  # noqa: E402


def env_for(account):
    return dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")  # Kaggle logs contain non-ASCII


def kaggle(args, account="me", check=True):
    r = subprocess.run(["kaggle", *args], env=env_for(account), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "outdated" not in l)
    if check and r.returncode:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def username(account):
    for line in kaggle(["config", "view"], account).splitlines():
        if "username" in line:
            return line.split(":", 1)[1].strip()
    raise SystemExit(f"no Kaggle username for account '{account}'")


def bundle():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((ROOT / "ml").rglob("*.py")):
            z.write(p, p.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def job_spec(name):
    if name in configs.EXPERIMENTS:
        return {"kind": "train_eval", "exp": name}, True
    if name.startswith("baselines"):
        return {"kind": "baselines", "task": name.split("_")[1] if "_" in name else None}, True
    if name == "classical":
        return {"kind": "classical", "tasks": ["inria", "uavid"]}, False
    if name.startswith("study_"):
        return {"kind": "study", "task": name.split("_", 1)[1]}, True
    raise SystemExit(f"unknown job {name}")


def slug(name):
    return "cadastrai-" + name.replace("_", "-")


def kernel_sources(job, resume_from_kernel):
    if job["kind"] == "study":  # the finished training kernels of this task, whose outputs hold best.pt
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        done = []
        for n, s in state.items():  # only finished runs: a running kernel has no output to mount yet
            if n.startswith(job["task"]) and n in configs.EXPERIMENTS:
                if "complete" in kaggle(["kernels", "status", s["kernel"]], s["account"], check=False).lower():
                    done.append(s["kernel"])
        print("study inputs:", done)
        return done
    return [resume_from_kernel] if resume_from_kernel else []


def push(name, account, resume_from_kernel=None, accelerator="NvidiaTeslaT4"):
    user = username(account)
    job, gpu = job_spec(name)
    if resume_from_kernel:
        job["resume"] = True
    d = BUILD / name
    d.mkdir(parents=True, exist_ok=True)
    # repr, not JSON, so the dict is valid Python (None, not null)
    src = f"BUNDLE = {bundle()!r}\nJOB = {job!r}\n\n" + (ROOT / "kaggle" / "job.py").read_text(encoding="utf-8")
    if 'if __name__ == "__main__":' not in src:
        raise SystemExit("built run.py has no job runner; refusing to push")
    (d / "run.py").write_text(src, encoding="utf-8")
    meta = {"id": f"{user}/{slug(name)}", "title": slug(name), "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [f"{user}/{WEIGHTS_DATASET}"] if job["kind"] in ("baselines", "study") else [],
            "competition_sources": [], "kernel_sources": kernel_sources(job, resume_from_kernel)}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    args = ["kernels", "push", "-p", str(d)] + (["--accelerator", accelerator] if gpu else [])
    out = kaggle(args, account)
    print(out)
    if "successfully pushed" not in out:
        raise SystemExit(f"push of {name} refused; not recorded")
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    state[name] = {"account": account, "kernel": meta["id"]}
    STATE.write_text(json.dumps(state, indent=2))


def upload_weights(account):
    """Private dataset with the hackathon checkpoints, for the E1 re-scoring job."""
    user = username(account)
    d = ROOT / "models" / "baseline"
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": WEIGHTS_DATASET, "id": f"{user}/{WEIGHTS_DATASET}", "licenses": [{"name": "other"}]}))
    print(kaggle(["datasets", "create", "-p", str(d)], account, check=False))


def status():
    for name, s in json.loads(STATE.read_text()).items():
        print(f"{name:34s} {s['account']:8s} {kaggle(['kernels', 'status', s['kernel']], s['account'], check=False).strip()}")


def fetch(only=None):
    for name, s in json.loads(STATE.read_text()).items():
        if only and name != only:
            continue
        st = kaggle(["kernels", "status", s["kernel"]], s["account"], check=False)
        if "complete" not in st.lower() and "error" not in st.lower():
            print(f"{name}: still running"); continue
        dest = ROOT / "results" / "kaggle" / name
        dest.mkdir(parents=True, exist_ok=True)
        print(name, kaggle(["kernels", "output", s["kernel"], "-p", str(dest), "-o"], s["account"], check=False)[-300:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push", "status", "fetch", "upload-weights"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--account", default="me", choices=["me"])
    ap.add_argument("--resume-from", default=None, help="kernel id whose output holds last.pt")
    ap.add_argument("--accelerator", default="NvidiaTeslaT4", help="e.g. NvidiaTeslaP100 when the T4 queue is long")
    a = ap.parse_args()
    if a.cmd == "push":
        push(a.name, a.account, a.resume_from, a.accelerator)
    elif a.cmd == "upload-weights":
        upload_weights(a.account)
    elif a.cmd == "status":
        status()
    else:
        fetch(a.name)
