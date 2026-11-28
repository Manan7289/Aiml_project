"""Collect every results.json fetched from Kaggle into results/summary.md, results/figures/*.png,
and copy the new checkpoints to models/new/ for the demo.

    python -m ml.report

Every number in the report comes from these files.
"""
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
NEW = ROOT / "models" / "new"

# fixed categorical order (validated palette: CVD-safe; values are printed on every bar
# because three slots are under 3:1 contrast on white)
COLOURS = {"E0": "#2a78d6", "E1": "#eb6834", "E2": "#1baf7a", "E3": "#eda100", "E4": "#e87ba4",
           "E5": "#008300", "E6": "#6250d6"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.dpi": 160})

LABELS = {
    "e0_random_forest": ("E0", "Random Forest (classical ML)"),
    "e1_hackathon_unet_r34": ("E1", "Hackathon U-Net"),
    "e1b_hackathon_colourbiased": ("E1b", "Hackathon U-Net, colour-biased"),
    "e2a_unet_r34_samedata": ("E2a", "New pipeline, old data"),
    "e2_unet_r34": ("E2", "U-Net R34, new pipeline"),
    "e3_segformer_b2": ("E3", "SegFormer-B2, new pipeline"),
    "e5_segformer_b2_edge": ("E5", "SegFormer-B2 + edge head"),
    "e6_segformer_b4_edge_alldata": ("E6", "SegFormer-B4 + edge head, all tiles"),
    "e6_segformer_b4": ("E6", "SegFormer-B4, longer training"),
}


def load_all():
    """-> {task: {exp_key: {'results':..., 'history':..., 'dir': Path}}}"""
    out = {"inria": {}, "uavid": {}}
    for rj in sorted(RES.glob("kaggle/**/results.json")):
        d = rj.parent
        r = json.loads(rj.read_text())
        task = r["task"]
        key = d.name.split("_", 1)[1]
        h = d / "history.json"
        out[task][key] = {"results": r, "history": json.loads(h.read_text()) if h.exists() else None, "dir": d}
    return out


def headline(task, r, mode):
    """Test score for one mode: 'plain' (no TTA, default threshold) or 'best' (TTA + val threshold)."""
    t = r["test"]
    if task == "inria":
        k = "plain@0.5" if mode == "plain" else ("tta@val_threshold" if "tta@val_threshold" in t else "plain@val_threshold")
        return t[k]["overall"]
    k = "plain" if mode == "plain" else ("tta" if "tta" in t else "plain")
    return t[k]["overall"]


def metric(task, o):
    return o["iou"] if task == "inria" else o["miou"]


def bar(ax, labels, values, colours, title, ylabel):
    x = np.arange(len(values))
    bars = ax.bar(x, values, width=0.6, color=colours, edgecolor="#fcfcfb", linewidth=2)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    allr = load_all()
    md = ["# Results (held-out test sets)\n",
          "Inria: 25 tiles (tiles 9-13 of 5 cities), scored on full 5000x5000 tiles. "
          "UAVid: official test split, 150 frames from 15 flights, at 1920x1080.\n",
          "Thresholds are tuned on validation only. TTA = test-time augmentation (flipped copies averaged).\n"]
    best = {}
    for task in ("inria", "uavid"):
        rs = allr[task]
        if not rs:
            continue
        mname = "IoU" if task == "inria" else "mIoU"
        md.append(f"\n## {'Building footprints (Inria)' if task == 'inria' else 'Drone scene, 8 classes (UAVid)'}\n")
        if task == "inria":
            md.append("| Exp | Model | Params (M) | IoU | Precision | Recall | F1 | IoU with TTA + tuned threshold |\n|---|---|---|---|---|---|---|---|")
        else:
            md.append("| Exp | Model | Params (M) | mIoU | Pixel acc. | mIoU with TTA |\n|---|---|---|---|---|---|")
        rows = []
        for key, v in rs.items():
            code, label = LABELS.get(key, (key, key))
            r = v["results"]
            p, b = headline(task, r, "plain"), headline(task, r, "best")
            rows.append((code, label, r, p, b, key))
        rows.sort(key=lambda x: x[0])
        for code, label, r, p, b, _ in rows:
            pm = r.get("params_m", "-")
            if task == "inria":
                md.append(f"| {code} | {label} | {pm} | {p['iou']:.4f} | {p['precision']:.4f} | {p['recall']:.4f} | {p['f1']:.4f} | {b['iou']:.4f} |")
            else:
                md.append(f"| {code} | {label} | {pm} | {p['miou']:.4f} | {p['pixel_accuracy']:.4f} | {b['miou']:.4f} |")
        deep = [x for x in rows if x[0] in ("E2", "E3", "E2a", "E5", "E6")]
        if deep:
            # chosen on VALIDATION (best val score during training), never on test
            bcode, blabel, br, _, bb, bkey = max(deep, key=lambda x: (rs[x[5]]["history"] or {}).get("best_val", -1))
            best[task] = bkey
            md.append(f"\n**E4 = {bcode} (best validation score) + TTA{' + tuned threshold' if task == 'inria' else ''}: {mname} {metric(task, bb):.4f}.**")
            e1 = next((x for x in rows if x[0] == "E1"), None)
            if e1:  # like for like: plain vs plain, and TTA (+ threshold) vs TTA (+ threshold)
                bp = next(x for x in rows if x[5] == bkey)[3]
                md.append(f" Hackathon model (E1) on the same test set: {metric(task, e1[3]):.4f} without TTA "
                          f"(new {metric(task, bp):.4f}, change {metric(task, bp) - metric(task, e1[3]):+.4f}); "
                          f"{metric(task, e1[4]):.4f} with the same TTA{' + tuned threshold' if task == 'inria' else ''} "
                          f"(change {metric(task, bb) - metric(task, e1[4]):+.4f}).\n")

        # headline bar chart (main experiments only)
        main_rows = [x for x in rows if x[0] in ("E0", "E1", "E2", "E3", "E5", "E6")]
        labels = [f"{x[0]}\n{x[1]}" for x in main_rows]
        vals = [metric(task, x[3]) for x in main_rows]
        cols = [COLOURS[x[0]] for x in main_rows]
        if task in best:
            labels.append("E4\nbest + TTA")
            vals.append(metric(task, headline(task, rs[best[task]]["results"], "best")))
            cols.append(COLOURS["E4"])
        fig, ax = plt.subplots(figsize=(max(7.5, 1.25 * len(vals)), 3.6))
        bar(ax, labels, vals, cols, f"Test {mname} by experiment ({task})", f"test {mname}")
        fig.tight_layout()
        fig.savefig(FIG / f"{task}_1_test_score.png")
        plt.close(fig)

        # training curves (val metric vs iteration), direct-labelled
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        for code, label, r, _, _, key in rows:
            h = rs[key]["history"]
            if not h:
                continue
            xs = [e["iter"] for e in h["history"]]
            ys = [e["val_metric"] for e in h["history"]]
            ax.plot(xs, ys, lw=2, color=COLOURS.get(code[:2], INK2), marker="o", ms=4)
            ax.annotate(code, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", color=INK, va="center")
        ax.set_xlabel("training iteration")
        ax.set_ylabel(f"val {mname}")
        ax.set_title(f"Validation {mname} during training ({task})", loc="left", color=INK, fontsize=11)
        ax.yaxis.grid(True, color=GRID)
        fig.tight_layout()
        fig.savefig(FIG / f"{task}_2_training_curves.png")
        plt.close(fig)

        # breakdown: per city (inria) or per class (uavid), E1 vs best new model
        if task in best and "e1_hackathon_unet_r34" in rs:
            new_r, old_r = rs[best[task]]["results"], rs["e1_hackathon_unet_r34"]["results"]
            if task == "inria":
                go = old_r["test"]["tta@val_threshold"]["per_group"]
                gn = new_r["test"]["tta@val_threshold"]["per_group"]
                cats = list(gn)
                o, n = [go[c]["iou"] for c in cats], [gn[c]["iou"] for c in cats]
                title = "Test IoU per city"
            else:
                o_ = old_r["test"]["tta"]["overall"]["per_class_iou"]
                n_ = new_r["test"]["tta"]["overall"]["per_class_iou"]
                cats = list(n_)
                o, n = [o_[c] for c in cats], [n_[c] for c in cats]
                title = "Test IoU per class"
            x = np.arange(len(cats))
            fig, ax = plt.subplots(figsize=(8, 3.6))
            for off, vals_, code, lab in ((-0.2, o, "E1", "E1 hackathon (same TTA)"), (0.2, n, "E4", "E4 new best")):
                bs = ax.bar(x + off, vals_, 0.38, color=COLOURS[code], edgecolor="#fcfcfb", linewidth=2, label=lab)
                for b_, v_ in zip(bs, vals_):
                    ax.text(b_.get_x() + b_.get_width() / 2, v_ + 0.01, f"{v_:.2f}", ha="center", fontsize=7.5, color=INK)
            ax.set_xticks(x, cats, fontsize=8.5)
            ax.set_ylim(0, 1.08)
            ax.legend(frameon=False, loc="upper left", ncol=2)
            ax.set_title(f"{title} ({task})", loc="left", color=INK, fontsize=11)
            ax.yaxis.grid(True, color=GRID)
            ax.set_axisbelow(True)
            fig.tight_layout()
            fig.savefig(FIG / f"{task}_3_breakdown.png")
            plt.close(fig)

            if task == "uavid":  # confusion matrix of the best model, rows normalised
                cm = np.array(new_r["test"]["tta"]["confusion_matrix"], dtype=float)
                cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
                fig, ax = plt.subplots(figsize=(6, 5))
                ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
                for i in range(len(cats)):
                    for j in range(len(cats)):
                        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                                color="white" if cm[i, j] > 0.55 else INK)
                ax.set_xticks(range(len(cats)), cats, rotation=40, ha="right", fontsize=8)
                ax.set_yticks(range(len(cats)), cats, fontsize=8)
                ax.set_xlabel("predicted")
                ax.set_ylabel("true")
                ax.set_title("Confusion matrix, best model (share of each true class)", loc="left", color=INK, fontsize=10)
                fig.tight_layout()
                fig.savefig(FIG / "uavid_4_confusion.png")
                plt.close(fig)

            # qualitative panel: image / truth / E1 / best
            sd_new, sd_old = rs[best[task]]["dir"] / "samples", rs["e1_hackathon_unet_r34"]["dir"] / "samples"
            stems = sorted(p.name[:-10] for p in sd_new.glob("*_image.jpg"))[::2][:3]
            if stems and sd_old.exists():
                fig, axes = plt.subplots(len(stems), 4, figsize=(10, 2.6 * len(stems)))
                axes = np.atleast_2d(axes)
                for i, s in enumerate(stems):
                    ims = [sd_new / f"{s}_image.jpg", sd_new / f"{s}_truth.png", sd_old / f"{s}_pred.png", sd_new / f"{s}_pred.png"]
                    for j, (p, t) in enumerate(zip(ims, ["image", "ground truth", "E1 hackathon", "E4 new best"])):
                        im_ = Image.open(p)
                        axes[i, j].imshow(im_, cmap="gray" if im_.mode == "L" else None, vmin=0, vmax=255)
                        axes[i, j].set_axis_off()
                        if i == 0:
                            axes[i, j].set_title(t, color=INK, fontsize=10)
                fig.tight_layout()
                fig.savefig(FIG / f"{task}_5_examples.png")
                plt.close(fig)

    # checkpoints for the demo
    for task, rs in allr.items():
        for key, v in rs.items():
            ck = v["dir"] / "best.pt"
            if ck.exists():
                dst = NEW / v["dir"].name
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ck, dst / "best.pt")
                shutil.copy2(v["dir"] / "results.json", dst / "results.json")

    (RES / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RES / "best_models.json").write_text(json.dumps(best, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
