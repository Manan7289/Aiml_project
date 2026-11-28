"""Draws the report's design diagrams with matplotlib (no extra tools needed).

    python report/diagrams.py      -> report/figures/diagram_*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Ellipse  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984"
FILL = {"data": "#cde2fb", "model": "#d4f1e4", "eval": "#fde7c2", "out": "#f9d9e5", "plain": "#f0efec"}


def box(ax, x, y, w, h, text, kind="plain", size=9):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL[kind], ec=LINE, lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    return fig, ax


def workflow():
    fig, ax = canvas(11, 4.6)
    top = [(1.1, "Public datasets\nInria (aerial)\nUAVid (drone)", "data"),
           (3.2, "Split by whole\ntile / flight\ntrain · val · test", "data"),
           (5.3, "Random crops\nzoom · rotate · colour\nblur · rare-class focus", "data"),
           (7.4, "Train on Kaggle GPU\nU-Net / SegFormer\nAdamW · cosine · EMA", "model"),
           (9.6, "Best checkpoint\nchosen on VAL", "model")]
    for x, t, k in top:
        box(ax, x, 3.4, 1.85, 1.15, t, k, 8.5)
    for (x0, _, _), (x1, _, _) in zip(top, top[1:]):
        arrow(ax, x0 + 0.95, 3.4, x1 - 0.95, 3.4)
    bot = [(9.6, "Sliding-window\ninference + TTA", "eval"),
           (7.4, "Threshold tuned\non VAL only", "eval"),
           (5.3, "Scored once on TEST\nIoU · F1 · per city / class", "eval"),
           (3.2, "Report tables\n& figures", "out"),
           (1.1, "Live demo\n(laptop CPU)", "out")]
    for x, t, k in bot:
        box(ax, x, 1.2, 1.85, 1.0, t, k, 8.5)
    arrow(ax, 9.6, 2.82, 9.6, 1.72)
    for (x0, _, _), (x1, _, _) in zip(bot, bot[1:]):
        arrow(ax, x0 - 0.95, 1.2, x1 + 0.95, 1.2)
    ax.text(0.15, 4.3, "Same code for every experiment: E0 classical ML · E1 hackathon model · E2 U-Net · E3 SegFormer · E4 best + TTA",
            fontsize=8.5, color=MUTED)
    fig.savefig(OUT / "diagram_workflow.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def actor(ax, x, y, name):
    ax.add_patch(plt.Circle((x, y + 0.45), 0.13, fc="white", ec=INK, lw=1.2))
    ax.plot([x, x], [y + 0.32, y - 0.05], color=INK, lw=1.2)
    ax.plot([x - 0.22, x + 0.22], [y + 0.2, y + 0.2], color=INK, lw=1.2)
    ax.plot([x, x - 0.18], [y - 0.05, y - 0.35], color=INK, lw=1.2)
    ax.plot([x, x + 0.18], [y - 0.05, y - 0.35], color=INK, lw=1.2)
    ax.text(x, y - 0.75, name, ha="center", fontsize=9, color=INK)


def usecase():
    fig, ax = canvas(10, 5.4)
    ax.add_patch(FancyBboxPatch((2.5, 0.3), 5.0, 4.8, boxstyle="round,pad=0.02", fc="white", ec=LINE))
    ax.text(5.0, 4.85, "CadastraAI ML system", ha="center", fontsize=10, color=INK, weight="bold")
    left = [(4.1, "Upload aerial /\ndrone image"), (3.0, "View building map,\ncount and area"),
            (1.9, "View land-cover\nclass shares"), (0.85, "Compare old and\nnew model")]
    right = [(4.1, "Prepare data splits"), (3.0, "Train model\non Kaggle GPU"),
             (1.9, "Evaluate on\nheld-out test"), (0.85, "Publish results\n& checkpoint")]
    for y, t in left:
        ax.add_patch(Ellipse((3.8, y), 2.2, 0.8, fc=FILL["data"], ec=LINE))
        ax.text(3.8, y, t, ha="center", va="center", fontsize=8.5)
        ax.plot([1.35, 2.7], [2.5, y], color=MUTED, lw=0.9)
    for y, t in right:
        ax.add_patch(Ellipse((6.2, y), 2.2, 0.8, fc=FILL["model"], ec=LINE))
        ax.text(6.2, y, t, ha="center", va="center", fontsize=8.5)
        ax.plot([8.65, 7.3], [2.5, y], color=MUTED, lw=0.9)
    actor(ax, 1.0, 2.5, "Surveyor /\nland official")
    actor(ax, 9.0, 2.5, "ML engineer")
    fig.savefig(OUT / "diagram_usecase.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def uml(ax, x, y, w, title, attrs, ops, kind):
    h = 0.42 + 0.26 * (len(attrs) + len(ops)) + 0.12
    ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="square,pad=0", fc="white", ec=LINE))
    ax.add_patch(FancyBboxPatch((x, y - 0.42), w, 0.42, boxstyle="square,pad=0", fc=FILL[kind], ec=LINE))
    ax.text(x + w / 2, y - 0.21, title, ha="center", va="center", fontsize=9, weight="bold")
    yy = y - 0.62
    for a in attrs:
        ax.text(x + 0.1, yy, a, fontsize=7.6, family="monospace", va="center")
        yy -= 0.26
    if ops and attrs:
        ax.plot([x, x + w], [yy + 0.13, yy + 0.13], color=LINE, lw=0.8)
    for o in ops:
        ax.text(x + 0.1, yy, o, fontsize=7.6, family="monospace", va="center")
        yy -= 0.26


def classdiag():
    fig, ax = canvas(12, 6.6)
    uml(ax, 0.2, 6.4, 3.3, "data.inria / data.uavid", ["CITIES / CLASSES", "TILE_IDS / SEQUENCES"],
        ["tile_names(split)", "download(names, root)", "load_tile(root, name)"], "data")
    uml(ax, 0.2, 3.7, 3.3, "CropDataset", ["images, masks", "aug_cfg, center_p", "seed, epoch"],
        ["set_epoch(e)", "__getitem__(i) -> (x, y)"], "data")
    uml(ax, 4.3, 6.4, 3.4, "models", ["arch: unet | segformer", "encoder: resnet34 | mit_b2"],
        ["build_model(...)", "load_model(path)", "save_checkpoint(...)"], "model")
    uml(ax, 4.3, 3.7, 3.4, "train", ["cfg (configs.EXPERIMENTS)", "EMA, AdamW, LambdaLR"],
        ["train(cfg, data, out)", "lr_lambda(cfg)", "param_groups(model)"], "model")
    uml(ax, 4.3, 1.25, 3.4, "losses", [], ["bce_dice(logits, y)", "ce_dice(logits, y, w)"], "model")
    uml(ax, 8.4, 6.4, 3.5, "infer", ["window=512, overlap"], ["predict_probs(model, img, tta)", "labels_from_probs(p, t)"], "eval")
    uml(ax, 8.4, 4.6, 3.5, "BinaryStats / ConfusionMatrix", ["pos/neg histogram", "m[true, pred]"],
        ["update(pred, target)", "scores(t) / miou()", "best_threshold()"], "eval")
    uml(ax, 8.4, 1.95, 3.5, "evaluate", [], ["evaluate_checkpoint(ckpt)", "score_split(...)"], "eval")
    for (x0, y0, x1, y1) in [(1.85, 4.54, 1.85, 3.72), (3.5, 3.0, 4.28, 3.0), (6.0, 4.54, 6.0, 3.72),
                             (6.0, 1.84, 6.0, 1.27), (7.7, 3.0, 8.38, 1.75), (10.15, 2.74, 10.15, 1.97),
                             (10.15, 5.06, 10.15, 4.62), (7.7, 5.7, 8.38, 5.7)]:
        arrow(ax, x0, y0, x1, y1)
    fig.savefig(OUT / "diagram_classes.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def datamodel():
    fig, ax = canvas(11, 3.4)
    rows = [("Inria Aerial Image Labeling (0.3 m/px, 5000 x 5000 px tiles, 5 cities)",
             [("train: tiles 3-8 + 14-21\n70 tiles", 4.2, "data"), ("val: tiles 1-2\n10 tiles", 1.6, "eval"),
              ("test: tiles 9-13\n25 tiles", 2.4, "out")]),
            ("UAVid 2020 (4K oblique drone video frames, 8 classes)",
             [("train: 20 flights\n200 frames", 4.2, "data"), ("val: 7 flights\n70 frames", 1.6, "eval"),
              ("test: 15 flights\n150 frames", 2.4, "out")])]
    y = 2.6
    for title, parts in rows:
        ax.text(0.2, y + 0.55, title, fontsize=9, color=INK, weight="bold")
        x = 0.2
        for t, w, k in parts:
            box(ax, x + w * 1.1 / 2, y, w * 1.1 - 0.08, 0.75, t, k, 8.5)
            x += w * 1.1
        y -= 1.55
    fig.savefig(OUT / "diagram_splits.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    workflow()
    usecase()
    classdiag()
    datamodel()
    print("diagrams written to", OUT)
