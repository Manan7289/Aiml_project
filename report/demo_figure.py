"""Report figure of the live demo: one unseen sample run through the demo's own code path
(demo/app.py::run_one), old model vs new, with the demo's own summary lines.

    python report/demo_figure.py     -> report/figures/demo_screenshot.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))
sys.path.insert(0, str(ROOT))
import app  # noqa: E402  (builds the Gradio UI object but does not launch it)

SAMPLE = ROOT / "demo" / "samples" / "inria_austin1.jpg"


def strip_md(t):
    return t.replace("**", "")


def main():
    img = np.array(Image.open(SAMPLE).convert("RGB"))
    old = next(n for n in app.MODELS if n.startswith("Buildings") and "(old)" in n)
    new = next(n for n in app.new if n.startswith("Buildings"))  # best new model first
    o_img, o_txt, _ = app.run_one(old, img, 0.3, False)
    n_img, n_txt, _ = app.run_one(new, img, 0.3, False)
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.2))
    for a, im, title, txt in ((ax[0], img, "Uploaded image (Austin, not used for training)", ""),
                              (ax[1], o_img, "Hackathon model (E1)", strip_md(o_txt)),
                              (ax[2], n_img, "Retrained model (E3, SegFormer)" if "segformer" in new else "Retrained model (E2)", strip_md(n_txt))):
        a.imshow(im)
        a.set_axis_off()
        a.set_title(title, fontsize=11)
        if txt:
            a.text(0.5, -0.04, txt.split(" · threshold")[0].replace(" · ", "\n", 1), transform=a.transAxes,
                   ha="center", va="top", fontsize=9)
    fig.tight_layout()
    out = ROOT / "report" / "figures" / "demo_screenshot.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out, "|", strip_md(o_txt), "|", strip_md(n_txt))


if __name__ == "__main__":
    main()
