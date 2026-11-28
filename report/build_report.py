"""Fill the Bennett CSET312 mini-project template with this project's content and results.

    python report/build_report.py          -> report/CadastraAI_Mini_Project_Report.docx

Reads: report/details.json (names etc.), results/kaggle/**/results.json + history.json,
results/figures/*.png, report/figures/*.png. Numbers that are not available yet print
as [pending], so the report can be rebuilt as soon as more runs finish.
Open the result in Word and accept "update fields" to fill the contents and lists.
"""
import copy
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "report"
# the CSET312 template as sent by the course teacher (kept in the repo)
TEMPLATE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "template" / "teacher_template.docx"
OUT = REP / "CadastraAI_Mini_Project_Report.docx"
D = json.loads((REP / "details.json").read_text(encoding="utf-8"))
PENDING = "[pending]"


# ------------------------------------------------------------------ results access
def load_results():
    out = {}
    for rj in sorted((ROOT / "results" / "kaggle").glob("**/results.json")):
        r = json.loads(rj.read_text())
        key = rj.parent.name
        h = rj.parent / "history.json"
        out[key] = {"r": r, "h": json.loads(h.read_text()) if h.exists() else None}
    return out


RS = load_results()


def g(key, *path, fmt="{:.3f}"):
    """Nested lookup into results[key]['r'] -> formatted string, or [pending]."""
    v = RS.get(key, {}).get("r")
    for p in path:
        if not isinstance(v, dict) or p not in v:
            return PENDING
        v = v[p]
    if isinstance(v, (int, float)):
        return fmt.format(v)
    return str(v)


def num(key, *path):
    v = RS.get(key, {}).get("r")
    for p in path:
        if not isinstance(v, dict) or p not in v:
            return None
        v = v[p]
    return v if isinstance(v, (int, float)) else None


BEST = json.loads((ROOT / "results" / "best_models.json").read_text()) if (ROOT / "results" / "best_models.json").exists() else {}
BI = "inria_" + BEST["inria"] if "inria" in BEST else "inria_e2_unet_r34"
BU = "uavid_" + BEST["uavid"] if "uavid" in BEST else "uavid_e2_unet_r34"
E1I, E1U = "inria_e1_hackathon_unet_r34", "uavid_e1_hackathon_unet_r34"
E0I, E0U = "inria_e0_random_forest", "uavid_e0_random_forest"
I_BEST = ("test", "tta@val_threshold", "overall")
I_PLAIN = ("test", "plain@0.5", "overall")
U_BEST = ("test", "tta", "overall")
U_PLAIN = ("test", "plain", "overall")


def delta(a, b):
    if a is None or b is None:
        return PENDING
    return f"{a - b:+.3f}"


# like for like: both with TTA (+ val-tuned threshold for buildings), and both without
i_new, i_old = num(BI, *I_BEST, "iou"), num(E1I, *I_BEST, "iou")
u_new, u_old = num(BU, *U_BEST, "miou"), num(E1U, *U_BEST, "miou")
i_new_p, i_old_p = num(BI, *I_PLAIN, "iou"), num(E1I, *I_PLAIN, "iou")
u_new_p, u_old_p = num(BU, *U_PLAIN, "miou"), num(E1U, *U_PLAIN, "miou")


# ------------------------------------------------------------------ docx helpers
def set_text(p, text):
    """Replace a paragraph's text but keep its first run's formatting."""
    runs = p.runs
    if not runs:
        p.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)


def remove(p):
    p._element.getparent().remove(p._element)


def field_run(paragraph, instr, placeholder):
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), instr)
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = placeholder
    t.set(qn("xml:space"), "preserve")
    r.append(t)
    fld.append(r)
    paragraph._p.append(fld)


def insert_after(anchor, new_par):
    anchor._p.addnext(new_par._p)
    return new_par


doc = Document(TEMPLATE)
P = doc.paragraphs
STY = {s.name for s in doc.styles}
BODY = "Body Double Space 0.5 First Line"

# ------------------------------------------------------------------ front matter
set_text(P[0], D["title"])
NS = len(D["students"])  # the template has slots for three students; unused ones are removed
for i, s in zip((5, 6, 7), D["students"]):
    set_text(P[i], f"{s['name'].upper()} ({s['enroll']})")
for i in (5, 6, 7)[NS:]:
    remove(P[i])
set_text(P[19], D["date"])
set_text(P[23], f"I/We hereby declare that the work which is being presented in the report entitled "
                f"“{D.get('title_display', D['title'])}”, is an authentic record of my/our own work carried out during the period "
                f"from {D['period']} at School of Computer Science Engineering and Technology, Bennett University Greater Noida.")
for (ni, ei), s in zip(((29, 30), (31, 32), (33, 34)), D["students"]):
    set_text(P[ni], s["name"])
    set_text(P[ei], f"(Enroll. No. {s['enroll']})")
for ni, ei in ((29, 30), (31, 32), (33, 34))[NS:]:
    remove(P[ni])
    remove(P[ei])
set_text(P[42], f"I/We would like to take this opportunity to express my/our deepest gratitude to my/our mentor, "
                f"{D['mentor']}, for guiding, supporting, and helping me/us in every possible way. We also thank the "
                f"Smart India Hackathon 2026 organisers for problem statement 26012, which started this work, and "
                f"Kaggle for the free GPU time used to train the models. Any errors that remain are our own.")
names = D["students"]
set_text(P[47], names[0]["name"]); set_text(P[48], f"(Enroll. No. {names[0]['enroll']})")
set_text(P[50], names[1]["name"]); set_text(P[51], f"(Enroll. No. {names[1]['enroll']})")
from docx.text.paragraph import Paragraph  # noqa: E402
if NS > 2:  # the acknowledgement has two name slots; add one for a third student
    extra = copy.deepcopy(P[50]._p); P[51]._p.addnext(extra)
    extra2 = copy.deepcopy(P[51]._p); extra.addnext(extra2)
    set_text(Paragraph(extra, P[50]._parent), names[2]["name"])
    set_text(Paragraph(extra2, P[51]._parent), f"(Enroll. No. {names[2]['enroll']})")

# table of contents: replace the static sample entries with a real TOC field
set_text(P[66], "")
for i in range(68, 95):
    remove(P[i])
for child in list(P[67]._p):  # the template's sample TOC line holds a hyperlink, not plain runs
    if child.tag != qn("w:pPr"):
        P[67]._p.remove(child)
field_run(P[67], 'TOC \\h \\z \\t "GS1,1,GS2,2,GS3,3,GS - Major Heading,1"', "Table of contents: update field to show.")
for i in (98, 99):
    remove(P[i])
set_text(P[97], "")
field_run(P[97], 'TOC \\h \\z \\c "Table"', "List of tables: update field to show.")
set_text(P[102], "")
for i in (104, 105, 106):
    remove(P[i])
field_run(P[102], 'TOC \\h \\z \\c "Figure"', "List of figures: update field to show.")

ABBR = [("AI / ML", "Artificial Intelligence / Machine Learning"), ("CNN", "Convolutional Neural Network"),
        ("CPU / GPU", "Central / Graphics Processing Unit"), ("EMA", "Exponential Moving Average (of model weights)"),
        ("F1", "Harmonic mean of precision and recall"), ("GSD", "Ground Sampling Distance (metres per pixel)"),
        ("IoU", "Intersection over Union (Jaccard index)"), ("mIoU", "Mean IoU over classes"),
        ("RF", "Random Forest"), ("SIH", "Smart India Hackathon"), ("TTA", "Test-Time Augmentation"),
        ("UAV", "Unmanned Aerial Vehicle (drone)")]
# abbreviations: a borderless two-column table instead of tab-aligned lines
for i in (114, 116, 117, 118):
    remove(P[i])
set_text(P[115], "")
abbr_t = doc.add_table(rows=len(ABBR) + 1, cols=2)
for j, h in enumerate(("Abbreviation", "Explanation")):
    abbr_t.cell(0, j).text = h
    abbr_t.cell(0, j).paragraphs[0].runs[0].font.bold = True
for i, (a, e) in enumerate(ABBR, 1):
    abbr_t.cell(i, 0).text, abbr_t.cell(i, 1).text = a, e
for row in abbr_t.rows:
    row.cells[0].width, row.cells[1].width = Inches(1.6), Inches(4.4)
P[115]._p.addnext(abbr_t._tbl)
# the template pads the abbreviation page with 19 empty lines so the abstract lands on the next page; with the
# shorter abbreviation table they pushed the abstract half-way down its page and the empty line after it onto a
# blank page. Use a real page break instead. (P[141] holds the section break and stays.)
for i in range(119, 138):
    remove(P[i])
P[138].paragraph_format.page_break_before = True
remove(P[140])

ABSTRACT_V1 = (  # superseded by the abstract written at the end of this script
    "Land records in India are still largely produced by hand: surveyors trace buildings, roads and plot boundaries "
    "on drone or satellite images, which is slow and error-prone. CadastraAI, built for Smart India Hackathon 2026 "
    "(problem statement 26012), automates the first step of this work with deep learning: it finds every building "
    "footprint in an aerial image and labels every pixel of a drone image as building, road, tree, vegetation, car, "
    "person or clutter. This report studies the machine-learning core of that system as an AI/ML course project. "
    "We rebuilt the data pipeline so that models are scored on held-out test sets that no model ever trained on "
    "(25 unseen tiles of the Inria Aerial Image Labeling benchmark, and the 150-frame official test split of UAVid), "
    "and compared five approaches under identical conditions: a classical Random Forest on hand-made pixel features "
    "(E0), the original hackathon U-Net (E1), a U-Net with a new training pipeline - random zoomed and rotated crops, "
    "colour and blur augmentation, rare-class sampling, warm-up and cosine learning-rate schedule, weight averaging "
    "(E2) - a transformer-based SegFormer-B2 (E3), and the best of these with test-time augmentation and a decision "
    f"threshold tuned on validation data (E4). On building extraction the best model reaches a test IoU of {g(BI, *I_BEST, 'iou')} "
    f"against {g(E1I, *I_BEST, 'iou')} for the hackathon model under the same test-time settings and "
    f"{g(E0I, 'test', 'plain@val_threshold', 'overall', 'iou')} for the Random Forest. "
    f"On the 8-class drone scenes it reaches a test mIoU of {g(BU, *U_BEST, 'miou')} against {g(E1U, *U_BEST, 'miou')} "
    f"and {g(E0U, *U_PLAIN, 'miou')}, with the largest gains on people and parked cars. The study also found and fixed a bug in the original inference code that faded "
    "predictions to zero along every image border. All training runs on free Kaggle GPUs; inference runs on a laptop "
    "CPU in a live demo that compares the old and new models side by side on any uploaded image.")

# ------------------------------------------------------------------ remove the template body
body = doc.element.body
start = P[142]._p
kill, on = [], False
for el in list(body):
    if el is start:
        on = True
    if on and el.tag != qn("w:sectPr"):
        kill.append(el)
for el in kill:
    body.remove(el)

# ------------------------------------------------------------------ body writers
fig_n, tab_n = [0], [0]


def para(text, style=BODY):
    p = doc.add_paragraph(style=style if style in STY else None)
    p.add_run(text)
    return p


def h1(t): return para(t, "GS1")
def h2(t): return para(t, "GS2")
def h3(t): return para(t, "GS3")


def bullets(items):
    for it in items:
        para(it, "Bullets")


def caption(kind, text):
    ctr = fig_n if kind == "Figure" else tab_n
    ctr[0] += 1
    p = doc.add_paragraph(style="Caption")
    p.add_run(f"{kind} ")
    field_run(p, f"SEQ {kind} \\* ARABIC", str(ctr[0]))
    p.add_run(f": {text}")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return p


def figure(path, text, width=6.0):
    path = Path(path)
    if not path.exists():
        para(f"[Figure pending: {path.name} is produced once the Kaggle runs finish.]")
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    caption("Figure", text)


def table(rows, text, widths=None):
    caption("Table", text)
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    if "Table Grid" in STY:
        t.style = "Table Grid"
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = str(v)
            for pp in c.paragraphs:
                for r in pp.runs:
                    r.font.size = Pt(9.5)
                    r.font.bold = i == 0
            if widths:
                c.width = Inches(widths[j])
    doc.add_paragraph()
    return t


def code(text):
    for line in text.strip("\n").splitlines():
        p = doc.add_paragraph()
        r = p.add_run(line if line else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.space_before = Pt(0)
    doc.add_paragraph()


F = ROOT / "results" / "figures"
_bench = ROOT / "results" / "onnx_benchmark.json"
BENCH = {r["model"]: r for r in (json.loads(_bench.read_text(encoding="utf-8"))["rows"] if _bench.exists() else [])}


def cpu_secs(model, engine="pytorch_fp32"):
    r = BENCH.get(model, {}).get("seconds_per_image", {})
    return f"{r[engine]:.1f} s" if engine in r else PENDING
DG = REP / "figures"

# ================================================================== 1 INTRODUCTION
h1("Introduction")
para("Every property tax bill, building permit and land dispute in India depends on an accurate map of who owns "
     "which piece of land and what stands on it. The SVAMITVA scheme, launched by the Ministry of Panchayati Raj in "
     "2020, is surveying inhabited village land with drones so that owners can receive legal property cards [13]. "
     "Cities face the same need for urban cadastral maps. The drone flights are fast; the slow part is turning the "
     "images into maps, because building outlines, roads and boundaries are still mostly traced by hand.")
para("Semantic segmentation, which assigns a class to every pixel of an image, is the machine-learning task that fits "
     "this work. Convolutional networks such as the U-Net [1] and, more recently, vision transformers such as "
     "SegFormer [3] have made it accurate enough for mapping, and public benchmarks such as Inria Aerial Image "
     "Labeling [4] and UAVid [5] make it possible to measure that accuracy on images a model has never seen.")
para("CadastraAI began as our Smart India Hackathon 2026 entry for problem statement 26012, \"AI-based automated "
     "urban parcel mapping and cadastral feature extraction from drone imagery\". The hackathon system is a complete "
     "web GIS: upload a drone orthophoto, and it extracts buildings, roads and parcels, checks them and exports them "
     "for land records. This course project takes the machine-learning core of that system (the models that find "
     "buildings and classify land cover) and evaluates it with held-out test sets, a classical baseline, controlled "
     "experiments, and an analysis of what helped and what did not.")
bullets(["Building footprint extraction from nadir aerial images (binary segmentation, Inria benchmark).",
         "Land-cover classification of oblique drone images into 8 classes (UAVid benchmark).",
         "Separating touching buildings so that they can be counted, and exporting them as map polygons.",
         "A live demo that runs on a laptop, comparing the hackathon models with the retrained ones."])
h2("Problem Statement")
para("Given an aerial or drone image, produce for every pixel whether it belongs to a building (and, for drone "
     "street scenes, which of 8 land-cover classes it belongs to) accurately enough to support cadastral mapping, "
     "using only free compute. The hackathon models reported scores on their own validation patches (IoU 0.740 for buildings, mIoU 0.682 "
     "for drone scenes), but those numbers came from the same images used to choose the best training epoch, "
     "the building validation set had most building-free patches removed, and no simpler baseline was measured. "
     "So it was not known how good the models really are on unseen images, or which design choices matter.")

# ================================================================== 2 BACKGROUND
h1("Background Research")
h2("Goals and Objectives")
table([["Goal", "Objective (measurable)", "Status"],
       ["Honest evaluation", "Held-out test sets by whole tile / flight; threshold chosen on validation only", "Done"],
       ["Classical vs deep learning", "Score a Random Forest on the same test sets as the CNNs", "Done" if E0I in RS else "In progress"],
       ["Better building model", f"Raise test IoU over the hackathon model (E1 {g(E1I, *I_BEST, 'iou')}, same settings)",
        f"E5 {g('inria_e5_segformer_b2_edge', *I_BEST, 'iou')}"],
       ["Count buildings", "Number of separate buildings found within 5% of the true number", "E5 +0.7%"],
       ["Better drone-scene model", f"Raise test mIoU over E1 ({g(E1U, *U_BEST, 'miou')}, same settings), esp. rare classes", f"E4 {g(BU, *U_BEST, 'miou')}"],
       ["Compare architectures", "CNN (U-Net ResNet-34) vs transformer (SegFormer-B2) under one pipeline", "See 3.7"],
       ["Usable on a laptop", "Demo runs offline on CPU; a 1024 x 1024 px image (about 0.3 km x 0.3 km) in under 10 s",
        f"U-Net {cpu_secs('inria_e1_hackathon_unet')}, SegFormer {cpu_secs('inria_e3_segformer_b2')}"],
       ["Reproducible", "Seeds, configs in code, unit tests, every number traceable to a results file", "Done"]],
      "Goals and objectives", widths=[1.5, 3.4, 1.2])
h2("Literature Review & Project Feasibility")
para("Fully convolutional networks. Long et al. [7] showed that a classification CNN can be turned into a "
     "pixel-labelling network by replacing its final layers with convolutions and upsampling, which made end-to-end "
     "semantic segmentation practical. Every model in this study descends from this idea.")
para("U-Net. Ronneberger et al. [1] added a symmetric decoder with skip connections that copy fine detail from the "
     "encoder to the decoder. The skips are why U-Nets draw sharp object boundaries, which matters for building "
     "outlines, where a one-metre error changes a plot's area. Our E1 and E2 models are U-Nets.")
para("Residual encoders and transfer learning. He et al. [2] introduced residual connections, which allow deep "
     "networks to train reliably. A ResNet-34 pretrained on ImageNet is the encoder of our U-Nets: starting from "
     "pretrained features rather than random weights is what lets a few thousand training images suffice.")
para("DeepLab. Chen et al. [16] combined atrous (dilated) convolutions with an encoder-decoder to capture context at "
     "several scales. It is the main CNN alternative to U-Net in remote sensing; we chose U-Net for its sharper "
     "boundaries and lighter weight on a laptop CPU.")
para("Transformers for segmentation. SegFormer [3] uses a hierarchical vision transformer encoder (MiT) whose "
     "self-attention lets every part of the image inform every other, with a very light all-MLP decoder. Its wider "
     "context should help with long thin roads and with telling roofs from paved yards. E3 tests this.")
para("Benchmarks. The Inria Aerial Image Labeling dataset [4] was built to ask whether building detectors generalise "
     "to cities they have not seen: 0.3 m imagery of ten cities, with public labels for five. UAVid [5] provides 4K "
     "oblique drone video frames of street scenes with 8 classes, split by flight. Both score with IoU.")
para("Classical machine learning. Random Forests [6], ensembles of decision trees on hand-designed features, were "
     "the standard tool for land-cover mapping before deep learning, and the hackathon prototype started with one. "
     "They are fast and explainable but see only a few numbers per pixel, not shapes.")
para("Losses and optimisation. Dice loss, popularised for segmentation by Milletari et al. [8], scores overlap "
     "directly and copes with class imbalance; we combine it with cross-entropy. AdamW [9] decouples weight decay "
     "from the gradient step, and cosine learning-rate decay [10] is a robust schedule. Averaging weights over "
     "training steps (an exponential moving average, as in mean-teacher models [11]) gives a smoother, usually "
     "better final model.")
para("Cadastral mapping from UAVs. Crommelinck et al. [12] reviewed automatic feature extraction for UAV-based "
     "cadastral mapping and concluded that boundary and building extraction are feasible but rarely evaluated "
     "consistently. This study addresses that gap for our own models.")
para("Feasibility. All data is public (Inria and UAVid are free for research). Training needs a GPU, which Kaggle "
     "provides free (about 30 hours a week per account, T4 GPUs). Inference needs only a CPU. The software stack is "
     "open source: PyTorch [15], segmentation-models-pytorch [14], scikit-learn, OpenCV and Gradio.")

# ================================================================== 3 METHODOLOGY
h1("Methodology")
h2("Proposed System Overview")
para("The ML system has three parts that share one code base (the ml/ package): a data and training pipeline that "
     "runs on Kaggle GPUs, an evaluation harness that scores any model on held-out test images, and a demo that runs "
     "the trained models on a laptop. Each experiment is a named configuration in ml/configs.py, so changing one "
     "idea at a time is a one-line change and every result can be traced to exact settings.")
figure(DG / "diagram_workflow.png", "End-to-end workflow of the ML system", 6.3)
h2("Users and Roles")
bullets(["Surveyor / land-records official: uploads an aerial or drone image in the demo, reads the building map, "
         "building count and built-up area, and the land-cover shares; compares the old and new model.",
         "ML engineer (the project team): prepares data splits, launches training on Kaggle, evaluates on the test "
         "sets, and publishes the checkpoint and results that the demo then uses.",
         "Reviewer (teacher): reads the results tables, inspects the per-city / per-class breakdowns and failure cases."])
h2("Detailed Workflow")
bullets(["Data. Images are downloaded from the public Hugging Face mirrors of Inria and UAVid and split by whole tile "
         "(Inria) or whole flight (UAVid), so no part of a test image is ever seen in training (Figure 2).",
         "Sampling. Each training sample is a fresh 512 x 512 crop at a random place, zoom (0.7-1.4x), angle and colour, "
         "with half the crops centred on a building (Inria) or a rare class such as people and cars (UAVid).",
         "Training. Pretrained encoder at a quarter of the decoder's learning rate; AdamW; 400-step warm-up then cosine "
         "decay; mixed precision; gradient clipping; an EMA of the weights is evaluated every 1000 steps on the "
         "validation set and the best is kept.",
         "Inference. Large images are covered by overlapping 512 px windows blended with a cosine weight; test-time "
         "augmentation averages predictions over flipped copies.",
         "Evaluation. Thresholds are tuned on validation only; the test set is scored once per model. Results are "
         "written to JSON and turned into the tables and figures of this report by ml/report.py."])
figure(DG / "diagram_splits.png", "Train / validation / test splits (by whole tile and whole flight)", 6.2)
h2("Design Diagrams")
h3("Use-case Diagrams")
figure(DG / "diagram_usecase.png", "Use-case diagram", 5.6)
h3("Class Diagrams")
figure(DG / "diagram_classes.png", "Main modules and classes of the ml package", 6.3)
h3("ER Diagrams")
para("The system has no database. Its persistent data are files: image tiles and label masks (one mask per image, "
     "same name), checkpoints (one per experiment, holding architecture, encoder, class names and weights), and "
     "results files (one per experiment and split, holding scores per city or class). Figure 2 shows how images "
     "relate to splits; each results file references exactly one checkpoint and one split.")
h2("User Interface")
h3("User Description and Mockup")
para("The demo (demo/app.py, built with Gradio) runs offline on a laptop CPU and has four tabs. \"Buildings\" takes "
     "a straight-down aerial image, a bundled sample that no model trained on, or a GeoTIFF; \"Drone scene\" takes an "
     "oblique drone photo. Keeping the two tasks apart means a model is never run on the wrong kind of image. Each "
     "task tab compares two models on a drag slider (hackathon model on the left, retrained model on the right), "
     "with a card per model giving its architecture, size and test score, and a summary of what it found: the "
     "number of separate buildings, built-up area and time taken, or the share of each land-cover class. A "
     "\"Confidence\" view shows the probability map instead of the decision. For buildings the demo lists every "
     "building with its area and shape and offers GeoJSON and CSV downloads. Settings (ground resolution, how "
     "touching buildings are split, straight outlines, colour correction, test-time augmentation and a faster ONNX "
     "engine) sit in a collapsed panel. \"Results\" shows the tables and figures of Section 3.7, and \"How it works\" "
     "explains the pipeline.")
figure(REP / "screenshots" / "demo_v2.png", "Demo, Buildings tab: hackathon model (left of the slider) against the retrained "
       "model with an edge head (right), on an image not used for training", 6.2)
figure(REP / "screenshots" / "demo_v2_drone.png", "Demo, Drone scene tab: land-cover classes, the share of each class, "
       "and both models' timings", 6.2)

h2("System Implementation")
para("Data. Inria: 5000 x 5000 px tiles at 0.3 m/px from Austin, Chicago, Kitsap, West Tyrol and Vienna. Tiles 1-2 "
     "of each city are validation, 9-13 test (25 tiles never seen by any model, including the hackathon one, "
     "which trained on tiles 3-8), and 3-8 plus 14-21 training (70 tiles; the hackathon model used 30). UAVid: the "
     "official splits: 200 training frames from 20 flights (the hackathon model used every second frame), 70 "
     "validation frames from 7 flights and 150 test frames from 15 flights, all halved to 1920 x 1080 px as before.")
table([["Exp", "Model", "What changes", "Purpose"],
       ["E0", "Random Forest, 100 trees", "Hand-made features: RGB, HSV, texture, blurred context", "Classical-ML baseline"],
       ["E1", "U-Net ResNet-34 (hackathon)", "Original weights, re-scored on the new test sets", "Starting point"],
       ["E2", "U-Net ResNet-34", "New sampling, augmentation, schedule, EMA; more training data", "Effect of pipeline and data together"],
       ["E3", "SegFormer MiT-B2", "Transformer encoder, same pipeline as E2", "CNN vs transformer"],
       ["E4", "Best of E2/E3", "+ test-time augmentation, threshold tuned on validation", "Final model"]],
      "The experiments", widths=[0.5, 1.7, 2.5, 1.5])
para("Losses. Buildings: binary cross-entropy plus Dice. Drone scenes: cross-entropy with class weights proportional "
     "to 1/sqrt(class frequency) plus Dice over the classes present. Pixels outside the image after rotation are "
     "marked \"ignore\" and do not count.")
para("Metrics. IoU = TP / (TP + FP + FN), computed over all test pixels pooled. Precision, recall and F1 are reported "
     "for buildings so it is visible whether a model misses buildings or invents them; per-class IoU and a confusion "
     "matrix for drone scenes. Probabilities are stored as a 100-bin histogram, so the score at any threshold can be "
     "read off afterwards; the threshold with the best validation IoU is then applied unchanged to test.")
h3("Algorithms/ Pseudo Code")
para("Training (ml/train.py):", BODY)
code("""
load train and validation images for the task
model <- U-Net or SegFormer with ImageNet-pretrained encoder
ema   <- copy of model                         # exponential moving average of weights
for step = 1 .. N:
    batch <- B random crops: pick image, centre (rare class with p = 0.5), zoom, angle,
             flips, colour jitter, blur / noise
    loss  <- CE(model(batch), labels) + Dice(model(batch), labels)   # ignore padded pixels
    update model with AdamW; lr <- warm-up then cosine decay; clip gradient norm to 1
    ema   <- 0.998 * ema + 0.002 * model
    every 1000 steps:
        score ema on all validation images (sliding window)
        if best so far: save ema as best.pt
        save last.pt (model, ema, optimiser) so the run can resume
""")
para("Sliding-window inference (ml/infer.py):", BODY)
code("""
w <- cosine taper 512 x 512, floored at 0.02           # edges count less, never zero
for each 512 px window, stride 256, covering the image:
    p <- mean over flips f in {none, h, v, hv} of f^-1( softmax(model(f(window))) )
    acc[window] += p * w ;  weight[window] += w
prob <- acc / weight ;  label <- argmax(prob)  or  prob >= threshold (buildings)
""")
para("Bug found during this work. The hackathon inference used a pure cosine (Hann) taper, which is about 1e-8 at "
     "a window's corners, and divided by max(weight, 1e-6). Along the image border, covered by only one window, the "
     "weight fell below 1e-6, so predictions there were shrunk towards zero: buildings on the edge of every image "
     "were under-detected. Flooring the taper at 0.02 removes the fade; a unit test now checks that a constant prediction "
     "comes out constant everywhere.")
h3("Source Code with Documentation")
table([["File", "Role"],
       ["ml/data/inria.py, ml/data/uavid.py", "Dataset download, splits by tile / flight, loading"],
       ["ml/data/augment.py, ml/data/dataset.py", "Random affine crops, colour / blur augmentation, rare-class centring"],
       ["ml/models.py, ml/losses.py", "U-Net / SegFormer construction, checkpoints; BCE+Dice, CE+Dice"],
       ["ml/train.py, ml/configs.py", "Training loop (AdamW, cosine, EMA, AMP, resume); all experiment settings"],
       ["ml/infer.py, ml/metrics.py, ml/evaluate.py", "Sliding-window inference + TTA; IoU / F1 / confusion; test scoring"],
       ["ml/classical.py", "E0 Random Forest baseline"],
       ["kaggle/push.py, kaggle/job.py", "Packages the code into a Kaggle GPU job, fetches the outputs"],
       ["ml/report.py, report/*.py", "Results tables and figures; this report"],
       ["demo/app.py", "Gradio live demo"],
       ["tests/test_ml.py", "29 unit tests: splits, metrics, losses, augmentation, inference, models, instances, post-processing"]],
      "Source files", widths=[2.6, 3.6])
para("Example: the metric that every result in this report rests on (ml/metrics.py).", BODY)
code("""
class BinaryStats:
    def update(self, prob, target):              # target: 0 / 1 / 255 (ignore)
        valid = target != IGNORE
        b = (prob[valid] * 100).long().clamp_(0, 99)
        t = target[valid] == 1
        self.pos += bincount(b[t]);  self.neg += bincount(b[~t])
    def counts(self, threshold):                 # pixels with p >= threshold are 'building'
        k = round(threshold * 100)
        return self.pos[k:].sum(), self.neg[k:].sum(), self.pos[:k].sum(), self.neg[:k].sum()
    # IoU = TP / (TP + FP + FN)
""")

h2("Experiments and Results")
para("All scores below are on the held-out test sets described above. \"TTA\" means the prediction is averaged over "
     "flipped copies of the image; the tuned threshold was chosen on validation images only. In Tables 4 and 5 every "
     "model is scored with plain inference at threshold 0.5; only the E4 row adds TTA and the tuned threshold. Section "
     "3.8 scores every model with TTA (buildings at the tuned threshold), so the same model scores slightly higher "
     "there. For example, the Random Forest scores "
     f"{g(E0I, *I_PLAIN, 'iou')} here and {g(E0I, 'test', 'plain@val_threshold', 'overall', 'iou')} at its "
     "validation-tuned threshold, the setting used in the abstract.")
rows = [["Exp", "Model", "IoU", "Precision", "Recall", "F1"]]
for key, label in ((E0I, "Random Forest"), (E1I, "Hackathon U-Net"), ("inria_e1b_hackathon_colourbiased", "Hackathon U-Net, colour-biased"),
                   ("inria_e2_unet_r34", "U-Net R34, new pipeline"), ("inria_e3_segformer_b2", "SegFormer-B2"),
                   ("inria_e5_segformer_b2_edge", "SegFormer-B2 + edge head (v2)"),
                   ("inria_e6_segformer_b4_edge_alldata", "SegFormer-B4 + edge head, all tiles (v2)")):
    if key not in RS:
        continue
    code_ = {"inria_e1b_hackathon_colourbiased": "E1b"}.get(key, key.split("_")[1].upper()[:2])
    rows.append([code_, label] + [g(key, *I_PLAIN, m) for m in ("iou", "precision", "recall", "f1")])
rows.append(["E4", f"Best ({BEST.get('inria', 'pending')}) + TTA + tuned threshold"] + [g(BI, *I_BEST, m) for m in ("iou", "precision", "recall", "f1")])
table(rows, "Building extraction, Inria test set (25 unseen tiles; plain inference at threshold 0.5 except E4)", widths=[0.5, 2.6, 0.8, 0.9, 0.8, 0.7])
rows = [["Exp", "Model", "mIoU", "Pixel accuracy", "Human IoU", "Static car IoU"]]
for key, label in ((E0U, "Random Forest"), (E1U, "Hackathon U-Net"), ("uavid_e2_unet_r34", "U-Net R34, new pipeline"),
                   ("uavid_e3_segformer_b2", "SegFormer-B2")):
    rows.append([key.split("_")[1].upper()[:2], label, g(key, *U_PLAIN, "miou"), g(key, *U_PLAIN, "pixel_accuracy"),
                 g(key, *U_PLAIN, "per_class_iou", "Human"), g(key, *U_PLAIN, "per_class_iou", "Static Car")])
rows.append(["E4", f"Best ({BEST.get('uavid', 'pending')}) + TTA", g(BU, *U_BEST, "miou"), g(BU, *U_BEST, "pixel_accuracy"),
             g(BU, *U_BEST, "per_class_iou", "Human"), g(BU, *U_BEST, "per_class_iou", "Static Car")])
table(rows, "Drone scene segmentation, UAVid official test set (150 frames; plain inference except E4)", widths=[0.5, 2.2, 0.8, 1.1, 0.9, 1.0])
figure(F / "inria_1_test_score.png", "Building extraction: test IoU by experiment")
figure(F / "uavid_1_test_score.png", "Drone scenes: test mIoU by experiment")
figure(F / "inria_2_training_curves.png", "Validation IoU during training (buildings)")
figure(F / "uavid_2_training_curves.png", "Validation mIoU during training (drone scenes)")
figure(F / "inria_3_breakdown.png", "Test IoU per city: hackathon model vs final model")
figure(F / "uavid_3_breakdown.png", "Test IoU per class: hackathon model vs final model")
figure(F / "uavid_4_confusion.png", "Confusion matrix of the final drone-scene model", 4.6)
figure(F / "inria_5_examples.png", "Examples from unseen test tiles", 6.2)
figure(F / "uavid_5_examples.png", "Examples from unseen test flights", 6.2)
h3("Discussion")
para(f"Deep learning against classical ML. The Random Forest reaches a building IoU of {g(E0I, *I_PLAIN, 'iou')} at threshold 0.5 and a "
     f"drone-scene mIoU of {g(E0U, *U_PLAIN, 'miou')}; the CNNs score two to three times as high. A pixel's colour and local texture "
     "do not say whether it is a roof or a paved yard; the shape and context a CNN sees across 512 px do.")
para(f"What the new pipeline and data added. On the same test images and with the same settings, the new building model "
     f"changes IoU by {delta(i_new_p, i_old_p)} without test-time augmentation and {delta(i_new, i_old)} with it; the "
     f"drone-scene model changes mIoU by {delta(u_new_p, u_old_p)} and {delta(u_new, u_old)}. Every city and every class "
     "improves (Figures 11 and 12). The largest gains are on the rare drone classes, people and parked cars, which is "
     "consistent with the rare-class sampling, and on Austin (building IoU 0.71 to 0.78). E2 changed two things at "
     "once, the training pipeline and the amount of training data (70 instead of 30 building tiles), so these gains "
     "cannot be split between the two; the control run that would separate them (E2a: new pipeline, old data) was "
     "configured but not trained.")
para("Checking the old numbers. Before comparing, we verified the new evaluation code by re-scoring the hackathon "
     "checkpoints exactly the way their training scripts did: it reproduces their reported validation scores to four "
     "decimal places (IoU 0.7401, mIoU 0.6820). We had suspected the old building score was inflated because its "
     "validation patches excluded most empty areas; on full, unfiltered validation tiles the same model scores 0.748, "
     f"slightly higher, so that suspicion was wrong. The real gap is between validation and unseen test images: "
     f"{g(E1I, *I_PLAIN, 'iou')} on test for buildings and {g(E1U, *U_PLAIN, 'miou')} for drone scenes, the latter "
     "well below its validation score, most likely because the test flights show places the model never saw.")
para("Colour augmentation. An earlier hackathon checkpoint, apparently trained before colour-invariance augmentation "
     f"was added (E1b), scores {g('inria_e1b_hackathon_colourbiased', *I_PLAIN, 'iou')} against "
     f"{g(E1I, *I_PLAIN, 'iou')} for E1. The difference is small and comes from a single run each, so it shows at most "
     "that colour augmentation does no harm on these cities. Whether it helps on Indian roofs (grey concrete, blue "
     "metal sheet), where colour differs more from the training cities, is not measured here.")
para("CNN against transformer. With the same pipeline, data and almost the same number of parameters (24.4 M for "
     "the U-Net, 24.7 M for SegFormer-B2), the transformer scores higher on both tasks: building IoU "
     f"{g('inria_e3_segformer_b2', *I_PLAIN, 'iou')} against {g('inria_e2_unet_r34', *I_PLAIN, 'iou')}, drone mIoU "
     f"{g('uavid_e3_segformer_b2', *U_PLAIN, 'miou')} against {g('uavid_e2_unet_r34', *U_PLAIN, 'miou')}, with the "
     f"largest single gain on parked cars ({g('uavid_e2_unet_r34', *U_PLAIN, 'per_class_iou', 'Static Car')} to "
     f"{g('uavid_e3_segformer_b2', *U_PLAIN, 'per_class_iou', 'Static Car')}), which are told apart from moving cars "
     "only by context such as a parking bay. A likely reason is that self-attention lets every part of the image "
     "inform every other part, while a convolution sees a local window; this study does not isolate that effect. "
     "SegFormer is also slower: on a laptop CPU a 1024 x 1024 px image takes "
     f"{cpu_secs('inria_e3_segformer_b2')} with SegFormer against {cpu_secs('inria_e1_hackathon_unet')} with the U-Net "
     "(Section 3.8.5).")
para("Limits. Both benchmarks are European or American cities (Inria) or a few Chinese and European streets (UAVid); "
     "Indian roofs, materials and density differ, so scores on Indian imagery will be lower. The drone-scene model "
     "is trained on oblique views and does poorly on straight-down images (visible in the demo). Pixel IoU does not "
     "measure whether touching houses are separated into individual footprints, which cadastral maps need; "
     "version 2 (next section) measures and improves exactly that.")

# ================================================================== 3.x VERSION 2
def _load(p):
    p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


SI = _load("results/kaggle/study_inria/out/study_inria.json")
SU = _load("results/kaggle/study_uavid/out/study_uavid.json")
BI_ = _load("results/kaggle/study_inria/out/study_inria_bootstrap.json")
BU_ = _load("results/kaggle/study_uavid/out/study_uavid_bootstrap.json")
OX = _load("results/onnx_benchmark.json")
VLABEL = {"e1": "E1 hackathon U-Net", "e2": "E2 U-Net R34", "e3": "E3 SegFormer-B2", "e5": "E5 SegFormer-B2 + edge head",
          "e6": "E6 SegFormer-B4 + edge head (+ all tiles for Inria)", "ens_e2_e3": "Ensemble E2 + E3",
          "ens_all_new": "Ensemble of all new models", "post_clean": "Best model + mask cleanup",
          "post_regular": "Best model + cleanup + straight outlines"}
NA = "n/a"  # variant not run for that task (e.g. edge head and post-processing are buildings only)


E6K = "inria_e6_segformer_b4_edge_alldata"
if E6K in RS and "e6" not in SI.get("test", {}) and SI:  # E6 finished after the study job: use its own test run
    _r6 = RS[E6K]["r"]
    SI["test"]["e6"] = {"pixels": _r6["test"]["tta@val_threshold"]["overall"],
                        "buildings": _r6.get("test_buildings", {}).get("methods", {})}
    SI.setdefault("params_m", {})["e6"] = _r6.get("params_m")


def vlabel(v):
    return VLABEL.get(v, f"Multi-scale {v[3:].upper()} (x0.75, 1, 1.25)" if v.startswith("ms_") else v)


def sget(d, *path, fmt="{:.3f}"):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return PENDING
        d = d[p]
    return fmt.format(d) if isinstance(d, (int, float)) else str(d)


def ci(b, v, key="ci95"):
    x = b.get("variants", {}).get(v, {}).get(key)
    return f"[{x[0]:.3f}, {x[1]:.3f}]" if x else PENDING


h2("Version 2: Further Improvements")
para("After the first version (kept unchanged in version control as release v1.0), eight further changes were made and "
     "measured on the same test images. Two needed new training runs (E5, E6); the rest change evaluation, inference "
     "or the demo. Every choice in this section (ensemble members, the model that gets multi-scale inference, "
     "thresholds) was made on validation images or fixed in advance, never on test scores. All test numbers in "
     "this section come from one evaluation job (ml/study.py) that runs every model on the same images with "
     "flip test-time augmentation, so they are directly comparable.")

h3("Separating touching buildings")
E5B = SI.get("test", {}).get("e5", {}).get("buildings", {})
para("Pixel IoU does not show whether two touching houses come out as one blob, yet a land record counts buildings. "
     "We therefore also score buildings one by one: a predicted building counts as found when it overlaps a true "
     "building with IoU above 0.5 (the rule of the SpaceNet benchmark [17]); buildings under 15 m2 are ignored on both sides. Three ways of "
     "turning the predicted mask into buildings are compared: plain connected components (v1); a watershed that "
     "splits a blob where it narrows (no training needed); and an edge head: E5 is E3 retrained with a second "
     "output channel that marks roof outlines, and with the narrow gaps between neighbouring roofs weighted five "
     "times more in the loss (the weight-map idea of the original U-Net paper [1]). Seeds are then taken from "
     "building pixels away from any outline and grown back over the mask.")
rows = [["Model", "Split", "Building F1", "Precision", "Recall", "Found / true", "Count error"]]
for v in ("e1", "e3", "e5", "e6"):
    for meth in ("cc", "watershed", "edge"):
        b = SI.get("test", {}).get(v, {}).get("buildings", {}).get(meth)
        if b is None and not (meth == "edge" and v in ("e1", "e3")):
            if SI:
                continue
            rows.append([vlabel(v), meth] + [PENDING] * 5)
            continue
        if b is None:
            continue
        rows.append([vlabel(v), {"cc": "components", "watershed": "watershed", "edge": "edge head"}[meth],
                     f"{b['f1']:.3f}", f"{b['precision']:.3f}", f"{b['recall']:.3f}",
                     f"{b['buildings_found']} / {b['buildings_true']}", f"{b['count_error_pct']:+.1f}%"])
table(rows, "Building-level scores on the Inria test tiles (IoU > 0.5 match, buildings >= 15 m2)",
      widths=[2.0, 0.9, 0.7, 0.7, 0.6, 1.0, 0.7])
if "edge" in E5B:
    para(f"Every model without an edge head undercounts badly: merged neighbours become one blob, so the hackathon "
         f"model finds {-SI['test']['e1']['buildings']['cc']['count_error_pct']:.0f}% too few buildings and even "
         f"SegFormer-B2 (E3) {-SI['test']['e3']['buildings']['cc']['count_error_pct']:.0f}% too few. The watershed "
         "recovers a few points. "
         f"The edge head removes the undercount: E5 finds {E5B['edge']['buildings_found']:,} buildings against "
         f"{E5B['edge']['buildings_true']:,} true ones ({E5B['edge']['count_error_pct']:+.1f}%), and its building-level "
         f"F1 rises to {E5B['edge']['f1']:.3f} from {SI['test']['e3']['buildings']['cc']['f1']:.3f} for E3. The "
         f"extra output also improves pixel IoU slightly ({sget(SI, 'test', 'e5', 'pixels', 'iou')} against "
         f"{sget(SI, 'test', 'e3', 'pixels', 'iou')}), plausibly because the weighted gaps push the model to place roof "
         "edges more exactly. "
         "E4 in Section 3.7 is still built on E3: the best model is chosen on validation images, and there E3 and E5 "
         "tie (0.787 and 0.786). On test, and above all on counting, E5 is the better model, so the demo uses it.")
figure(REP / "figures" / "demo_screenshot.png", "Row houses in Chicago, on an image not used for training: the hackathon "
       "model merges neighbouring houses into blocks, the edge-head model (E5) separates them", 6.4)

h3("Ensembles and multi-scale inference")
para("Two ways to gain accuracy without retraining were tested: averaging the probabilities of several models (an "
     "ensemble), and running one model on the image at three sizes and averaging the results (multi-scale "
     "inference). Both multiply inference time by the number of passes.")
rows = [["Variant", "Buildings IoU (Inria)", "Drone mIoU (UAVid)"]]
for v in dict.fromkeys(list(SI.get("test", {})) + list(SU.get("test", {})) or ["e1", "e3"]):
    rows.append([vlabel(v), sget(SI, "test", v, "pixels", "iou") if v in SI.get("test", {}) or not SI else NA,
                 sget(SU, "test", v, "miou") if v in SU.get("test", {}) or not SU else NA])
table(rows, "Test scores of every model, ensemble and multi-scale variant (flip TTA; buildings at the val-tuned threshold)",
      widths=[3.2, 1.5, 1.5])
if SI and SU:
    para(f"Both add little. Averaging the U-Net and SegFormer (E2 + E3) gives nothing on either task "
         f"({sget(SI, 'test', 'ens_e2_e3', 'pixels', 'iou')} against {sget(SI, 'test', 'e3', 'pixels', 'iou')} for "
         f"buildings); presumably the weaker U-Net adds about as many errors as it removes. Averaging all new "
         f"building models gives {sget(SI, 'test', 'ens_all_new', 'pixels', 'iou')}, still below E5 alone. Multi-scale "
         f"inference helps a little on both tasks (buildings {sget(SI, 'test', 'ms_e3', 'pixels', 'iou')}, drone scenes "
         f"{sget(SU, 'test', 'ms_e3', 'miou')} against {sget(SU, 'test', 'e3', 'miou')}) at three times the inference "
         "cost. Training a better model (E5) gained more than any of these.")

h3("Larger encoder and more training data")
para("E6 replaces E5's MiT-B2 encoder (24.7 M parameters) with MiT-B4 (64 M) and uses every remaining labelled "
     "Inria tile (tiles 22-36), so 29 instead of 14 training tiles per city; at about 14.5 GB these no longer fit "
     "in memory, so tiles are decoded once and memory-mapped from disk. Because of the GPU time available it was "
     "trained for 6,000 steps instead of E5's 10,000, so its score probably understates what the larger model and data "
     f"give. Buildings test IoU: E5 {sget(SI, 'test', 'e5', 'pixels', 'iou')}, E6 "
     f"{sget(SI, 'test', 'e6', 'pixels', 'iou')}. (UAVid has no unused labelled frames, so this was not repeated "
     "for drone scenes.)")
para("The validation curves explain the gap: at every checkpoint E6 was level with or ahead of E5 at the same step (0.756 against 0.745 after "
     "2,000 steps, 0.776 against 0.775 after 6,000), but E6's learning-rate schedule ended at 6,000 steps while E5 "
     "kept improving to 10,000 (0.786). With 2.5 times the parameters and twice the data, E6 needs at least as many "
     "steps as E5; a full-length run is the next experiment. Its edge head works as well as E5's: building "
     f"count {sget(SI, 'test', 'e6', 'buildings', 'edge', 'count_error_pct', fmt='{:+.1f}')}%.")

h3("Bootstrap confidence intervals for the gains")
para("A test score is measured on a sample (25 tiles, 15 drone flights), so it would differ on other images. To "
     "show the gains are not luck, the test set was resampled with replacement 5,000 times (whole tiles for Inria, "
     "whole flights for UAVid, since frames of one flight are alike) and every model re-scored on each resample. "
     "The middle 95% of the results is the 95% confidence interval. Gains are computed on the same resample for "
     "both models (a paired bootstrap), which cancels out how hard a particular resample is. The comparisons "
     "planned in advance are each new model against the hackathon model (E1) and E5 against E3; the table shows "
     "the rest for completeness. The intervals are not adjusted for multiple comparisons.")
rows = [["Variant", "Buildings IoU [95% CI]", "Gain vs E1 [95% CI]", "Drone mIoU [95% CI]", "Gain vs E1 [95% CI]"]]
for v in dict.fromkeys(list(BI_.get("variants", {})) + list(BU_.get("variants", {})) or ["e1", "e3"]):
    bi, bu = BI_.get("variants", {}).get(v, {}), BU_.get("variants", {}).get(v, {})
    rows.append([vlabel(v),
                 f"{bi['score']:.3f} {ci(BI_, v)}" if bi else (NA if BI_ else PENDING),
                 f"{bi['gain_vs_e1']:+.3f} {ci(BI_, v, 'gain_vs_e1_ci95')}" if "gain_vs_e1" in bi else "-",
                 f"{bu['score']:.3f} {ci(BU_, v)}" if bu else (NA if BU_ else PENDING),
                 f"{bu['gain_vs_e1']:+.3f} {ci(BU_, v, 'gain_vs_e1_ci95')}" if "gain_vs_e1" in bu else "-"])
table(rows, "Test scores with 95% bootstrap confidence intervals (5,000 paired resamples)",
      widths=[2.2, 1.3, 1.3, 1.3, 1.3])
_v = BI_.get("variants", {})
if "e5" in _v and "ens_e2_e3" in _v:
    para("The intervals for each score are wide (about +/- 0.03), because some cities are much harder than others "
         "and 25 tiles is a small sample. The intervals for the gains are narrow, because both models are scored on "
         "the same resample, so how hard the resample is cancels out. Every new model beats the hackathon model with "
         "an interval well clear of zero: for E5 the gain is "
         f"{_v['e5']['gain_vs_e1']:+.3f} {ci(BI_, 'e5', 'gain_vs_e1_ci95')}, and the drone-scene SegFormer gains "
         f"{BU_['variants']['e3']['gain_vs_e1']:+.3f} {ci(BU_, 'e3', 'gain_vs_e1_ci95')}. Against E3, E5's gain is "
         f"small but consistent ({_v['e5']['gain_vs_e3']:+.3f} {ci(BI_, 'e5', 'gain_vs_e3_ci95')}), while the "
         f"E2 + E3 ensemble's interval straddles zero ({_v['ens_e2_e3']['gain_vs_e3']:+.4f} "
         f"{ci(BI_, 'ens_e2_e3', 'gain_vs_e3_ci95')}): it is no better than E3. The intervals describe variation in "
         "the test images only; every model was trained once, with one seed.")

h3("Faster inference on a laptop CPU")
MODEL_NAMES_SHORT = {"inria_e1_hackathon_unet": "building U-Net", "uavid_e1_hackathon_unet": "drone U-Net",
                     "inria_e3_segformer_b2": "building SegFormer", "uavid_e3_segformer_b2": "drone SegFormer"}
_rows = {r["model"]: r for r in OX.get("rows", [])}


def _rng(vals, fmt="{:.1f}"):
    vals = [v for v in vals if v is not None]
    if not vals:
        return PENDING
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else f"{fmt.format(lo)}-{fmt.format(hi)}"


_dyn = [1 / r["speedup_vs_pytorch"]["onnx_int8_dynamic"] for r in _rows.values() if "onnx_int8_dynamic" in r["speedup_vs_pytorch"]]
_fp32 = [r["speedup_vs_pytorch"]["onnx_fp32"] for r in _rows.values()]
_seg_agree = [r["agreement_with_pytorch"].get("onnx_int8_static") for k, r in _rows.items() if "segformer" in k]
_u = _rows.get("inria_e1_hackathon_unet", {})
_names = {"onnx_int8_static": "static int8", "onnx_fp32": "fp32 ONNX", "pytorch_fp32": "PyTorch",
          "onnx_int8_dynamic": "dynamic int8"}
_rec = ", ".join(f"{MODEL_NAMES_SHORT.get(k, k)}: {_names.get(r.get('recommended'), r.get('recommended'))}"
                 for k, r in _rows.items()) if _rows else PENDING
para("The demo runs on a CPU. Each model was exported to ONNX and run with ONNX Runtime, both in 32-bit floats and "
     "quantised to 8-bit integers (weights stored as int8, 4x smaller). Speed only matters if the output stays the "
     "same, so the table also gives how closely each engine's masks agree with PyTorch's, on the demo images "
     f"resized to 1024 x 1024 px ({OX.get('cpu_threads', PENDING)} CPU threads). The first attempt, dynamic "
     f"quantisation, made the models {_rng(_dyn, '{:.0f}')} times slower, because ONNX Runtime has no fast CPU kernel "
     "for the integer convolutions it produces. Static quantisation, calibrated on 24 image crops, also quantises "
     f"the activations ahead of time. It runs the building U-Net "
     f"{_u.get('speedup_vs_pytorch', {}).get('onnx_int8_static', 0):.1f} times faster with masks that agree at "
     f"{_u.get('agreement_with_pytorch', {}).get('onnx_int8_static', 0):.3f}, but on the SegFormer models it changes the "
     f"masks too much (agreement {_rng(_seg_agree, '{:.2f}')}). A likely cause is that the attention layers' "
     "activations span a much wider range than 8 bits covers well. Plain ONNX Runtime in fp32 changes nothing and "
     f"runs at {_rng(_fp32, '{:.2f}')} times PyTorch's speed"
     f"{', so on this CPU it is not a reliable gain' if _fp32 and min(_fp32) < 1.05 else ''}. The demo uses, "
     f"per model, the fastest engine whose masks agree with PyTorch's at 0.95 or better ({_rec}). Laptop timings "
     "vary between runs; Table 9 comes from one run on an otherwise idle machine.")
MODEL_NAMES = {"inria_e1_hackathon_unet": "E1 U-Net, buildings", "uavid_e1_hackathon_unet": "E1 U-Net, drone",
               "inria_e3_segformer_b2": "E3 SegFormer-B2, buildings", "uavid_e3_segformer_b2": "E3 SegFormer-B2, drone"}
rows = [["Model", "Engine", "Size (MB)", "Seconds / image", "Speed-up", "Agreement with PyTorch"]]
for r in OX.get("rows", []):
    for e, lab in (("pytorch_fp32", "PyTorch fp32"), ("onnx_fp32", "ONNX Runtime fp32"),
                   ("onnx_int8_dynamic", "ONNX int8, dynamic"), ("onnx_int8_static", "ONNX int8, static")):
        if e not in r["seconds_per_image"]:
            continue
        rows.append([MODEL_NAMES.get(r["model"], r["model"]), lab, r["size_mb"][e], r["seconds_per_image"][e], f"x{r['speedup_vs_pytorch'][e]:.2f}",
                     f"{r['agreement_with_pytorch'][e]:.4f}"])
if len(rows) == 1:
    rows.append([PENDING] * 6)
table(rows, "CPU inference engines (agreement: IoU of building masks, or share of pixels with the same class)",
      widths=[1.9, 1.3, 0.7, 0.9, 0.7, 1.0])

h3("Preprocessing: robustness to imaging conditions")
para("Survey imagery is often darker, hazier or softer than benchmark tiles. Every test tile was also scored after "
     "being darkened, veiled with haze, or blurred, with and without an automatic colour correction (each colour "
     "channel stretched so its 1st-99th percentile spans the full range). Plain inference, threshold 0.5.")
RB = SI.get("robustness", {}).get("iou", {})
rows = [["Condition", "E1 raw", "E1 + correction", f"{vlabel(SI.get('post_of', 'e3'))} raw", "+ correction"]]
bm = SI.get("post_of", "e3")
for c in ("clean", "dark", "haze", "blur"):
    rows.append([c] + [f"{RB[k]:.3f}" if k in RB else PENDING for k in
                       (f"e1|{c}|raw", f"e1|{c}|auto_levels", f"{bm}|{c}|raw", f"{bm}|{c}|auto_levels")])
table(rows, "Test IoU under degraded imaging conditions, with and without automatic colour correction",
      widths=[1.0, 1.0, 1.3, 1.5, 1.2])
if RB:
    para(f"The hackathon model loses {RB['e1|clean|raw'] - RB['e1|dark|raw']:.3f} IoU on dark and "
         f"{RB['e1|clean|raw'] - RB['e1|haze|raw']:.3f} on hazy images, and the colour correction recovers almost all "
         f"of it. The retrained model loses almost nothing on dark or hazy images (-{RB[f'{bm}|clean|raw'] - RB[f'{bm}|dark|raw']:.3f}, "
         f"-{RB[f'{bm}|clean|raw'] - RB[f'{bm}|haze|raw']:.3f}), so for it the correction is unnecessary. This is "
         "consistent with the colour and brightness augmentation in its training, though the retrained model also "
         "differs from the hackathon one in architecture and data, so the robustness cannot be credited to the "
         "augmentation alone. Blur is not helped by a colour fix. The demo therefore offers the correction as an option, off by default.")

h3("Cleaner masks and straight outlines")
para("Two post-processing steps were scored on the best model's predictions: filling small holes and dropping "
     "specks, and straightening each building's outline (wobble removed; a nearly rectangular building snapped "
     "to its rotated rectangle), as a surveyor would draw it.")
rows = [["Step", "Pixel IoU", "Building F1", "Count error"]]
for v, lab in ((bm, "Model output"), ("post_clean", "+ holes filled, specks dropped"), ("post_regular", "+ outlines straightened")):
    t = SI.get("test", {}).get(v, {})
    b = t.get("buildings", {}).get("final") or t.get("buildings", {}).get("cc") or {}
    rows.append([lab, sget(t, "pixels", "iou"), sget(b, "f1"), f"{b['count_error_pct']:+.1f}%" if b else PENDING])
table(rows, "Effect of post-processing on the Inria test tiles", widths=[2.6, 1.0, 1.0, 1.0])
para("Cleaning changes almost nothing, presumably because the model rarely leaves holes or specks. Straightening "
     "costs about 0.009 pixel IoU (a rectangle never matches a real roof edge to the pixel) and leaves the "
     "building-level score unchanged. The demo therefore straightens only the exported polygons and the drawn "
     "outlines, not the pixel masks.")

h3("Map output: GeoJSON")
para("A cadastral workflow needs vector outlines, not a coloured picture. The demo now turns each separated building "
     "into a polygon with its area and offers it as a GeoJSON file that QGIS or ArcGIS opens directly. When the "
     "upload is a GeoTIFF, its georeference is kept and the polygons come out in longitude and latitude, so they "
     "overlay on a base map or a village survey; for a plain photo the coordinates are metres from the image corner.")

# ================================================================== 4 CONCLUSION
h1("Conclusion")
h2("Goals/ Vision")
para("The goal was to turn the hackathon's models into a measured, explainable machine-learning system: know how "
     "good it is on images it has never seen, show why deep learning is needed, and improve it with controlled "
     "changes. The longer-term vision is the full CadastraAI pipeline (buildings, roads, parcels and land use, "
     "validated and exported to land records) running on survey drone imagery across India.")
h2("Delivered Solution")
bullets(["A restructured code base: a single ml/ package for data, training, evaluation and inference, with the "
         "hackathon demo kept under legacy/ and the full SIH web-GIS application unchanged.",
         f"Retrained models: buildings test IoU {g('inria_e5_segformer_b2_edge', *I_BEST, 'iou')} with a building count "
         f"within 1% of the truth (hackathon model with the same test-time settings {g(E1I, *I_BEST, 'iou')}, 23% too "
         f"few buildings); drone scenes test mIoU {g(BU, *U_BEST, 'miou')} (hackathon {g(E1U, *U_BEST, 'miou')}).",
         "A comparison of seven models under one protocol, from a classical Random Forest to CNNs and transformers, "
         "with confidence intervals for every gain.",
         "A fixed inference bug (predictions faded at image borders).",
         "Version 2: building-level scores and an edge head that separates touching buildings, a larger encoder "
         "trained on twice the building tiles, ensembles and multi-scale inference, bootstrap confidence intervals, "
         "ONNX / int8 CPU inference, and GeoJSON export of building outlines.",
         "29 unit tests (run by GitHub Actions on every push), reproducible Kaggle jobs, and a live laptop demo."])
para(D["credits"])
h2("Remaining Work")
bullets(["Fine-tune on Indian imagery (e.g. the hand-labelled Indian roofs and the UAVPal Bhopal drone survey used "
         "in the SIH finale system) and report scores on Indian test areas.",
         "Run E2a (new pipeline, old data) to separate the effect of the training pipeline from that of the extra data.",
         "Repeat each training run with several seeds: the bootstrap intervals cover variation in the test images, "
         "not in training.",
         "Train E6 (SegFormer-B4, all tiles) for its full schedule; the shortened run stopped while still improving.",
         "Make 8-bit inference work for SegFormer (quantisation-aware training, or keeping the attention layers in "
         "floating point), where plain static quantisation changes the masks too much.",
         "Feed the retrained building model into the SIH web-GIS application's model registry."])

# ================================================================== 5 REFERENCES
h1("References")
REFS = [
    "O. Ronneberger, P. Fischer and T. Brox, \"U-Net: Convolutional Networks for Biomedical Image Segmentation,\" in Proc. MICCAI, LNCS vol. 9351, pp. 234-241, 2015.",
    "K. He, X. Zhang, S. Ren and J. Sun, \"Deep Residual Learning for Image Recognition,\" in Proc. IEEE CVPR, pp. 770-778, 2016.",
    "E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez and P. Luo, \"SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers,\" in Proc. NeurIPS, 2021.",
    "E. Maggiori, Y. Tarabalka, G. Charpiat and P. Alliez, \"Can Semantic Labeling Methods Generalize to Any City? The Inria Aerial Image Labeling Benchmark,\" in Proc. IEEE IGARSS, pp. 3226-3229, 2017.",
    "Y. Lyu, G. Vosselman, G.-S. Xia, A. Yilmaz and M. Y. Yang, \"UAVid: A Semantic Segmentation Dataset for UAV Imagery,\" ISPRS Journal of Photogrammetry and Remote Sensing, vol. 165, pp. 108-119, 2020.",
    "L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
    "J. Long, E. Shelhamer and T. Darrell, \"Fully Convolutional Networks for Semantic Segmentation,\" in Proc. IEEE CVPR, pp. 3431-3440, 2015.",
    "F. Milletari, N. Navab and S.-A. Ahmadi, \"V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation,\" in Proc. 3DV, pp. 565-571, 2016.",
    "I. Loshchilov and F. Hutter, \"Decoupled Weight Decay Regularization,\" in Proc. ICLR, 2019.",
    "I. Loshchilov and F. Hutter, \"SGDR: Stochastic Gradient Descent with Warm Restarts,\" in Proc. ICLR, 2017.",
    "A. Tarvainen and H. Valpola, \"Mean Teachers Are Better Role Models: Weight-Averaged Consistency Targets Improve Semi-Supervised Deep Learning Results,\" in Proc. NeurIPS, 2017.",
    "S. Crommelinck, R. Bennett, M. Gerke, F. Nex, M. Y. Yang and G. Vosselman, \"Review of Automatic Feature Extraction from High-Resolution Optical Sensor Data for UAV-Based Cadastral Mapping,\" Remote Sensing, vol. 8, no. 8, art. 689, 2016.",
    "Ministry of Panchayati Raj, Government of India, \"SVAMITVA (Survey of Villages and Mapping with Improvised Technology in Village Areas) Scheme,\" 2020.",
    "P. Iakubovskii, \"Segmentation Models Pytorch,\" GitHub repository, https://github.com/qubvel-org/segmentation_models.pytorch, 2019.",
    "A. Paszke et al., \"PyTorch: An Imperative Style, High-Performance Deep Learning Library,\" in Proc. NeurIPS, 2019.",
    "L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff and H. Adam, \"Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation,\" in Proc. ECCV, 2018.",
    "A. Van Etten, D. Lindenbaum and T. M. Bacastow, \"SpaceNet: A Remote Sensing Dataset and Challenge Series,\" arXiv:1807.01232, 2018.",
]
for i, r in enumerate(REFS, 1):
    para(f"{i}. {r}", "Normal")

# ------------------------------------------------------------------ abstract (needs every result above)
_e5 = SI.get("test", {}).get("e5", {})
_b5 = BI_.get("variants", {}).get("e5", {})
ABSTRACT = (
    "Land records in India are still largely drawn by hand: surveyors trace buildings, roads and plot boundaries on "
    "drone or satellite images, which is slow and error-prone. CadastraAI, our Smart India Hackathon 2026 entry "
    "(problem statement 26012), automates the first step with deep learning: it finds every building in an aerial "
    "image and labels every pixel of a drone image as one of eight land-cover classes. This course project studies "
    "the machine-learning core of that system. We rebuilt the pipeline so that every model is scored on held-out "
    "test images no model trained on: 25 tiles of the Inria Aerial Image Labeling benchmark and the 150-frame UAVid "
    "test split. Under one protocol we then compared a classical Random Forest, the original hackathon U-Net, a "
    "U-Net trained with a new pipeline (random zoomed and rotated crops, colour augmentation, rare-class sampling, "
    "weight averaging), a SegFormer transformer, and a SegFormer with an extra edge output that separates touching "
    f"buildings. With flip test-time augmentation and a threshold tuned on validation images, the best building "
    f"model reaches a test IoU of {sget(_e5, 'pixels', 'iou')} against {g(E1I, *I_BEST, 'iou')} for the hackathon "
    f"model ({g(E0I, 'test', 'plain@val_threshold', 'overall', 'iou')} for the Random Forest), a gain of {_b5.get('gain_vs_e1', 0):+.3f} (95% bootstrap interval {ci(BI_, 'e5', 'gain_vs_e1_ci95')}); "
    f"it also counts buildings almost exactly ({sget(_e5, 'buildings', 'edge', 'count_error_pct', fmt='{:+.1f}')}%, "
    "where the hackathon model finds 23% too few). On drone scenes SegFormer reaches a test mIoU of "
    f"{g(BU, *U_BEST, 'miou')} against {g(E1U, *U_BEST, 'miou')} and {g(E0U, *U_PLAIN, 'miou')}, with the largest gains "
    "on people and parked cars. The study also fixed a bug that faded predictions along every image border, showed "
    "that the retrained models lose almost nothing on dark or hazy imagery where the hackathon model does, and found that ensembles add "
    "little. Training ran on free Kaggle GPUs; a laptop demo compares old and new models and exports building "
    "outlines as GeoJSON.")
set_text(P[139], ABSTRACT)

# ask Word to refresh the contents / lists when the file is opened
settings = doc.settings.element
uf = OxmlElement("w:updateFields")
uf.set(qn("w:val"), "true")
settings.append(uf)
doc.save(OUT)
print("wrote", OUT, "| figures:", fig_n[0], "tables:", tab_n[0], "| results found:", sorted(RS))
