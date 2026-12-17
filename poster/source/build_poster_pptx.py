"""Editable PowerPoint version of the ICVGIP 2026 poster (36 x 48 in).
Run: python3 build_poster_pptx.py -> output/SIMOF-Net_ICVGIP2026_poster.pptx
Markup in text: **bold**, ^^teal bold^^, !!red bold!!
"""
import os, re
from PIL import Image
from pptx import Presentation
from pptx.util import Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "output", "SIMOF-Net_ICVGIP2026_poster.pptx")
W, H = 2592, 3456
M, GAP = 60, 44
CW = (W - 2 * M - 2 * GAP) / 3
FONT = "Georgia"
TEAL, NAVY, RED, TINT, HL = "14857A", "16355F", "B3262E", "E6F1F1", "D4EBE8"
BODY, TBL, CAP = 28, 25, 22


def rgb(h): return RGBColor.from_string(h)
def P(v): return Emu(int(v * 12700))


prs = Presentation()
prs.slide_width, prs.slide_height = P(W), P(H)
s = prs.slides.add_slide(prs.slide_layouts[6])


def rect(x, y, w, h, fill=None, line=None):
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, P(x), P(y), P(w), P(h))
    if fill: sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    else: sh.fill.background()
    sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_runs(par, text, size, color="1B1B1B", bold=False, italic=False):
    for tok in re.split(r"(\*\*.+?\*\*|\^\^.+?\^\^|!!.+?!!)", text):
        if not tok: continue
        r = par.add_run(); f = r.font; f.name = FONT; f.size = Pt(size); f.italic = italic
        c, b = color, bold
        if tok.startswith("**"): tok, b = tok[2:-2], True
        elif tok.startswith("^^"): tok, b, c = tok[2:-2], True, TEAL
        elif tok.startswith("!!"): tok, b, c = tok[2:-2], True, RED
        r.text = tok; f.bold = b; f.color.rgb = rgb(c)


def est_h(paras, w, size):
    cpl = max(10, int(w / (size * 0.50)))
    lines = sum(max(1, -(-len(re.sub(r"\*\*|\^\^|!!", "", p)) // cpl)) for p in paras)
    return lines * size * 1.2 + len(paras) * size * 0.2 + 4


def textbox(x, y, w, paras, size=BODY, color="1B1B1B", align=PP_ALIGN.LEFT, bold=False, italic=False, h=None, name=None):
    h = h or est_h(paras, w, size)
    tb = s.shapes.add_textbox(P(x), P(y), P(w), P(h))
    if name: tb.name = name
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, t in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = align; par.space_after = Pt(size * 0.2)
        add_runs(par, t, size, color, bold, italic)
    return h


def picture(f, x, y, w):
    im = Image.open(os.path.join(A, f)); h = w * im.size[1] / im.size[0]
    s.shapes.add_picture(os.path.join(A, f), P(x), P(y), P(w), P(h))
    return h


def table(x, y, w, rows, colw, hl=(), left_cols=(0,)):
    rh = TBL * 1.9
    gs = s.shapes.add_table(len(rows), len(rows[0]), P(x), P(y), P(w), P(rh * len(rows)))
    t = gs.table
    tblPr = gs._element.graphic.graphicData.tbl.tblPr
    for a in ("firstRow", "bandRow"): tblPr.set(a, "0")
    for j, cw in enumerate(colw): t.columns[j].width = P(w * cw)
    for i, row in enumerate(rows):
        t.rows[i].height = P(rh)
        for j, val in enumerate(row):
            c = t.cell(i, j); c.margin_left = c.margin_right = P(8); c.margin_top = c.margin_bottom = P(3)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid(); c.fill.fore_color.rgb = rgb(HL if i in hl else "FFFFFF")
            par = c.text_frame.paragraphs[0]
            par.alignment = PP_ALIGN.LEFT if j in left_cols else PP_ALIGN.CENTER
            add_runs(par, str(val), TBL, bold=(i == 0 or i in hl))
    return rh * len(rows)


class Col:
    def __init__(self, i, y): self.x = M + i * (CW + GAP); self.y = y

    def section(self, title, items, h):
        tb = rect(self.x, self.y, CW, 68, TEAL); tb.name = f"Title: {title}"
        t = s.shapes.add_textbox(P(self.x + 14), P(self.y + 6), P(CW - 20), P(56)); t.name = f"Heading: {title}"
        tf = t.text_frame; tf.margin_left = tf.margin_top = tf.margin_bottom = 0
        add_runs(tf.paragraphs[0], title, 40, "FFFFFF", bold=True)
        body = rect(self.x, self.y + 68, CW, h, TINT); body.name = f"Body: {title}"
        y = self.y + 68 + 18; x = self.x + 18; w = CW - 36
        for it in items:
            k = it[0]
            if k == "text": y += textbox(x, y, w, it[1], size=it[2] if len(it) > 2 else BODY) + 2
            elif k == "eq": y += textbox(x, y, w, [it[1]], size=32, color=NAVY, align=PP_ALIGN.CENTER) + 6
            elif k == "cap": y += textbox(x, y, w, [it[1]], size=CAP, color="444444") + 6
            elif k == "img":
                iw = w * it[2]; y += picture(it[1], x + (w - iw) / 2, y, iw) + 6
            elif k == "qr":
                picture("qr_project.png", x, y, 160)
                textbox(x + 200, y + 6, w - 200, ["**Scan for the project page**: overview, method, results and figures.",
                        "^^pratyusha-code.github.io/projects/simof-net^^", "Datasets are not included; download them from their original sources."], 23)
                y += 170
            elif k == "table": y += table(x, y, w, it[1], it[2], it[3] if len(it) > 3 else ()) + 10
        h = max(h * 0 + (y - (self.y + 68)) + 4, 100); body.height = P(h)
        self.y += 68 + h + 36
        print(f'{title[:28]:28s} end={self.y:.0f}')
        assert self.y < 3430, 'column overflows footer'


# ---------------------------------------------------------------- header
s.shapes.add_picture(os.path.join(A, "logo_iiith.png"), P(M), P(40), P(560))
s.shapes.add_picture(os.path.join(A, "logo_icvgip.png"), P(W - M - 270), P(40), P(270))
textbox(M + 600, 38, W - 2 * M - 930, ["The Person Behind the Signal"], 96, NAVY, PP_ALIGN.CENTER, True, name="Title")
textbox(M + 600, 178, W - 2 * M - 930, ["Subject-Conditioned Multimodal Emotion Recognition"], 56, TEAL, PP_ALIGN.CENTER, name="Subtitle")
textbox(M + 380, 262, W - 2 * M - 710, ["Pratyusha Mitra¹˒²˒³     Maitreya Maity²˒³     U Deva Priyakumar¹˒³"], 40, align=PP_ALIGN.CENTER, name="Authors")
textbox(M + 380, 318, W - 2 * M - 710, ["¹CCNSB    ²IHub-Data    ³International Institute of Information Technology, Hyderabad, India"], 28, "333333", PP_ALIGN.CENTER, name="Affiliations")
textbox(M + 380, 358, W - 2 * M - 710, ["pratyusha.mitra@research.iiit.ac.in  ·  maitreya.maity@ihub-data.iiit.ac.in  ·  deva@iiit.ac.in"], 24, "555555", PP_ALIGN.CENTER, name="Emails")
ln = rect(M, 395, W - 2 * M, 5, TEAL)
rect(M + 40, 420, W - 2 * M - 80, 150, TINT).name = "Banner"
textbox(M + 60, 440, W - 2 * M - 120,
        ["Evaluated strictly on **unseen people**, subject-aware multimodal fusion gives ^^modest, dataset-dependent gains^^, and "
         "^^one unlabeled reference session^^ lifts egoEMOTION F1 to **31.0%**, but a shared token interface does !!not!! remove acquisition shift."],
        40, align=PP_ALIGN.CENTER, h=120, name="Banner text")

Y0 = 610
c1, c2, c3 = Col(0, Y0), Col(1, Y0), Col(2, Y0)

# ---------------------------------------------------------------- column 1
c1.section("Why the person matters", [("text", [
    "Emotion is not directly observable; autonomic and ocular responses differ across people. Wearable and egocentric sensors "
    "(e.g. egoEMOTION with Project Aria glasses) expose three coupled difficulties:",
    "•  **Heterogeneous sensors**: different rates, sizes, noise.",
    "•  **Missing signals**: blinks, lighting, lost skin contact.",
    "•  **Identity shortcuts**: random window splits reward recognising the person, not the emotion.",
    "We hold out ^^complete participants^^ in every experiment."])], 465)
c1.section("Overview", [("img", "teaser.png", 1.0),
    ("cap", "Modality tokens are fused with subject-adversarial regularisation; a separate path conditions on an unlabeled personal-reference session.")], 453)
c1.section("Contributions", [("text", [
    "•  **SIMOF-Net**: one 64-d semantic token per sensor family, fused by a compact cross-modal Transformer.",
    "•  **Joint objective**: classification + masked-token reconstruction + supervised contrastive + gradient-reversal subject adversary.",
    "•  **Personal-reference MLP**: descriptor-level conditioning on an unlabeled prototype (a separate track).",
    "•  **Honest evaluation** on egoEMOTION, CEAP-360VR, CASE: ablations, missing-modality and cross-dataset tests, including failures."])], 401)
c1.section("Protocol", [
    ("table", [["Dataset", "Subj.", "Inputs", "Task"],
               ["egoEMOTION", "43", "egocentric + wearable", "9 / 7 emotions"],
               ["CEAP-360VR", "32", "ocular, head, physiology", "quadrant-4"],
               ["CASE", "30", "ECG, EDA, RSP, EMG, SKT", "quadrant-4"]], [0.27, 0.11, 0.38, 0.24]),
    ("text", ["•  5-fold **subject-grouped** CV, inner subject-disjoint validation for early stopping.",
              "•  Normalisation from training subjects only; ResNet-18 is generic ImageNet, never fine-tuned on test people.",
              "•  5 seeds (7, 21, 42, 84, 123); mean ± std. Trial-level scoring on egoEMOTION."])], 448)
c1.section("Take-aways and limits", [("text", [
    "•  Person-specific context (**one unlabeled session**) helped more than token fusion on egoEMOTION.",
    "•  Gains of SIMOF-Net are **modest** and sometimes below simple temporal baselines.",
    "•  Small cohorts, stimulus-derived labels. Adversarial training is **not a privacy guarantee**; research use only, not covert or high-stakes deployment."], 25)], 430)

# ---------------------------------------------------------------- column 2
c2.section("SIMOF-Net architecture", [("img", "method.png", 0.92),
    ("cap", "Ocular instantiation. Physiology and motion use dataset-specific encoders with the same 64-d interface and fusion core."),
    ("text", ["•  **One token per sensor**: appearance (ResNet-18 + temporal Transformer), gaze, pupil/intensity, LBP-TOP texture; CEAP and CASE use physiology, ocular and head-motion or cardiac, EDA, respiration, thermal, EMG tokens.",
              "•  **Fusion**: 2-layer, 4-head Transformer over tokens; auxiliary heads are **discarded at inference**.",
              "•  **Missing sensor**: its token is swapped for a learned mask token, no retraining."]),
    ("eq", "L = L_emo + 0.2 L_mask + 0.1 L_con + 0.1 L_adv")], 945)
c2.section("Personal-reference MLP", [("text", [
    "An unlabeled reference session of the test person gives a prototype **p** = mean of its descriptors. A standalone MLP (128-48, GELU) sees"]),
    ("eq", "z = [ x ‖ p ‖ (x − p) ]"),
    ("text", ["No reference emotion labels are used. It shares no weights with the token Transformer, so its gains are **not** credited to token fusion."])], 390)
c2.section("egoEMOTION results", [
    ("table", [["Model (macro-F1 %)", "Cls", "Wear.", "Ego.", "All"],
               ["CNN", "9", "12.0", "23.0", "22.0"],
               ["WER", "9", "13.0", "22.0", "21.0"],
               ["SIMOF-Net (ours)", "9", "17.6", "28.9", "31.0 ± 1.4"]], [0.38, 0.1, 0.14, 0.14, 0.24], (3,)),
    ("text", ["SIMOF-Net reaches ^^31.0% all-modality F1^^."])], 400)
c2.section("CEAP-360VR and CASE", [
    ("table", [["Dataset / model", "Acc.", "Macro-F1"],
               ["CEAP · Mod-token Transformer", "37.45 ± 0.81", "35.57"],
               ["CEAP · SIMOF-Net", "39.42 ± 1.33", "36.77"],
               ["CASE · Descriptor MLP", "30.18 ± 2.49", "27.84"],
               ["CASE · SIMOF-Net", "32.75 ± 1.28", "28.59 ± 0.96"]], [0.5, 0.25, 0.25], (2, 4)),
    ("text", ["+1.97 acc / +1.20 F1 over the matched token Transformer on CEAP; on CASE it beats descriptor fusion but !!not the TCN!!. Removing reconstruction or contrastive terms lowers CASE F1."]),
    ("img", "case_model_comparison_ci95.png", 0.42),
    ("cap", "CASE quadrant-4 macro-F1, mean ± 95% CI over five seeds (SIMOF-Net in orange). The TCN is higher.")], 700)


# ---------------------------------------------------------------- column 3
c3.section("Subject adversary: small effect", [
    ("table", [["Macro-F1 %", "w/o adv.", "with adv.", "Δ"],
               ["egoEMOTION", "10.87", "10.95", "+0.08"],
               ["CEAP-360VR", "36.30", "36.55", "+0.25"],
               ["CASE", "28.74", "28.59", "−0.15"]], [0.34, 0.22, 0.22, 0.22]),
    ("text", ["Identity accuracy is near chance only on egoEMOTION (5.0% vs 4.35%); on CEAP it is 15% vs 5% chance. We call it **regularisation, not subject invariance**."]),
    ("img", "subject_discriminator_tradeoff.png", 0.95),
    ("cap", "Training-identity discriminator accuracy vs validation emotion performance.")], 575)
c3.section("Missing modalities", [("img", "ceap_modality_masking_robustness.png", 0.95),
    ("cap", "CEAP-360VR, one sensor family replaced by the mask token at test time."),
    ("text", ["•  CEAP: !!−9.2 F1!! without ocular behaviour, but ^^+2.1^^ without physiology (negative transfer).",
              "•  CASE: cardiac (−2.7) and facial EMG (−3.4) matter most; dropping respiration gains +0.8.",
              "•  Every omission stays operational, but its effect is modality-dependent."])], 556)
c3.section("Cross-dataset transfer", [
    ("text", ["Strict source-only CEAP ↔ CASE, macro-F1 %: in-domain **22.2 / 23.8** falls to !!10.0 / 8.6!! across datasets. A common token interface does not bridge acquisition and annotation shift; explicit domain adaptation is needed."]),
    ("img", "simof_source_target_transfer_heatmap.png", 0.75), ("cap", "Rows: training set. Columns: test set.")], 531)
c3.section("Project page and results", [("qr",)], 180)

# ---------------------------------------------------------------- footer
rect(M, 3384, W - 2 * M, 5, TEAL)
textbox(M, 3398, W - 2 * M, ["Project page: pratyusha-code.github.io/projects/simof-net  ·  ICVGIP 2026, Kolkata, 21–24 December 2026  ·  Paper #88  ·  CC BY 4.0"], 28, "444444", PP_ALIGN.CENTER, name="Footer")

prs.save(OUT)
print("saved", OUT)
