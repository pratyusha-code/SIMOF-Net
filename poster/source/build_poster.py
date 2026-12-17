"""Build the ICVGIP 2026 poster (36 x 48 in, portrait) with PyMuPDF.
Run:  python3 -I build_poster.py   ->  ../poster_ICVGIP2026/SIMOF-Net_ICVGIP2026_poster.pdf
"""
import os, fitz
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "assets")
OUT = os.path.join(HERE, "output", "SIMOF-Net_ICVGIP2026_poster.pdf")
W, H = 36 * 72, 48 * 72            # 2592 x 3456 pt
M, GAP, COLS = 60, 44, 3
CW = (W - 2 * M - GAP * (COLS - 1)) / COLS
TEAL, NAVY, MAG, TINT = "#14857a", "#16355f", "#b3262e", "#e6f1f1"

FONT_DIR = os.environ.get("POSTER_FONT_DIR", "/System/Library/Fonts/Supplemental/")   # needs Georgia*.ttf
arch = fitz.Archive(FONT_DIR)
CSS = f"""
@font-face {{ font-family: G; src: url(Georgia.ttf); }}
@font-face {{ font-family: G; font-weight: bold; src: url("Georgia Bold.ttf"); }}
@font-face {{ font-family: G; font-style: italic; src: url("Georgia Italic.ttf"); }}
* {{ font-family: G; }}
body {{ font-size: 26pt; color: #1b1b1b; line-height: 1.22; }}
b {{ font-weight: bold; }} .t {{ color: {TEAL}; font-weight: bold; }} .r {{ color: {MAG}; font-weight: bold; }}
li {{ margin-bottom: 6pt; }} ul {{ margin: 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: 23pt; }}
th {{ border-top: 3pt solid #333; border-bottom: 2pt solid #333; padding: 5pt 6pt; text-align: center; }}
td {{ padding: 5pt 6pt; text-align: center; }}
td.l, th.l {{ text-align: left; }}
tr.hl td {{ background-color: #d4ebe8; font-weight: bold; }}
tr.last td {{ border-bottom: 3pt solid #333; }}
.cap {{ font-size: 21pt; color: #444; }}
.eq {{ font-size: 30pt; text-align: center; color: {NAVY}; }}
"""

doc = fitz.open()
page = doc.new_page(width=W, height=H)


def rgb(h):
    h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def measure(html, w):
    sp = fitz.open().new_page(width=w + 10, height=6000)
    spare, _ = sp.insert_htmlbox(fitz.Rect(0, 0, w, 6000), html, css=CSS, archive=arch)
    assert spare >= 0, "measure overflow"
    return 6000 - spare + 4


class Col:
    def __init__(self, i, y0):
        self.x = M + i * (CW + GAP); self.y = y0

    def section(self, title, items):
        pad = 18
        tb = fitz.Rect(self.x, self.y, self.x + CW, self.y + 74)
        page.draw_rect(tb, color=None, fill=rgb(TEAL))
        page.insert_htmlbox(fitz.Rect(tb.x0 + 14, tb.y0 + 4, tb.x1, tb.y1),
                            f'<span style="color:white;font-weight:bold;font-size:40pt">{title}</span>',
                            css=CSS, archive=arch)
        y = tb.y1
        blocks = []
        for it in items:
            if it[0] == "html":
                blocks.append(("html", it[1], measure(it[1], CW - 2 * pad)))
            else:
                f, frac, cap = it[1], it[2], (it[3] if len(it) > 3 else "")
                im = Image.open(os.path.join(A, f)); iw = (CW - 2 * pad) * frac
                ih = iw * im.size[1] / im.size[0]
                ch = measure(f'<div class="cap">{cap}</div>', CW - 2 * pad) if cap else 0
                blocks.append(("img", (f, iw, ih, cap, ch), ih + 8 + ch))
        total = pad + sum(b[2] + pad - 6 for b in blocks)
        box = fitz.Rect(self.x, y, self.x + CW, y + total)
        page.draw_rect(box, color=None, fill=rgb(TINT))
        yy = y + pad
        for kind, data, h in blocks:
            if kind == "html":
                page.insert_htmlbox(fitz.Rect(self.x + pad, yy, self.x + CW - pad, yy + h + 40), data, css=CSS, archive=arch)
            else:
                f, iw, ih, cap, ch = data
                x0 = self.x + (CW - iw) / 2
                page.draw_rect(fitz.Rect(x0, yy, x0 + iw, yy + ih), color=None, fill=(1, 1, 1))
                page.insert_image(fitz.Rect(x0, yy, x0 + iw, yy + ih), filename=os.path.join(A, f))
                if cap:
                    page.insert_htmlbox(fitz.Rect(self.x + pad, yy + ih + 8, self.x + CW - pad, yy + ih + 8 + ch + 30),
                                        f'<div class="cap">{cap}</div>', css=CSS, archive=arch)
            yy += h + pad - 6
        self.y = box.y1 + 36
        print(f'  {title[:30]:30s} h={box.height:.0f} end={self.y:.0f}')
        return box


# ------------------------------------------------------------------ header
page.insert_image(fitz.Rect(M, 40, M + 560, 330), filename=os.path.join(A, "logo_iiith.png"), keep_proportion=True)
page.insert_image(fitz.Rect(W - M - 270, 40, W - M, 320), filename=os.path.join(A, "logo_icvgip.png"), keep_proportion=True)
page.insert_htmlbox(fitz.Rect(M + 600, 38, W - M - 330, 200),
    f'<div style="text-align:center;font-size:96pt;font-weight:bold;color:{NAVY};line-height:1.0">The Person Behind the Signal</div>', css=CSS, archive=arch)
page.insert_htmlbox(fitz.Rect(M + 600, 178, W - M - 330, 255),
    f'<div style="text-align:center;font-size:56pt;color:{TEAL}">Subject-Conditioned Multimodal Emotion Recognition</div>', css=CSS, archive=arch)
authors = (
    '<div style="text-align:center;font-size:40pt">'
    'Pratyusha Mitra<sup>1,2,3</sup> &nbsp;&nbsp;&nbsp; Maitreya Maity<sup>2,3</sup> &nbsp;&nbsp;&nbsp; U Deva Priyakumar<sup>1,3</sup></div>'
    '<div style="text-align:center;font-size:28pt;color:#333;margin-top:6pt">'
    '<sup>1</sup>CCNSB &nbsp;&nbsp; <sup>2</sup>IHub-Data &nbsp;&nbsp; <sup>3</sup>International Institute of Information Technology, Hyderabad, India</div>'
    '<div style="text-align:center;font-size:24pt;color:#555;margin-top:2pt">'
    'pratyusha.mitra@research.iiit.ac.in &nbsp;·&nbsp; maitreya.maity@ihub-data.iiit.ac.in &nbsp;·&nbsp; deva@iiit.ac.in</div>')
page.insert_htmlbox(fitz.Rect(M + 380, 250, W - M - 330, 400), authors, css=CSS, archive=arch)
page.draw_line((M, 395), (W - M, 395), color=rgb(TEAL), width=5)

# ------------------------------------------------------------------ banner
bn = fitz.Rect(M + 40, 420, W - M - 40, 570)
page.draw_rect(bn, color=None, fill=rgb(TINT))
page.insert_htmlbox(fitz.Rect(bn.x0 + 20, bn.y0 + 12, bn.x1 - 20, bn.y1),
    '<div style="text-align:center;font-size:40pt">Evaluated strictly on <b>unseen people</b>, subject-aware multimodal fusion gives '
    '<span class="t">modest, dataset-dependent gains</span>, and <span class="t">one unlabeled reference session</span> '
    'lifts egoEMOTION F1 to <b>31.0%</b>, but a shared token interface does <span class="r">not</span> remove acquisition shift.</div>',
    css=CSS, archive=arch)

Y0 = 610
c1, c2, c3 = Col(0, Y0), Col(1, Y0), Col(2, Y0)

# ------------------------------------------------------------------ column 1
c1.section("Why the person matters", [("html",
    "<p>Emotion is not directly observable; autonomic and ocular responses differ across people. Wearable and egocentric "
    "sensors (e.g. egoEMOTION with Project Aria glasses) expose three coupled difficulties:</p>"
    "<ul><li><b>Heterogeneous sensors</b>: different rates, sizes, noise.</li>"
    "<li><b>Missing signals</b>: blinks, lighting, lost skin contact.</li>"
    "<li><b>Identity shortcuts</b>: random window splits reward recognising the <i>person</i>, not the emotion.</li></ul>"
    "<p>We hold out <span class='t'>complete participants</span> in every experiment.</p>")])
c1.section("Overview", [("img", "teaser.png", 1.0,
    "Modality tokens are fused with subject-adversarial regularisation; a separate path conditions on an unlabeled personal-reference session.")])
c1.section("Contributions", [("html",
    "<ul><li><b>SIMOF-Net</b>: one 64-d semantic token per sensor family, fused by a compact cross-modal Transformer.</li>"
    "<li><b>Joint objective</b>: classification + masked-token reconstruction + supervised contrastive + gradient-reversal subject adversary.</li>"
    "<li><b>Personal-reference MLP</b>: descriptor-level conditioning on an unlabeled prototype (a separate track).</li>"
    "<li><b>Honest evaluation</b> on egoEMOTION, CEAP-360VR, CASE: ablations, missing-modality and cross-dataset tests, including failures.</li></ul>")])
c1.section("Protocol", [("html",
    "<table><tr><th class='l'>Dataset</th><th>Subj.</th><th class='l'>Inputs</th><th>Task</th></tr>"
    "<tr><td class='l'>egoEMOTION</td><td>43</td><td class='l'>egocentric + wearable</td><td>9 / 7 emotions</td></tr>"
    "<tr><td class='l'>CEAP-360VR</td><td>32</td><td class='l'>ocular, head, physiology</td><td>quadrant-4</td></tr>"
    "<tr class='last'><td class='l'>CASE</td><td>30</td><td class='l'>ECG, EDA, RSP, EMG, SKT</td><td>quadrant-4</td></tr></table>"
    "<ul style='margin-top:10pt'><li>5-fold <b>subject-grouped</b> CV, inner subject-disjoint validation for early stopping.</li>"
    "<li>Normalisation from training subjects only; ResNet-18 is generic ImageNet, never fine-tuned on test people.</li>"
    "<li>5 seeds (7, 21, 42, 84, 123); mean ± std. Trial-level scoring on egoEMOTION.</li></ul>")])

c1.section("Take-aways and limits", [("html",
    "<ul><li>Person-specific context (<b>one unlabeled session</b>) helped more than token fusion on egoEMOTION.</li>"
    "<li>Gains of SIMOF-Net are <b>modest</b> and sometimes below simple temporal baselines.</li>"
    "<li>Small cohorts, stimulus-derived labels. Adversarial training is <b>not a privacy guarantee</b>; research use only, not covert or high-stakes deployment.</li></ul>")])

# ------------------------------------------------------------------ column 2
c2.section("SIMOF-Net architecture", [
    ("img", "method.png", 1.0, "Ocular instantiation. Physiology and motion use dataset-specific encoders with the same 64-d interface and fusion core."),
    ("html",
    "<ul><li><b>One token per sensor</b>: appearance (ResNet-18 + temporal Transformer), gaze, pupil/intensity, LBP-TOP texture; "
    "CEAP and CASE use physiology, ocular and head-motion or cardiac, EDA, respiration, thermal, EMG tokens.</li>"
    "<li><b>Fusion</b>: 2-layer, 4-head Transformer over tokens; auxiliary heads are <b>discarded at inference</b>.</li>"
    "<li><b>Missing sensor</b>: its token is swapped for a learned mask token, no retraining.</li></ul>"
    "<div class='eq'>ℒ = ℒ<sub>emo</sub> + 0.2 ℒ<sub>mask</sub> + 0.1 ℒ<sub>con</sub> + 0.1 ℒ<sub>adv</sub></div>")])
c2.section("Personal-reference MLP", [("html",
    "<p>An unlabeled reference session of the test person gives a prototype <b>p</b> = mean of its descriptors. A standalone MLP (128-48, GELU) "
    "sees</p><div class='eq'><b>z</b> = [ <b>x</b> ∥ <b>p</b> ∥ (<b>x</b> − <b>p</b>) ]</div>"
    "<p>No reference emotion labels are used. It shares no weights with the token Transformer, so its gains are <b>not</b> credited to token fusion.</p>")])
c2.section("egoEMOTION results", [("html",
    "<table><tr><th class='l'>Model (macro-F1 %)</th><th>Cls</th><th>Wear.</th><th>Ego.</th><th>All</th></tr>"
    "<tr><td class='l'>CNN</td><td>9</td><td>12.0</td><td>23.0</td><td>22.0</td></tr>"
    "<tr><td class='l'>WER</td><td>9</td><td>13.0</td><td>22.0</td><td>21.0</td></tr>"
    "<tr class='hl last'><td class='l'>SIMOF-Net (ours)</td><td>9</td><td>17.6</td><td>28.9</td><td>31.0 ± 1.4</td></tr></table>"
    "<p style='margin-top:8pt'>SIMOF-Net reaches <span class='t'>31.0% all-modality F1</span>.</p>")])
c2.section("CEAP-360VR and CASE", [("html",
    "<table><tr><th class='l'>Dataset / model</th><th>Acc.</th><th>Macro-F1</th></tr>"
    "<tr><td class='l'>CEAP · Mod-token Transformer</td><td>37.45 ± 0.81</td><td>35.57</td></tr>"
    "<tr class='hl'><td class='l'>CEAP · SIMOF-Net</td><td>39.42 ± 1.33</td><td>36.77</td></tr>"
    "<tr><td class='l'>CASE · Descriptor MLP</td><td>30.18 ± 2.49</td><td>27.84</td></tr>"
    "<tr class='hl last'><td class='l'>CASE · SIMOF-Net</td><td>32.75 ± 1.28</td><td>28.59 ± 0.96</td></tr></table>"
    "<p style='margin-top:8pt'>+1.97 acc / +1.20 F1 over the matched token Transformer on CEAP; on CASE it beats descriptor fusion but "
    "<span class='r'>not the TCN</span>. Removing reconstruction or contrastive terms lowers CASE F1.</p>"),
    ("img", "case_model_comparison_ci95.png", 0.5, "CASE quadrant-4 macro-F1, mean ± 95% CI over five seeds (SIMOF-Net in orange). The TCN is higher.")])
CASEFIG=1

def code_section(col):
    h = 190
    tb = fitz.Rect(col.x, col.y, col.x + CW, col.y + 68)
    page.draw_rect(tb, color=None, fill=rgb(TEAL))
    page.insert_htmlbox(fitz.Rect(tb.x0 + 14, tb.y0 + 4, tb.x1, tb.y1), '<span style="color:white;font-weight:bold;font-size:40pt">Project page and results</span>', css=CSS, archive=arch)
    box = fitz.Rect(col.x, tb.y1, col.x + CW, tb.y1 + h)
    page.draw_rect(box, color=None, fill=rgb(TINT))
    q = 160; qy = box.y0 + (h - q) / 2
    page.draw_rect(fitz.Rect(col.x + 18, qy, col.x + 18 + q, qy + q), color=None, fill=(1, 1, 1))
    page.insert_image(fitz.Rect(col.x + 18, qy, col.x + 18 + q, qy + q), filename=os.path.join(A, "qr_project.png"))
    txt = ('<div><b>Scan for the project page</b>: overview, method, results and figures.</div>'
           f'<div style="margin-top:8pt;font-size:23pt;color:{TEAL};font-weight:bold">pratyusha-code.github.io/projects/simof-net</div>'
           '<div style="margin-top:8pt;font-size:20pt;color:#444">Datasets are not included; download them from their original sources.</div>')
    spare, _ = page.insert_htmlbox(fitz.Rect(col.x + q + 40, box.y0 + 12, col.x + CW - 14, box.y1 - 4), txt, css=CSS, archive=arch)
    assert spare >= 0, "code section text overflow"
    col.y = box.y1 + 36


# ------------------------------------------------------------------ column 3
c3.section("Subject adversary: small effect", [("html",
    "<table><tr><th class='l'>Macro-F1 %</th><th>w/o adv.</th><th>with adv.</th><th>Δ</th></tr>"
    "<tr><td class='l'>egoEMOTION</td><td>10.87</td><td>10.95</td><td>+0.08</td></tr>"
    "<tr><td class='l'>CEAP-360VR</td><td>36.30</td><td>36.55</td><td>+0.25</td></tr>"
    "<tr class='last'><td class='l'>CASE</td><td>28.74</td><td>28.59</td><td>−0.15</td></tr></table>"
    "<p style='margin-top:8pt'>Identity accuracy is near chance only on egoEMOTION (5.0% vs 4.35%); on CEAP it is 15% vs 5% chance. "
    "We call it <b>regularisation, not subject invariance</b>.</p>"),
    ("img", "subject_discriminator_tradeoff.png", 0.95, "Training-identity discriminator accuracy vs validation emotion performance.")])

c3.section("Missing modalities", [
    ("img", "ceap_modality_masking_robustness.png", 0.95, "CEAP-360VR, one sensor family replaced by the mask token at test time."),
    ("html",
    "<ul><li>CEAP: <span class='r'>−9.2 F1</span> without ocular behaviour, but <span class='t'>+2.1</span> without physiology (negative transfer).</li>"
    "<li>CASE: cardiac (−2.7) and facial EMG (−3.4) matter most; dropping respiration gains +0.8.</li>"
    "<li>Every omission stays operational, but its effect is modality-dependent.</li></ul>")])
c3.section("Cross-dataset transfer", [
    ("html",
    "<p>Strict source-only CEAP ↔ CASE, macro-F1 %: in-domain <b>22.2 / 23.8</b> falls to <span class='r'>10.0 / 8.6</span> across datasets. "
    "A common token interface does not bridge acquisition and annotation shift; explicit domain adaptation is needed.</p>"),
    ("img", "simof_source_target_transfer_heatmap.png", 0.75, "Rows: training set. Columns: test set.")])

code_section(c3)

print("column bottoms", round(c1.y), round(c2.y), round(c3.y), "limit", 3370)

# ------------------------------------------------------------------ footer
page.draw_line((M, 3384), (W - M, 3384), color=rgb(TEAL), width=5)
page.insert_htmlbox(fitz.Rect(M, 3396, W - M, H - 8),
    '<div style="text-align:center;font-size:28pt;color:#444">Project page: pratyusha-code.github.io/projects/simof-net &nbsp;·&nbsp; ICVGIP 2026, Kolkata, 21–24 December 2026 &nbsp;·&nbsp; Paper #88 &nbsp;·&nbsp; CC BY 4.0</div>', css=CSS, archive=arch)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
doc.save(OUT, deflate=True, garbage=3)
print("saved", OUT)
