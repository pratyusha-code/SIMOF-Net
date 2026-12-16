from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.dml.color import RGBColor
from pptx.chart.data import ChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.text import MSO_AUTO_SIZE
from PIL import Image

ROOT = Path('/path/to/Downloads/research_PART2')
OUT = ROOT / 'SIMOF_Net_Meeting_Presentation_V4_CASE_Results.pptx'
FIG = ROOT / 'figures'

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

NAVY = RGBColor(10, 32, 73)
BLUE = RGBColor(32, 103, 190)
TEAL = RGBColor(0, 133, 145)
ORANGE = RGBColor(232, 119, 34)
RED = RGBColor(193, 50, 61)
GREEN = RGBColor(43, 126, 73)
INK = RGBColor(31, 41, 55)
MUTED = RGBColor(93, 105, 121)
LIGHT = RGBColor(243, 247, 251)
LINE = RGBColor(214, 222, 232)
WHITE = RGBColor(255, 255, 255)
PALE_BLUE = RGBColor(231, 240, 251)
PALE_TEAL = RGBColor(226, 245, 244)
PALE_ORANGE = RGBColor(253, 239, 225)
PALE_RED = RGBColor(252, 233, 235)

def rect(slide, x, y, w, h, fill, line=None, radius=False):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line or fill
    return shape

def textbox(slide, text, x, y, w, h, size=20, color=INK, bold=False,
            font='Aptos', align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
            margin=0.05):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    r.font.name = font; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
    return box

def rich_textbox(slide, runs, x, y, w, h, size=18, color=INK, margin=0.07,
                 valign=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]; p.alignment = align
    for text, opts in runs:
        r = p.add_run(); r.text = text
        r.font.name = 'Aptos'; r.font.size = Pt(opts.get('size', size))
        r.font.bold = opts.get('bold', False); r.font.color.rgb = opts.get('color', color)
    return box

def add_bullets(slide, items, x, y, w, h, size=18, color=INK, gap=8):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = Inches(.08); tf.margin_right = Inches(.05)
    tf.margin_top = tf.margin_bottom = Inches(.03)
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = text; p.level = level; p.font.name = 'Aptos'
        p.font.size = Pt(size - level*2); p.font.color.rgb = color
        p.space_after = Pt(gap if level == 0 else 4)
        p.bullet = True
    return box

def title(slide, text, kicker=None, num=None):
    if kicker:
        textbox(slide, kicker.upper(), .55, .23, 7.0, .28, 10, TEAL, True)
    textbox(slide, text, .55, .52, 11.9, .55, 27, NAVY, True)
    rect(slide, .55, 1.14, 1.15, .045, TEAL)
    if num is not None:
        textbox(slide, f'{num:02d}', 12.35, .3, .45, .3, 10, MUTED, True, align=PP_ALIGN.RIGHT)

def footer(slide, text='SIMOF-Net • Meeting Draft V1'):
    rect(slide, .55, 7.17, 12.23, .012, LINE)
    textbox(slide, text, .55, 7.22, 6, .18, 8, MUTED)

def add_image_contain(slide, path, x, y, w, h):
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w/iw, h/ih)
    pw, ph = iw*scale, ih*scale
    return slide.shapes.add_picture(str(path), Inches(x+(w-pw)/2), Inches(y+(h-ph)/2),
                                    width=Inches(pw), height=Inches(ph))

def card(slide, x, y, w, h, heading, body, accent=BLUE, fill=WHITE, number=None):
    rect(slide, x, y, w, h, fill, LINE, True)
    rect(slide, x, y, .07, h, accent, accent, True)
    if number:
        rect(slide, x+.2, y+.18, .38, .38, accent, accent, True)
        textbox(slide, str(number), x+.2, y+.19, .38, .32, 12, WHITE, True,
                align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        hx = x+.7
    else: hx = x+.22
    textbox(slide, heading, hx, y+.16, w-(hx-x)-.15, .34, 16, NAVY, True)
    textbox(slide, body, x+.22, y+.62, w-.42, h-.74, 12.5, MUTED)

def add_table(slide, data, x, y, w, h, widths=None, font_size=12,
              header_fill=NAVY, highlight_rows=None, negative_rows=None):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    if widths:
        for i, frac in enumerate(widths): table.columns[i].width = Inches(w*frac)
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r,c); cell.text = str(data[r][c])
            cell.margin_left = cell.margin_right = Inches(.06)
            cell.margin_top = cell.margin_bottom = Inches(.035)
            cell.fill.solid()
            if r == 0: fill = header_fill
            elif negative_rows and r in negative_rows: fill = PALE_RED
            elif highlight_rows and r in highlight_rows: fill = PALE_TEAL
            else: fill = WHITE if r % 2 else LIGHT
            cell.fill.fore_color.rgb = fill
            tf = cell.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in tf.paragraphs:
                p.font.name='Aptos'; p.font.size=Pt(font_size)
                p.font.bold = (r == 0 or (highlight_rows and r in highlight_rows and c in (0,1)))
                p.font.color.rgb = WHITE if r == 0 else INK
                p.alignment = PP_ALIGN.LEFT if c < 2 else PP_ALIGN.CENTER
    return table

def add_bar_chart(slide, categories, series, x, y, w, h, colors):
    data = ChartData(); data.categories = categories
    for name, vals in series: data.add_series(name, vals)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y),
                                   Inches(w), Inches(h), data).chart
    chart.has_legend = True; chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.font.size = Pt(10); chart.legend.include_in_layout = False
    chart.value_axis.minimum_scale = 0; chart.value_axis.maximum_scale = 70
    chart.value_axis.major_unit = 10; chart.value_axis.has_major_gridlines = True
    chart.value_axis.tick_labels.font.size = Pt(9)
    chart.category_axis.tick_labels.font.size = Pt(10)
    chart.has_title = False
    for idx, ser in enumerate(chart.series):
        ser.format.fill.solid(); ser.format.fill.fore_color.rgb = colors[idx]
        ser.format.line.color.rgb = colors[idx]
        ser.has_data_labels = True; ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
        ser.data_labels.font.size = Pt(9); ser.data_labels.number_format = '0.0'
    return chart

# 1 — title
s = prs.slides.add_slide(prs.slide_layouts[6])
rect(s, 0, 0, 13.333, 7.5, NAVY)
rect(s, .65, .62, .12, 5.95, TEAL)
textbox(s, 'RESEARCH MEETING • DRAFT V1', 1.05, .74, 6.5, .3, 12, RGBColor(119,211,214), True)
textbox(s, 'The Person Behind\nthe Signal', 1.02, 1.28, 7.3, 1.65, 42, WHITE, True)
textbox(s, 'Subject-Conditioned Multimodal Emotion Recognition', 1.05, 3.12, 7.4, .75, 22, RGBColor(210,226,244), False)
textbox(s, 'Motivation • Methodology • Cross-dataset evidence • Limitations', 1.05, 4.25, 7.2, .45, 14, WHITE)
rect(s, 8.9, 1.02, 3.65, 4.75, RGBColor(15,48,96), RGBColor(60,112,176), True)
add_image_contain(s, FIG/'subject_aware_teaser_prof_v1.png', 9.12, 1.26, 3.2, 4.25)
textbox(s, 'Pratyusha Mitra  |  ICVGIP 2026', 1.05, 6.57, 6.5, .3, 12, RGBColor(170,194,221))

# 2 — motivation
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'Why this problem needs a subject-aware solution', 'Motivation', 2)
card(s,.55,1.45,3.85,2.05,'Heterogeneous signals','Eye appearance, gaze, pupil dynamics, texture and physiology differ in scale, sampling rate and reliability.',BLUE,PALE_BLUE,'1')
card(s,4.74,1.45,3.85,2.05,'People respond differently','The same stimulus can produce different observable responses across participants; identity can become an unintended shortcut.',TEAL,PALE_TEAL,'2')
card(s,8.93,1.45,3.85,2.05,'Sensors are not always present','A model trained on a fixed concatenation can fail when a modality is noisy, absent or unavailable in another dataset.',ORANGE,PALE_ORANGE,'3')
rect(s,.8,4.02,11.75,1.6,NAVY,NAVY,True)
textbox(s,'Core question',1.12,4.27,2.0,.3,13,RGBColor(119,211,214),True)
textbox(s,'Can we preserve emotion-relevant information while reducing subject-specific bias and dependence on any single sensor?',1.12,4.72,10.95,.65,25,WHITE,True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
textbox(s,'Design target: unseen-subject recognition under strict subject-disjoint evaluation.',2.15,6.04,9.0,.4,15,NAVY,True,align=PP_ALIGN.CENTER)
footer(s)

# 3 — previous approach
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'What the earlier approach taught us', 'Failure analysis', 3)
rect(s,.55,1.4,7.25,4.65,WHITE,LINE,True); add_image_contain(s,FIG/'icvgip_ocular_facial_early_fusion_framework.png',.72,1.58,6.9,4.25)
textbox(s,'Earlier pipeline',.75,5.77,2,.3,12,NAVY,True)
textbox(s,'Engineered descriptors → early concatenation → ExtraTrees',2.1,5.77,5.3,.3,12,MUTED)
card(s,8.12,1.4,4.65,1.35,'Best fixed-test result','ExtraTrees: 37.04% accuracy / 37.72% macro-F1',GREEN,PALE_TEAL)
card(s,8.12,2.98,4.65,2.15,'Deep temporal models failed','TCN and BiLSTM: 7.41% accuracy. CNN–LSTM: 16.67%. Gated fusion: 22.22%. More capacity did not solve limited data, subject variation or fusion mismatch.',RED,PALE_RED)
textbox(s,'Lesson → structure the representation by modality and explicitly address subject effects.',8.28,5.45,4.3,.68,17,NAVY,True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
footer(s)

# 4 — design response
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'From observed failure to architectural choice', 'Design logic', 4)
rows=[
 ('Observed issue','Design response','Intended effect'),
 ('Flat concatenation mixes feature scales','One semantic token per modality','Preserve modality identity and equalize representational budget'),
 ('Missing/noisy sensors','Random token masking + reconstruction','Learn cross-modal predictability and graceful degradation'),
 ('Emotion classes overlap','Supervised contrastive objective','Organize the fused space by emotion'),
 ('Identity leaks into features','Gradient-reversal subject head','Discourage subject-identifying shortcuts'),
 ('Different personal baselines','Optional unlabeled personal prototype','Represent target relative to the individual')]
add_table(s,rows,.65,1.45,12.0,4.75,[.25,.31,.44],12,highlight_rows=[5])
rect(s,.92,6.42,11.45,.48,PALE_BLUE,PALE_BLUE,True)
textbox(s,'Two complementary routes: subject invariance without identity at inference + optional personal reference when a prior session exists.',1.1,6.5,11.05,.28,13,NAVY,True,align=PP_ALIGN.CENTER)
footer(s)

# 5 — overview
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'SIMOF-Net: end-to-end overview', 'Proposed methodology', 5)
rect(s,.5,1.25,12.33,5.55,WHITE,LINE,True)
add_image_contain(s,FIG/'simof_net_methodology_prof_v1.png',.62,1.34,12.08,5.35)
footer(s,'SIMOF-Net • Full proposed architecture; auxiliary heads are removed at inference')

# 6 — encoders
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'Unit 1 — modality-specific encoders', 'Architecture walkthrough', 6)
card(s,.55,1.4,3.0,2.1,'Appearance token','Eye-region frames → pretrained ResNet-18 → temporal Transformer. Captures visual appearance and ordered change.',BLUE,PALE_BLUE,'A')
card(s,3.72,1.4,3.0,2.1,'Gaze token','Horizontal/vertical gaze sequence → two-layer 1-D temporal encoder. Captures short directional patterns.',TEAL,PALE_TEAL,'B')
card(s,6.89,1.4,3.0,2.1,'Ocular-dynamics token','Pupil + eye-region intensity → separate 1-D encoder. Keeps positional and photometric signals distinct.',ORANGE,PALE_ORANGE,'C')
card(s,10.06,1.4,2.72,2.1,'Texture token','LBP-TOP sequence → projection MLP. Represents local appearance and motion texture.',RGBColor(112,70,160),RGBColor(241,235,249),'D')
rect(s,.85,4.05,11.65,1.35,NAVY,NAVY,True)
textbox(s,'Why tokens instead of one feature vector?',1.15,4.27,3.4,.35,15,RGBColor(119,211,214),True)
textbox(s,'Each modality receives a fixed representational budget; attention can learn sample-dependent interactions without erasing modality identity.',4.2,4.18,7.9,.67,20,WHITE,True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
textbox(s,'Dataset adapters explicitly mark unavailable branches; they are never replaced with invented signals.',1.45,5.91,10.45,.4,15,RED,True,align=PP_ALIGN.CENTER)
footer(s)

# 7 — fusion/objectives
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'Units 2–3 — fusion and training objectives', 'Architecture walkthrough', 7)
card(s,.55,1.4,3.75,1.38,'Cross-modal Transformer','2 layers, 4 attention heads; modality embeddings preserve token semantics.',BLUE,PALE_BLUE,'1')
card(s,.55,3.02,3.75,1.38,'Emotion head','Layer-normalized fused [CLS] representation → class probabilities.',GREEN,PALE_TEAL,'2')
card(s,.55,4.64,3.75,1.38,'Inference graph','Encoders + fusion + emotion head only. Auxiliary heads add no deployed branch.',NAVY,LIGHT,'3')
card(s,4.72,1.4,3.72,1.38,'Masked reconstruction','Predict a masked modality token from the fused representation.',ORANGE,PALE_ORANGE,'A')
card(s,4.72,3.02,3.72,1.38,'Supervised contrastive','Pull same-emotion representations together; separate different emotions.',RED,PALE_RED,'B')
card(s,4.72,4.64,3.72,1.38,'Subject adversary','A discriminator learns identity; gradient reversal makes the encoder confuse it.',TEAL,PALE_TEAL,'C')
rect(s,8.86,1.4,3.92,4.62,NAVY,NAVY,True)
textbox(s,'Training objective',9.15,1.75,3.3,.35,18,RGBColor(119,211,214),True,align=PP_ALIGN.CENTER)
textbox(s,'L = Lₑₘₒ\n+ λₘₐₛₖ Lₘₐₛₖ\n+ λ꜀ₒₙ L꜀ₒₙ\n+ λₐᵈᵥ Lₐᵈᵥ',9.25,2.35,3.1,2.3,27,WHITE,True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
textbox(s,'Primary task + three training-time regularizers',9.2,5.05,3.15,.55,12,RGBColor(210,226,244),align=PP_ALIGN.CENTER)
footer(s)

# 8 — subject conditioning
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'Complementary route — an unlabeled personal reference', 'Subject conditioning', 8)
rect(s,.55,1.42,7.15,4.8,WHITE,LINE,True); add_image_contain(s,FIG/'subject_aware_teaser_prof_v1.png',.7,1.62,6.85,4.42)
card(s,8.02,1.42,4.75,1.36,'1. Build a personal prototype','Average descriptors from an unlabeled prior session for the same subject.',BLUE,PALE_BLUE)
card(s,8.02,3.00,4.75,1.36,'2. Express personal deviation','Classifier input: [target | prototype | target − prototype].',TEAL,PALE_TEAL)
card(s,8.02,4.58,4.75,1.64,'3. Keep the claim precise','This is evaluated separately from the subject-invariant masked-token model and requires prior data for each test user.',RED,PALE_RED)
textbox(s,'No reference emotion labels are used.',8.42,6.45,4.0,.3,14,NAVY,True,align=PP_ALIGN.CENTER)
footer(s)

# 9 — protocol
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'Evaluation designed around unseen subjects', 'Experimental protocol', 9)
card(s,.55,1.4,3.75,2.0,'egoEMOTION','9-class primary task; wearable, egocentric and all-modality settings. Subject-disjoint evaluation; personal-reference study uses Session A → Session B.',BLUE,PALE_BLUE)
card(s,4.78,1.4,3.75,2.0,'CEAP-360VR','32 participants; behavioral/ocular and wearable streams. Arousal, valence and four-quadrant tasks; 5 seeds × 5 subject-disjoint folds.',TEAL,PALE_TEAL)
card(s,9.02,1.4,3.75,2.0,'eSEE-d v2','48 participants; ocular benchmark. Arousal-3, Valence-3 and State-4; matched subject-disjoint evaluation.',ORANGE,PALE_ORANGE)
rows=[('Protocol safeguard','Reason'),('Outer subject-disjoint folds','No participant appears in both train and test'),('Inner subject-disjoint selection','Test subjects never guide epoch/hyperparameter choice'),('Train-fold normalization','Preprocessing cannot leak held-out distributions'),('Five fixed seeds','Expose optimization variance'),('Primary metric: macro-F1','Avoid hiding minority-class failure behind accuracy')]
add_table(s,rows,.82,3.82,11.7,2.55,[.37,.63],12)
footer(s)

# 10 — CASE dataset
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'CASE — physiological external-validation dataset', 'Dataset extension', 10)
card(s,.55,1.40,3.72,1.78,'Participants & stimuli','30 participants (15 female, 15 male) watched eight validated emotional videos spanning amusing, boring, relaxing and scary conditions.',BLUE,PALE_BLUE)
card(s,4.80,1.40,3.72,1.78,'Signals','Eight synchronized channels at 1000 Hz: ECG, BVP, GSR/EDA, respiration, skin temperature and three EMG locations.',TEAL,PALE_TEAL)
card(s,9.05,1.40,3.72,1.78,'Labels','Continuous, real-time valence and arousal annotations support dimensional prediction and derived affect-state tasks.',ORANGE,PALE_ORANGE)
rect(s,.55,3.55,7.52,2.35,WHITE,LINE,True)
textbox(s,'SIMOF-Net adaptation',.82,3.80,3.0,.35,18,NAVY,True)
add_bullets(s,[
 'Cardiovascular token: ECG + BVP',
 'Autonomic token: EDA + respiration + skin temperature',
 'Muscular-response token: three EMG channels',
 'Masked-token fusion; ocular branches explicitly unavailable'
],.82,4.22,6.85,1.45,14,INK,5)
rect(s,8.42,3.55,4.35,2.35,PALE_TEAL,RGBColor(178,220,215),True)
textbox(s,'Quadrant-4 result',8.75,3.82,3.68,.35,18,GREEN,True,align=PP_ALIGN.CENTER)
textbox(s,'33.47%*',8.78,4.31,3.62,.48,27,NAVY,True,align=PP_ALIGN.CENTER)
textbox(s,'vs. DMLP*: 25.80%\nGain: +7.66 percentage points',8.82,4.90,3.55,.68,14,INK,True,align=PP_ALIGN.CENTER)
textbox(s,'Why CASE matters: the positive four-quadrant result tests the method on physiological-only continuous affect data.',1.02,6.27,11.3,.50,15,NAVY,True,align=PP_ALIGN.CENTER)
footer(s,'Source: Sharma et al., Scientific Data (2019), DOI 10.1038/s41597-019-0209-0')

# 11 — ego results
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'egoEMOTION — subject conditioning improves fusion', 'Results', 11)
add_bar_chart(s,['Wearable','Egocentric','All'], [('CNN',[12,23,22]),('WER',[13,22,21]),('Subject-conditioned variant',[17.6,28.9,31.0])],
              .55,1.4,7.15,4.7,[RGBColor(155,165,177),ORANGE,TEAL])
card(s,8.05,1.4,4.72,1.42,'All modalities','31.0% vs 22.0% CNN / 21.0% WER → +9.0 pp over the stronger baseline.',GREEN,PALE_TEAL)
card(s,8.05,3.05,4.72,1.42,'Egocentric','28.9% vs 23.0% CNN → +5.9 pp.',BLUE,PALE_BLUE)
card(s,8.05,4.70,4.72,1.42,'Wearable','17.6% vs 13.0% WER → +4.6 pp.',ORANGE,PALE_ORANGE)
textbox(s,'Key pattern: the proposed variant benefits from combining modalities; CNN and WER do not.',1.25,6.45,10.8,.35,15,NAVY,True,align=PP_ALIGN.CENTER)
footer(s)

# 12 — CEAP
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'CEAP-360VR — strongest external evidence', 'Results', 12)
rows=[('Target','Method','Accuracy','Macro-F1','Precision','Recall'),
('Arousal','BiLSTM','57.52','56.13','58.28','58.08'),
('','SIMOF-Net','59.84','56.37','60.59','58.77'),
('Valence','Transformer','63.63','62.63','63.48','63.60'),
('','SIMOF-Net','63.70','62.56','63.84','63.74'),
('Quadrant-4','Transformer','37.45','35.57','37.82','37.54'),
('','SIMOF-Net','39.42','36.77','40.27','38.72')]
add_table(s,rows,.58,1.42,8.05,4.72,[.16,.24,.15,.15,.15,.15],11.5,highlight_rows=[2,4,6])
card(s,8.95,1.42,3.82,1.35,'Arousal accuracy','+2.32 pp over BiLSTM',GREEN,PALE_TEAL)
card(s,8.95,3.01,3.82,1.35,'Quadrant-4','+1.97 pp accuracy; +1.20 pp macro-F1',TEAL,PALE_TEAL)
card(s,8.95,4.60,3.82,1.54,'Valence','Effectively tied: +0.07 pp accuracy, but −0.07 pp macro-F1.',ORANGE,PALE_ORANGE)
textbox(s,'All values: five seeds × five subject-disjoint folds.',2.0,6.45,9.2,.3,14,NAVY,True,align=PP_ALIGN.CENTER)
footer(s)

# 13 — cross dataset / eSEE
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'Cross-dataset validation — benefit is not universal', 'External validity', 13)
rows=[('eSEE-d target','DMLP Macro-F1','SIMOF-Net Macro-F1','Difference'),
('Arousal-3','62.45%','43.93%','−18.52 pp'),
('Valence-3','64.04%','47.13%','−16.91 pp'),
('State-4','59.28 ± 1.65%','38.22 ± 1.44%','−21.06 pp')]
add_table(s,rows,.58,1.42,7.15,3.15,[.29,.24,.27,.20],12.5,negative_rows=[1,2,3])
card(s,8.05,1.42,4.72,1.43,'What this tells us','The architecture transfers across modality sets, but its advantage depends on dataset scale, label structure and available sensors.',RED,PALE_RED)
card(s,8.05,3.10,4.72,1.43,'Defensible current claim','Positive evidence on egoEMOTION, CEAP-360VR and CASE; negative evidence on eSEE-d defines the operating boundary.',NAVY,PALE_BLUE)
rect(s,.58,5.05,12.19,1.13,LIGHT,LINE,True)
textbox(s,'True cross-dataset transfer — CEAP pretraining → egoEMOTION/eSEE-d fine-tuning, frozen linear probing and leave-one-dataset-out testing — is ongoing; no transfer metric is claimed yet.',.88,5.30,11.6,.62,16,NAVY,True,align=PP_ALIGN.CENTER,valign=MSO_ANCHOR.MIDDLE)
footer(s)

# 14 — consolidated results
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'Four-class comparison across all four datasets', 'Results summary', 14)
rows=[
 ('Dataset','Four-class task','Best existing baseline','Baseline accuracy','SIMOF-Net accuracy','Difference'),
 ('EgoEmotion','Discrete emotions, all modalities','CNN','22.00 ± 2.00%','31.00 ± 1.40%','+9.00 points'),
 ('CEAP','Valence–arousal quadrants','Transformer','37.45 ± 0.81%','39.42 ± 1.33%','+1.97 points'),
 ('eSEE-d','Four-state classification','DMLP','59.28 ± 1.65%','38.22 ± 1.44%','−21.06 points'),
 ('CASE','Valence–arousal quadrants','DMLP*','25.80%','33.47%*','+7.66 points')]
add_table(s,rows,.32,1.48,12.69,3.85,[.12,.25,.17,.16,.16,.14],11,
          highlight_rows=[1,2,4],negative_rows=[3])
rect(s,.72,5.68,11.90,.72,LIGHT,LINE,True)
textbox(s,'Three datasets show positive accuracy gains; eSEE-d remains the important negative result. *Asterisk retained from the supplied CASE result—define its protocol meaning before submission.',.98,5.87,11.38,.38,14,NAVY,True,align=PP_ALIGN.CENTER)
footer(s,'Accuracy comparison; differences are percentage points')

# 15 — conclusion and limitations
s = prs.slides.add_slide(prs.slide_layouts[6]); title(s, 'What we can conclude now — and what remains', 'Takeaways', 15)
rect(s,.55,1.4,5.95,4.95,PALE_TEAL,RGBColor(178,220,215),True)
textbox(s,'Supported by current evidence',.88,1.72,5.25,.4,20,GREEN,True)
add_bullets(s,[
 'Subject-conditioned fusion improves egoEMOTION across wearable, egocentric and combined inputs.',
 'SIMOF-Net provides the strongest gains on CEAP arousal accuracy and four-quadrant recognition.',
 'CASE adds a positive physiological-only quadrant result: 33.47% vs 25.80%.',
 'Semantic modality tokens provide a consistent architecture when available sensors differ.',
 'Strict subject-disjoint evaluation is central to the contribution.'
],.9,2.25,5.2,3.6,16,INK,10)
rect(s,6.83,1.4,5.95,4.95,PALE_RED,RGBColor(235,192,197),True)
textbox(s,'Limitations / work in progress',7.15,1.72,5.25,.4,20,RED,True)
add_bullets(s,[
 'eSEE-d remains substantially below DMLP; dataset-specific failure analysis is required.',
 'Full loss ablations, missing-sensor tests and paired confidence intervals are pending.',
 'The personal-reference path assumes a prior unlabeled session for every test user.',
 'Cross-dataset transfer experiments are ongoing and must not be conflated with within-dataset validation.'
],7.17,2.25,5.2,3.6,16,INK,10)
textbox(s,'Next meeting goal: agree on the primary claim, required ablations and the cross-dataset transfer protocol.',1.05,6.58,11.2,.38,15,NAVY,True,align=PP_ALIGN.CENTER)
footer(s)

# 14 — discussion
s = prs.slides.add_slide(prs.slide_layouts[6])
rect(s,0,0,13.333,7.5,NAVY)
textbox(s,'DISCUSSION',.8,.65,2.5,.35,13,RGBColor(119,211,214),True)
textbox(s,'Questions for feedback',.8,1.25,7.0,.6,34,WHITE,True)
add_bullets(s,[
 'Is the primary contribution framed clearly: subject-aware token fusion for unseen-subject recognition?',
 'Should the subject-conditioned path remain a separate ablation or become the central model?',
 'Which evidence is essential before submission: loss ablation, sensor dropout, uncertainty, or transfer?',
 'How should we position the negative eSEE-d result?'
],.9,2.2,7.3,3.8,18,WHITE,12)
rect(s,9.0,1.25,3.45,4.85,RGBColor(15,48,96),RGBColor(60,112,176),True)
textbox(s,'Thank you',9.38,2.2,2.7,.65,32,WHITE,True,align=PP_ALIGN.CENTER)
textbox(s,'Draft V1\nICVGIP 2026',9.42,3.15,2.65,1.0,18,RGBColor(210,226,244),align=PP_ALIGN.CENTER)
textbox(s,'Editable deck',9.4,5.35,2.65,.3,12,RGBColor(119,211,214),True,align=PP_ALIGN.CENTER)

# Document properties and save
prs.core_properties.title = 'The Person Behind the Signal — SIMOF-Net Meeting Presentation'
prs.core_properties.subject = 'Motivation, methodology, results, cross-dataset validation and limitations'
prs.core_properties.author = 'Pratyusha Mitra'
prs.core_properties.comments = 'Draft V1; all text, tables and charts are editable. Methodology figures are embedded raster images.'
prs.save(OUT)
print(OUT)
