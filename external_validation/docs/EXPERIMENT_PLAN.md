# External-validation experiment plan

## Research claim

The defensible claim is not that one accuracy number is larger than a number
reported under another split. The claim to test is:

> Under the same subject-disjoint split, label definition, inputs, tuning budget
> and aggregation rule, masked multimodal token fusion with subject-adversarial
> regularization improves unseen-subject affect recognition over matched
> unimodal and multimodal baselines.

The primary metric is macro-F1. Accuracy, balanced accuracy and weighted-F1 are
secondary metrics. Every table must state the number of classes and the
evaluation protocol.

## Architectural consistency checkpoint

The existing framework figure describes a **Subject-Invariant Masked Ocular
Fusion Network**:

1. modality-specific temporal encoders create appearance, gaze,
   ocular-dynamics and motion-texture tokens;
2. random modality masking and reconstruction train the representation to
   remain useful when sensors are missing;
3. a cross-modal token transformer models interactions among the available
   modalities;
4. supervised contrastive learning clusters samples by emotion;
5. gradient reversal discourages subject-identifying information;
6. only the fused encoder and emotion head remain at inference.

The current egoEMOTION primary checkpoints instead implement a
**subject-conditioned descriptor network** using a participant's Session-A
prototype. These are different models and must not be described as if they were
the same experiment.

Before external training, the paper must choose one of two precise routes:

- **Route A (recommended):** make the figure architecture the proposed
  cross-dataset model, implement it on egoEMOTION and the public datasets, and
  report the existing subject-conditioned network as a separate calibration
  ablation;
- **Route B:** redesign the figure around the already-tested
  subject-conditioned prototype method and restrict external evaluation to
  datasets with a valid unlabeled calibration/baseline interval.

Route A is preferred because CEAP-360VR and eSEE-d do not provide the same
Session-A/Session-B calibration structure as egoEMOTION.

## Dataset 1: CEAP-360VR

### Why it fits

- 32 participants watching eight affective 360-degree videos;
- behavioral inputs: head movement, eye movement and pupil diameter;
- wearable inputs: EDA, BVP/HR/IBI and skin temperature;
- continuous valence/arousal labels;
- published subject-independent leave-one-subject-out (LOSO) results;
- public preprocessing and baseline code.

CEAP does not contain raw eye-region video clips. Therefore the
appearance-token and LBP-TOP branches must be marked unavailable, not replaced
with invented data. The CEAP model uses gaze/head, pupil and physiological
tokens with the same fusion, masking, contrastive and adversarial mechanisms.

### Tasks

Reproduce the paper's 2-second segmentation and label mappings:

1. binary valence;
2. binary arousal;
3. three-class valence;
4. three-class arousal;
5. five-class valence-arousal state.

Use LOSO as the primary protocol. Use a subject-disjoint inner validation split
inside each outer training fold for epoch and hyperparameter selection.

### Published LOSO reference points

| Model | V-2 acc | A-2 acc | V-3 acc | A-3 acc | 5-class acc |
|---|---:|---:|---:|---:|---:|
| Random Forest | 66.80 | 64.26 | 49.92 | 52.20 | 31.47 |
| 1D-CNN | 64.27 | 67.64 | 45.51 | 47.17 | 29.87 |
| LSTM | 65.00 | 66.30 | 44.62 | 43.79 | 30.12 |

These literature numbers are context only. The decisive comparison reruns RF,
1D-CNN and LSTM from the same cached windows and folds used by SIMOF-Net.

### Matched experiments

1. majority and class-prior sanity checks;
2. published-style Random Forest;
3. 1D-CNN;
4. LSTM;
5. TCN;
6. early feature concatenation MLP;
7. transformer without masking/contrastive/adversarial losses;
8. SIMOF-Net fusion only;
9. + masked-modality reconstruction;
10. + supervised contrastive objective;
11. + subject adversary;
12. complete SIMOF-Net;
13. physiology-only, ocular/behavior-only and all-modality ablations;
14. sensor-dropout robustness at inference.

## Dataset 2: eSEE-d

### Why it fits

- 48 participants;
- ten emotion-eliciting videos followed by neutral videos;
- eye movement, gaze, pupil, blink, fixation and saccade information;
- ratings for tenderness, anger, disgust and sadness, transformed into
  valence/arousal tasks;
- published DMLP baselines.

It is an ocular-only external benchmark. It cannot validate multimodal
physiological fusion, but it can validate the ocular temporal encoder, masked
ocular-token learning and subject invariance.

### Data blocker

The official Version-0 archive contains only stimulus videos and a README; it
does not contain participant eye-tracking data. The earlier partial Version-0.1
download must not be used. Experiments use the official Version-2 archive
(`eSEEd_v2.zip`, published MD5
`f666dcaafe8250b0cc4797430ef65ad0`), which contains the MATLAB 7.3/HDF5 file
`data_v2.mat`.

### Tasks and baselines

Run binary and three-class valence/arousal tasks, plus the synchronous
four-state task where the labels permit it. Reproduce the published DMLP
feature baseline, then run TCN, LSTM, a plain token transformer and the
ocular-only SIMOF-Net.

The dataset paper reports, among other settings:

- 92% accuracy for non-positive versus positive valence;
- 85% accuracy for three-class valence;
- 74% accuracy for three-class arousal;
- 72% accuracy for the four-state synchronous arousal/valence task.

Those results use sample-level partitioning/10-fold evaluation and are not a
fair direct target for subject-generalization claims. The primary paper table
will rerun every model with subject-disjoint folds. A secondary reproduction
table may report the original protocol separately.

## Dataset 3: EMER

Do not schedule training until access is granted and the downloaded contents
are audited. If obtained, use it only for the modalities and labels actually
provided. Keep its protocol separate from CEAP and eSEE-d.

## Implementation phases

### Phase 0: protocol lock

- freeze label thresholds, outer folds, inner folds, window length, stride and
  metrics in versioned configuration files;
- generate fold manifests containing subject IDs and hashes;
- decide Route A or Route B above;
- define one fixed hyperparameter search budget per model family.

### Phase 1: data adapters

- implement a common sample schema:
  `dataset, subject, recording, window_start, modality tensors, label`;
- build CEAP loaders from the released transformed/frame files;
- verify sample rates, missingness, label distributions and subject counts;
- re-download and integrity-check eSEE-d before implementing its adapter;
- fit normalization on outer-training subjects only.

### Phase 2: baseline reproduction

- reproduce CEAP's released RF, 1D-CNN and LSTM results;
- explain any deviation before training the proposed method;
- reproduce eSEE-d's DMLP under its original protocol, then create matched
  subject-disjoint results.

### Phase 3: proposed model

- implement modality-specific temporal encoders and a token mask;
- implement cross-modal transformer fusion;
- add reconstruction, supervised contrastive and gradient-reversal heads;
- mask unavailable modalities explicitly;
- save configurations, checkpoints, predictions and per-fold metrics;
- log W&B runs without embedding credentials.

### Phase 4: evidence

- run at least five fixed seeds;
- report mean, sample standard deviation and 95% confidence intervals;
- use paired fold/subject predictions for statistical comparison;
- include full ablations and inference-time missing-sensor tests;
- report parameter count, FLOPs and inference latency;
- examine subject-discriminator accuracy to verify—not merely assume—subject
  invariance.

### Phase 5: cross-dataset transfer

After within-dataset evaluation is stable:

- pretrain on CEAP and fine-tune on egoEMOTION/eSEE-d;
- test frozen-encoder linear probing;
- test leave-one-dataset-out training where label spaces can be harmonized;
- never merge incompatible labels solely to obtain a larger accuracy number.

## Acceptance criteria

An improvement claim is accepted only when:

- SIMOF-Net and the comparator use identical outer folds and input modalities;
- the improvement occurs in macro-F1 as well as accuracy or is explicitly
  qualified;
- results are stable across seeds;
- preprocessing and tuning never inspect outer-test subjects;
- a paired uncertainty estimate is reported;
- the exact model represented in the methodology figure generated the result.
