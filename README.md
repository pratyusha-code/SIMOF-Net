# SIMOF-Net: The Person Behind the Signal

Code, configurations and result summaries for **"The Person Behind the Signal:
Subject-Conditioned Multimodal Emotion Recognition"**, accepted as a poster at
ICVGIP 2026 (Kolkata, 21-24 December 2026).

Pratyusha Mitra (CCNSB, IHub-Data, IIIT Hyderabad), Maitreya Maity (IHub-Data,
IIIT Hyderabad), U Deva Priyakumar (CCNSB, IIIT Hyderabad).

> Status: private repository. Datasets are **not** included; download them from
> their original sources (see [Data](#data)).

## What is in the paper

SIMOF-Net maps each sensor family (eye appearance, gaze, pupil/intensity,
LBP-TOP texture, physiology, head motion) to one 64-d semantic token and fuses
the tokens with a compact 2-layer, 4-head cross-modal Transformer. Training adds
three auxiliary objectives (all discarded at inference):

| Objective | Weight | Purpose |
|---|---|---|
| Masked-token reconstruction | 0.2 | robustness to missing sensors |
| Supervised contrastive | 0.1 | emotion-organised representation |
| Gradient-reversal subject adversary | 0.1 | discourage identity shortcuts |

A **separate** descriptor-level MLP conditions on an unlabeled personal-reference
session (target descriptor, reference prototype, and their difference). It shares
no weights with the token Transformer.

All evaluation is subject-disjoint (5-fold grouped CV, 5 seeds: 7, 21, 42, 84, 123).

### Headline results (macro-F1 / accuracy, %)

| Experiment | Result |
|---|---|
| egoEMOTION, conditioned descriptor MLP, 7 classes, all modalities | **31.0 +/- 1.4** F1 |
| egoEMOTION, token SIMOF-Net, 9 classes, all modalities | 10.12 +/- 0.95 F1 (near chance) |
| CEAP-360VR quadrant-4, SIMOF-Net vs matched token Transformer | 39.42 vs 37.45 acc, 36.77 vs 35.57 F1 |
| CASE quadrant-4, SIMOF-Net vs descriptor MLP | 32.75 vs 30.18 acc, 28.59 vs 27.84 F1 (TCN is higher) |
| Subject adversary (egoEMOTION / CEAP / CASE), F1 change | +0.08 / +0.25 / -0.15 |
| CEAP <-> CASE strict transfer, F1 | 22.2 -> 10.0 and 23.8 -> 8.6 |

### Detailed tables (macro-F1 %)

egoEMOTION by input:

| Model | Classes | Wearable | Egocentric | All |
|---|---:|---:|---:|---:|
| CNN (benchmark) | 9 | 12.0 | 23.0 | 22.0 |
| WER (benchmark) | 9 | 13.0 | 22.0 | 21.0 |
| Token SIMOF-Net | 9 | 7.3 | 10.3 | 10.1 |
| Conditioned descriptor MLP | 7 | 17.6 | 28.9 | **31.0 +/- 1.4** |

CEAP-360VR and CASE (quadrant 4):

| Dataset / model | Accuracy | Macro-F1 |
|---|---:|---:|
| CEAP, modality-token Transformer | 37.45 +/- 0.81 | 35.57 |
| CEAP, SIMOF-Net | 39.42 +/- 1.33 | 36.77 |
| CASE, descriptor MLP | 30.18 +/- 2.49 | 27.84 |
| CASE, SIMOF-Net | 32.75 +/- 1.28 | 28.59 +/- 0.96 |

Subject adversary:

| Dataset | w/o adversary | with adversary | Change |
|---|---:|---:|---:|
| egoEMOTION | 10.87 | 10.95 | +0.08 |
| CEAP-360VR | 36.30 | 36.55 | +0.25 |
| CASE | 28.74 | 28.59 | -0.15 |

The 31.0% figure belongs to the 7-class conditioned **descriptor MLP**, not to the
9-class token SIMOF-Net, and the published benchmark rows use a different label
space. Read them as context, not a direct ranking.

## Repository layout

```text
scripts/                 SIMOF-Net training / evaluation / plotting scripts (egoEMOTION, CEAP, CASE)
  train_simof_net.py                      core SIMOF-Net training with ablations
  train_egoemotion_simof_groupcv.py       egoEMOTION 9-class grouped CV
  train_egoemotion_simof_modalities_groupcv.py   wearable / egocentric / all
  train_conditioned_token_simof_7class.py conditioned vs unconditioned token model
  train_subject_conditioned_simof.py      personal-reference conditioning
  train_subject_invariance_ceap.py / _ego.py   subject-adversary ablations
  evaluate_cross_session_dl.py, evaluate_locked_simof.py   evaluation
  plot_ceap_missing_modality.py, plot_subject_invariance.py   figures
  build_*_cache.py, audit_*.py            data alignment and audits
external_validation/     eSEE-d and CEAP-360VR pipeline: configs, models, baselines, aggregation
egoemotion_exploratory/  earlier egoEMOTION face/metadata experiments (see its README)
eye_tracking_mlp/        eye-tracking + physiology MLP experiments
results/summaries/       five-seed summary JSON/CSV tables
results/experiments/     RESULTS.md and aggregate files per experiment (no checkpoints)
figures/                 paper figures (methodology, transfer, masking, ablations)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9+ and a CUDA GPU are recommended for the neural experiments.

## Data

| Dataset | Source |
|---|---|
| egoEMOTION | https://github.com/eth-siplab/egoEMOTION (Jammot et al., NeurIPS 2025) |
| CEAP-360VR | Xue et al., IEEE TMM 2023 |
| CASE | Sharma et al., Scientific Data 2019 |

Many scripts were run on a GPU cluster, so they refer to `/path/to/work_dir` and `/path/to/home`
as stand-ins for the data, cache and output locations. Point these at your own paths through the
command-line arguments or the JSON files in `external_validation/configs/` before running.

Experiment tracking uses Weights & Biases. Set `ENTITY` (currently `YOUR_WANDB_ENTITY`) at the top of each
script to your own W&B entity, or remove the logging calls.

## Reproducing the main numbers (outline)

1. Build aligned caches: `scripts/build_simof_aligned_cache.py`, `scripts/build_table4_aligned_caches.py`.
2. Train: `scripts/train_egoemotion_simof_modalities_groupcv.py` (9-class tokens),
   `scripts/train_conditioned_token_simof_7class.py` and `scripts/train_hybrid_descriptor_dl.py` (conditioning).
3. CEAP / CASE: `external_validation/scripts/` (`run_ceap_matrix.sh`, `train_simof_*`) and `scripts/train_subject_invariance_ceap.py`.
4. Aggregate over the five seeds and plot with the `plot_*.py` scripts; the aggregated
   numbers shipped in `results/` are the ones reported in the paper.

## Limitations

Small cohorts, stimulus-derived labels, a token interface that does not transfer
across datasets, and subject-adversarial training that is **not** a privacy
guarantee. Intended for research under strict subject-disjoint evaluation, not for
covert or high-stakes use.

## Citation

```bibtex
@inproceedings{mitra2026person,
  title     = {The Person Behind the Signal: Subject-Conditioned Multimodal Emotion Recognition},
  author    = {Mitra, Pratyusha and Maity, Maitreya and Priyakumar, U Deva},
  booktitle = {Indian Conference on Computer Vision, Graphics, and Image Processing (ICVGIP)},
  year      = {2026},
  address   = {Kolkata, India}
}
```

The paper is released under CC BY 4.0. Third-party datasets and the egoEMOTION
codebase keep their own licences.
