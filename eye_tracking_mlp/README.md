# CVIP Eye-Tracking + Grouped Physiology MLP Experiments

Designed for the user's egoEMOTION setup:

- Code location on cluster:
  `/path/to/home/cvip_eye_tracking_mlp`
- Preprocessed data:
  `/path/to/work_dir/egoemotion_table8_9/raw_data/egoEMOTION`
- Results/checkpoints:
  `/path/to/work_dir/cvip_eye_tracking_mlp_results`

## Experiment order

1. Individual ET: pupils, intensity, fisherfaces, gaze, lbptop
2. Grouped ET: gaze+pupils, ET appearance, ET all
3. Individual physiology: ecg, eda, rr
4. Grouped physiology: ecg+eda, ecg+rr, eda+rr, ecg+eda+rr
5. ET + physiology: targeted combinations

All runs use:
- MLP
- outer LOGO
- subject-disjoint inner validation
- fold-wise scaling
- weighted cross entropy
- Macro-F1 model selection

## First commands

```bash
cd /path/to/home/cvip_eye_tracking_mlp
bash scripts/00_make_scratch_dirs.sh
python3 scripts/01_audit_data_layout.py
```

Then build the aligned feature cache:

```bash
python3 scripts/02_build_aligned_cache.py --session A
python3 scripts/02_build_aligned_cache.py --session B
```

Then run experiments one by one:

```bash
bash scripts/10_run_phase1_individual_et.sh A
bash scripts/10_run_phase1_individual_et.sh B
```

Or everything sequentially:

```bash
bash scripts/99_run_all_sequential.sh
```

## Important

The cache builder is intentionally strict. It does not silently truncate mismatched modalities.
If a modality/label layout differs from what the scanner recognizes, it prints the exact unresolved files.
That is safer than training on incorrectly aligned samples.
