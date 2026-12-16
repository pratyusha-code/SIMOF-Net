# CEAP-360VR experiments

This bundle contains the complete five-seed, five-fold subject-disjoint
evaluation of SIMOF-Net and the matched DMLP, CNN, BiLSTM, TCN and Transformer
baselines on CEAP-360VR.

## Data and targets

- 2,923 non-overlapping windows from 32 subjects.
- Modalities: physiology, ocular behaviour and head motion.
- Targets: arousal-2, valence-2 and four-quadrant emotion.
- Protocol: five subject-disjoint outer folds with subject-disjoint inner
  validation; normalization is fitted using training subjects only.

The raw dataset remains at:

```text
/path/to/work_dir/public_datasets/CEAP_360VR
```

## Bundle layout

```text
code/          preprocessing, models, training and aggregation scripts
config/        CEAP configuration
cache/         prepared sequence cache and metadata
weights/       checkpoints, histories, predictions and fold/run summaries
logs/          SIMOF-Net and matched-baseline logs
results/       matched five-seed comparison table
```

Use Git LFS for `*.pt` and `*.npz` files.
