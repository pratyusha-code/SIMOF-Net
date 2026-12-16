# eSEE-d v2 experiments

This bundle contains the complete five-seed, five-fold subject-disjoint
evaluation of SIMOF-Net and the matched DMLP, CNN, BiLSTM, TCN and Transformer
baselines on eSEE-d v2.

## Data and targets

- 480 samples from 48 subjects.
- Modalities: gaze, pupil and blink.
- Targets: arousal-3, valence-3 and emotional-state-4.
- Protocol: five subject-disjoint outer folds with subject-disjoint inner
  validation; normalization is fitted using training subjects only.

The raw dataset remains at:

```text
/path/to/work_dir/public_datasets/eSEE_d
```

## Bundle layout

```text
code/          preprocessing, models, training and aggregation scripts
config/        eSEE-d configuration
cache/         prepared sequence cache and metadata
weights/       checkpoints, histories, predictions and fold/run summaries
logs/          SIMOF-Net and matched-baseline logs
results/       five-seed aggregate tables
```

Use Git LFS for `*.pt` and `*.npz` files.
