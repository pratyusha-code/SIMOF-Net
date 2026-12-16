# SIMOF-Net reproducible experiments

This directory is the self-contained experimental package for SIMOF-Net
external validation. On `node`, its canonical location is:

```text
/path/to/work_dir/SIMOF-Net_Reproducible_Experiments
```

## Completed datasets and protocol

| Dataset | Samples | Subjects | Targets | Evaluation |
|---|---:|---:|---|---|
| eSEE-d v2 | 480 | 48 | arousal-3, valence-3, state-4 | 5 subject-disjoint folds × 5 seeds |
| CEAP-360VR | 2,923 | 32 | arousal-2, valence-2, quadrant-4 | 5 subject-disjoint folds × 5 seeds |

Every method uses identical outer test subjects and subject-disjoint inner
validation splits. Normalization parameters are fitted on the outer-training
samples only. The evaluated methods are DMLP, CNN, BiLSTM, TCN, Transformer,
and SIMOF-Net.

## Directory layout

```text
SIMOF-Net_Reproducible_Experiments/
├── configs/                 # dataset, model and training configurations
├── docs/                    # methodology and experiment plan
├── scripts/                 # all preprocessing, training and aggregation code
├── tests/                   # protocol and data checks
├── cache/                   # prepared eSEE-d and CEAP sequence arrays
├── outputs/                 # checkpoints, fold predictions and summaries
│   ├── eseed/
│   └── ceap/
├── logs/                    # complete training logs
├── results/                 # five-seed aggregate CSV and JSON tables
├── wandb/                   # W&B offline run files
├── legacy_repositories/
│   └── earlier_egoemotion_run_directories/
└── legacy_root_artifacts/   # recovered files formerly scattered across the cluster scratch space
    ├── scripts/             # older EgoEmotion Python programs
    ├── logs/                # older training/cache logs
    ├── results/             # older JSON and CSV summaries
    └── python_cache/        # preserved bytecode cache from the cluster scratch space
```

Raw public datasets remain in:

```text
/path/to/work_dir/public_datasets
```

They are intentionally not duplicated inside this package because eSEE-d v2
contains a 13 GB extracted MATLAB file. Dataset locations are recorded in the
configuration files.

## Principal result files

```text
results/matched_comparison.csv
results/matched_comparison.json
results/eseed_simof_five_seed.csv
results/eseed_simof_five_seed.json
```

The matched comparison contains five-seed means and standard deviations for
accuracy, balanced accuracy, Macro-F1, Macro-Precision and Macro-Recall, along
with measured model parameter counts.

## Reproduction

Activate the `simof` Conda environment, enter the canonical directory,
and run the relevant preparation or training script. All launchers default to
the canonical scratch paths.

```bash
conda activate simof
cd /path/to/work_dir/SIMOF-Net_Reproducible_Experiments

python scripts/prepare_eseed.py --help
python scripts/prepare_ceap.py --config configs/ceap.json
bash scripts/launch_matrices.sh eseed
bash scripts/launch_matrices.sh ceap
python scripts/aggregate_comparison.py
```

W&B runs were recorded offline. They can be uploaded later with `wandb sync`
after authenticating on a network-connected node.
