#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments}"
CACHE="${CACHE:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments/cache/eseed/eseed_sequences.npz}"
LOG_ROOT="${LOG_ROOT:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments/logs/eseed_baselines}"
mkdir -p "$LOG_ROOT"
cd "$ROOT"

models=(dmlp cnn bilstm tcn transformer)
tasks=(arousal3 valence3 state4)
seeds=(7 21 42 84 123)
for model in "${models[@]}"; do
  for task in "${tasks[@]}"; do
    for seed in "${seeds[@]}"; do
      log="$LOG_ROOT/${model}__${task}__seed${seed}.log"
      python scripts/train_baseline.py --config configs/eseed.json --cache "$CACHE" \
        --model "$model" --task "$task" --seed "$seed" >"$log" 2>&1
    done
  done
done
