#!/usr/bin/env bash
set -euo pipefail
ROOT="${ROOT:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments}"
CACHE="${CACHE:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments/cache/ceap/ceap_sequences.npz}"
LOG="${LOG:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments/logs/ceap}"
PY="${PY:-/path/to/home/miniconda3/envs/simof/bin/python}"
mkdir -p "$LOG"
cd "$ROOT"
for task in arousal2 valence2 quadrant4; do
  for seed in 7 21 42 84 123; do
    "$PY" scripts/train_eseed.py --config configs/ceap.json --cache "$CACHE" \
      --task "$task" --seed "$seed" >"$LOG/simof__${task}__seed${seed}.log" 2>&1
    for model in dmlp cnn bilstm tcn transformer; do
      "$PY" scripts/train_baseline.py --config configs/ceap.json --cache "$CACHE" \
        --task "$task" --model "$model" --seed "$seed" \
        >"$LOG/${model}__${task}__seed${seed}.log" 2>&1
    done
  done
done
