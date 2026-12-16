#!/usr/bin/env bash
set -euo pipefail

ROOT=/path/to/work_dir/SIMOF-Net_Reproducible_Experiments
PY=/path/to/home/miniconda3/envs/simof/bin/python
SCRATCH=/path/to/work_dir/SIMOF-Net_Reproducible_Experiments
cd "$ROOT"

run_eseed_model() {
  local model="$1"
  local cache="$SCRATCH/cache/eseed/eseed_sequences.npz"
  local logs="$SCRATCH/logs/eseed_baselines"
  mkdir -p "$logs"
  for task in arousal3 valence3 state4; do
    for seed in 7 21 42 84 123; do
      "$PY" scripts/train_baseline.py --config configs/eseed.json --cache "$cache" \
        --model "$model" --task "$task" --seed "$seed" \
        >"$logs/${model}__${task}__seed${seed}.log" 2>&1
    done
  done
}

run_ceap_model() {
  local model="$1"
  local cache="$SCRATCH/cache/ceap/ceap_sequences.npz"
  local logs="$SCRATCH/logs/ceap"
  mkdir -p "$logs"
  for task in arousal2 valence2 quadrant4; do
    for seed in 7 21 42 84 123; do
      if [[ "$model" == simof ]]; then
        "$PY" scripts/train_eseed.py --config configs/ceap.json --cache "$cache" \
          --task "$task" --seed "$seed" \
          >"$logs/${model}__${task}__seed${seed}.log" 2>&1
      else
        "$PY" scripts/train_baseline.py --config configs/ceap.json --cache "$cache" \
          --model "$model" --task "$task" --seed "$seed" \
          >"$logs/${model}__${task}__seed${seed}.log" 2>&1
      fi
    done
  done
}

case "${1:?choose eseed or ceap}" in
  eseed)
    for model in dmlp cnn bilstm tcn transformer; do run_eseed_model "$model" & done
    ;;
  ceap)
    for model in simof dmlp cnn bilstm tcn transformer; do run_ceap_model "$model" & done
    ;;
  *) echo "unknown matrix: $1" >&2; exit 2 ;;
esac
wait
