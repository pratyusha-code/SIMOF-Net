#!/usr/bin/env bash
set -euo pipefail

gpu="${1:?Usage: run_eseed_queue.sh GPU TASK:SEED ...}"
shift
repo_root="${SIMOF_REPO_ROOT:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments}"
cache="${SIMOF_ESEED_CACHE:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments/cache/eseed/eseed_sequences.npz}"
log_root="${SIMOF_LOG_ROOT:-/path/to/work_dir/SIMOF-Net_Reproducible_Experiments/logs}"

source /path/to/home/miniconda3/etc/profile.d/conda.sh
conda activate simof
cd "${repo_root}"
mkdir -p "${log_root}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="${gpu}"

for specification in "$@"; do
    task="${specification%%:*}"
    seed="${specification##*:}"
    log="${log_root}/${task}_seed${seed}.log"
    echo "Starting ${task}, seed ${seed}, visible GPU ${gpu}"
    python -u scripts/train_eseed.py \
        --config configs/eseed.json \
        --cache "${cache}" \
        --task "${task}" \
        --seed "${seed}" \
        --gpu 0 > "${log}" 2>&1
    echo "Completed ${task}, seed ${seed}"
done
