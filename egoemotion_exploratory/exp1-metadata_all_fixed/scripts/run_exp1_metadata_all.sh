#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects"
EXP_ROOT="/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/exp1-metadata_all"

mkdir -p "$EXP_ROOT"

# 1) One-subject sanity plot + optional compact windows
python scripts/01_prepare_metadata_windows_one_subject.py \
  --data_root "$DATA_ROOT" \
  --subject 005 \
  --out_root "$EXP_ROOT/one_subject_signal_plots" \
  --window_sec 4 \
  --stride_sec 2 \
  --sensor_fps 90 \
  --target_len 128 \
  --max_flat_channels 16 \
  --save_windows

# 2) All-subject compact metadata windows. No per-window .npy files, no et.npy by default.
python scripts/02_prepare_metadata_windows_all_subjects.py \
  --data_root "$DATA_ROOT" \
  --out_root "$EXP_ROOT/metadata_windows" \
  --window_sec 4 \
  --stride_sec 2 \
  --sensor_fps 90 \
  --target_len 128 \
  --max_flat_channels 16 \
  --max_total_channels 16 \
  --overwrite

# 3) Train metadata CNN
CUDA_VISIBLE_DEVICES=0 python scripts/03_train_metadata_cnn.py \
  --npz "$EXP_ROOT/metadata_windows/metadata_windows_all_subjects_compact.npz" \
  --out_dir "$EXP_ROOT/runs_metadata_cnn" \
  --epochs 80 \
  --batch_size 128 \
  --lr 1e-3 \
  --patience 15

# 4) Audit size; should be small, not 25GB.
python scripts/04_audit_metadata_outputs.py --root "$EXP_ROOT"
