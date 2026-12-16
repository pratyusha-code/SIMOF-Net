# exp1-metadata_all fixed

This folder replaces yesterday's metadata scripts.

## What was wrong yesterday

The older all-subject script saved one `.npy` file per window and included `et.npy` by default. Multidimensional arrays were flattened, so `et.npy` or other high-dimensional arrays could explode the feature dimension and produce huge output such as ~25 GB.

## Fixes in this version

- `et.npy` is excluded by default.
- High-dimensional sensors are capped using `--max_flat_channels`.
- Total channels are capped using `--max_total_channels`.
- All-subject extraction saves one compressed `.npz`, not thousands of `.npy` windows.
- One-subject script accepts both `--output_root` and `--out_root`.
- One-subject script always saves a signal plot and sensor report.

## Step 1: one-subject sanity plot

```bash
python scripts/01_prepare_metadata_windows_one_subject.py \
  --data_root /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects \
  --subject 005 \
  --out_root /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/exp1-metadata_all/one_subject_signal_plots \
  --window_sec 4 \
  --stride_sec 2 \
  --sensor_fps 90 \
  --target_len 128 \
  --max_flat_channels 16 \
  --save_windows
```

Expected outputs:

```text
one_subject_signal_plots/subject_005_signal_overview.png
one_subject_signal_plots/subject_005_sensor_report.csv
one_subject_signal_plots/subject_005_compact_windows.npz
one_subject_signal_plots/subject_005_window_manifest.csv
one_subject_signal_plots/subject_005_summary.json
```

## Step 2: all 40 subjects compact metadata windows

```bash
python scripts/02_prepare_metadata_windows_all_subjects.py \
  --data_root /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects \
  --out_root /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/exp1-metadata_all/metadata_windows \
  --window_sec 4 \
  --stride_sec 2 \
  --sensor_fps 90 \
  --target_len 128 \
  --max_flat_channels 16 \
  --max_total_channels 16 \
  --overwrite
```

Expected output shape:

```text
X: (N_windows, 16, 128)
```

## Step 3: train

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/03_train_metadata_cnn.py \
  --npz /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/exp1-metadata_all/metadata_windows/metadata_windows_all_subjects_compact.npz \
  --out_dir /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/exp1-metadata_all/runs_metadata_cnn \
  --epochs 80 \
  --batch_size 128 \
  --lr 1e-3 \
  --patience 15
```

## Step 4: audit size

```bash
python scripts/04_audit_metadata_outputs.py \
  --root /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/exp1-metadata_all
```

The fixed pipeline should not generate 25 GB.
