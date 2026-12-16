# ET Image CNN baseline for egoEMOTION Session A

Place this whole folder under:

```text
cvip_eye_tracking_mlp/et_image_cnn/
```

Run from:

```bash
cd /path/to/home/Research_Experiments_Codes-EgoEmotion/cvip_eye_tracking_mlp
```

## 1. Build eye-image clips from raw `et.npy`

```bash
python et_image_cnn/01_build_et_image_clips_sessionA.py
```

Output:

```text
/path/to/work_dir/et_image_cnn_cache/session_A/
```

## 2. Train raw ET image CNN baseline

Small sanity run:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
python et_image_cnn/02_train_et_cnn_fixed_split.py --epochs 5 --batch-size 32
```

Proper first run:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
python et_image_cnn/02_train_et_cnn_fixed_split.py --epochs 20 --batch-size 32
```

Output:

```text
/path/to/work_dir/et_image_cnn_results/session_A_fixed_split/
```

## 3. Extract CNN embeddings

```bash
python et_image_cnn/03_extract_et_cnn_embeddings.py
```

Output:

```text
/path/to/work_dir/et_image_cnn_embeddings/session_A/et_cnn_embeddings.npz
```

## 4. Fuse CNN embeddings with paper features

Runs compact fusion:

```text
CNN_ET + gaze + pupils + EDA + RR
```

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
python et_image_cnn/04_fuse_cnn_embeddings_with_table8_features.py
```

Output:

```text
/path/to/work_dir/et_image_cnn_fusion_results/session_A_fixed_split/
```

## Main comparison targets

Compare against earlier fixed-split results:

```text
Fixed RF ET all                     = 0.3196 Macro-F1
Fixed PyTorch MLP ET all            = 0.2828 Macro-F1
Fixed PyTorch MLP gaze+pupil+EDA+RR = 0.3317 Macro-F1
```
