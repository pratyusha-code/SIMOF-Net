# EgoEmotion Clean Scripts

These scripts are the maintained Experiment 1 workflow. They are numbered in the
order they should be run.

## 01. Cache One Subject

Use this first. It creates small face-crop clips from one subject so you can verify
the face crops before spending time on every subject.

```bash
python3 01_cache_face_windows_one_subject.py \
  --ada_root /path/to/prepared_emotion_only_with_metadata_all_subjects \
  --bbox_root /path/to/webcam_face_bboxes_all_subjects \
  --out_root ../cache/face_windows \
  --subject 005 \
  --save_preview
```

Outputs:

```text
../cache/face_windows/subject_005/video_Amused/*.npy
../cache/face_windows/subject_005/video_Amused/*.json
../cache/face_windows/subject_005/_preview/*.png
```

## 00. Preview A Cached Window

Use this when you want to inspect a specific `.npy` file.

```bash
python3 00_plot_cached_face_npy.py \
  --npy ../cache/face_windows/subject_005/video_Amused/win_0000_0p00_4p00.npy
```

## 02. Cache All Subjects

Run this only after the one-subject preview looks correct.

```bash
python3 02_cache_face_windows_all_subjects.py \
  --ada_root /path/to/prepared_emotion_only_with_metadata_all_subjects \
  --bbox_root /path/to/webcam_face_bboxes_all_subjects \
  --out_root ../cache/face_windows \
  --save_preview \
  --skip_existing
```

## 03. Webcam-Only Baseline

Train the face-window baseline.

```bash
python3 03_train_webcam_from_cached_faces.py \
  --cache_root ../cache/face_windows \
  --out_dir ../outputs/webcam_only
```

## 04. Adaptive Fusion

Train face-window plus sensor-stat fusion.

```bash
python3 04_train_adaptive_fusion_face_sensors.py \
  --cache_root ../cache/face_windows \
  --prepared_root /path/to/prepared_emotion_only_with_metadata_all_subjects \
  --out_dir ../outputs/adaptive_fusion \
  --cache_sensor_features
```

## Notes

- Cached face arrays are expected to be RGB `uint8` with shape `(3,T,H,W)`.
- Subject splits are subject-level splits, not random window-level splits.
- `et.npy` is intentionally excluded from the default fusion sensor files because it
  can be high-dimensional and heavy.
- If you need a debug run, use `--max_windows_per_emotion` during caching and fewer
  epochs during training.

