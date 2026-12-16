# Experiment 1 Codes

This folder contains the custom EgoEmotion experiment code. Treat `egoemotion_clean_scripts/`
as the current, maintained pipeline. The Python files in this folder root are older
one-off or exploratory scripts kept for reference until they are intentionally merged
or removed.

## Current Pipeline

Run the clean scripts in this order:

```text
egoemotion_clean_scripts/01_cache_face_windows_one_subject.py
egoemotion_clean_scripts/00_plot_cached_face_npy.py
egoemotion_clean_scripts/02_cache_face_windows_all_subjects.py
egoemotion_clean_scripts/03_train_webcam_from_cached_faces.py
egoemotion_clean_scripts/04_train_adaptive_fusion_face_sensors.py
```

The idea is:

1. Cache face windows for one subject.
2. Inspect a few cached `.npy` windows as preview images.
3. Cache all subjects after the sanity check looks correct.
4. Train a webcam-only baseline.
5. Train the adaptive fusion model using face windows plus sensor statistics.

## Suggested Local Layout

Keep generated files out of the source tree root:

```text
experiment1_codes/
  egoemotion_clean_scripts/   # current scripts
  data/                       # optional local symlinks or small manifests
  cache/                      # generated face-window cache
  outputs/                    # model outputs, reports, confusion matrices
  runs/                       # training logs
```

`data/`, `cache/`, `outputs/`, and `runs/` are ignored by git.

## Important Inputs

The clean scripts expect these two roots:

```text
ADA_ROOT   = prepared_emotion_only_with_metadata_all_subjects
BBOX_ROOT  = webcam_face_bboxes_all_subjects
```

Each subject should look roughly like:

```text
ADA_ROOT/subject_005/emotion_only/video_Amused/webcam.mp4
BBOX_ROOT/subject_005/video_Amused/webcam_face_bboxes.json
```

The scripts also support a few alternate bbox locations, but the layout above is the
cleanest target.

## Legacy Scripts

These root-level files are not the recommended entrypoint right now:

```text
fusion_adaptive_framewrk.py
generate_webcam_face_bboxes_all_subjects_ada.py
prepare_metadata_windows_all_subjects.py
prepare_metadata_windows_one_subject.py
train_i3d_all_subjects_ada.py
train_i3d_webcam_facecrop_all_subjects_ada.py
train_metadata_cnn_all_subjects.py
train_webcam_metadata_fusion.py
```

Keep them until the clean pipeline fully replaces them. When borrowing logic from
them, move the useful part into `egoemotion_clean_scripts/` and document it here.

