#!/usr/bin/env python3
"""
Prepare window-level metadata/physiology tensors for ONE subject from egoEMOTION.

Creates saved .npy windows for each emotion trial:
  output_root/ws2p0_st2p0_tl256/subject_005/video_Fear/win_0000_0p00_2p00.npy

Each saved file contains a float32 array of shape [D, target_len], where D is the
concatenated sensor feature dimension.

Also writes a manifest CSV with paths, labels, subject, task, start/end seconds.
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

DEFAULT_SENSOR_FILES = [
    "ecg_90fps.npy",
    "eda_90fps.npy",
    "gaze_90fps.npy",
    "pupils_90fps.npy",
    "rr_90fps.npy",
    "ppg_ear_90fps.npy",
    "ppg_nose_90fps.npy",
    "imu_right_90fps.npy",
    "intensity_90fps.npy",
]


def safe_name_float(x: float) -> str:
    return f"{x:.1f}".replace(".", "p")


def to_2d_time_feature(arr):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2:
        pass
    else:
        T = arr.shape[0]
        arr = arr.reshape(T, -1)
    return arr.astype(np.float32)


def zscore_per_feature(x):
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (x - mean) / std


def resample_time_series(x, target_len):
    T, D = x.shape
    if T == target_len:
        return x.astype(np.float32)
    if T <= 1:
        return np.repeat(x, target_len, axis=0).astype(np.float32)

    old_idx = np.linspace(0, T - 1, num=T)
    new_idx = np.linspace(0, T - 1, num=target_len)
    out = np.zeros((target_len, D), dtype=np.float32)
    for d in range(D):
        out[:, d] = np.interp(new_idx, old_idx, x[:, d])
    return out.astype(np.float32)


def load_sensor_trial(task_dir: Path, sensor_files):
    arrays = []
    dims = {}
    min_T = None

    for sensor_file in sensor_files:
        p = task_dir / sensor_file
        if not p.exists():
            raise FileNotFoundError(f"Missing sensor file: {p}")
        arr = np.load(p, allow_pickle=True)
        arr = to_2d_time_feature(arr)
        dims[sensor_file] = arr.shape[1]
        arrays.append(arr)
        min_T = arr.shape[0] if min_T is None else min(min_T, arr.shape[0])

    # Align sensors by truncating to minimum available length in this trial.
    arrays = [a[:min_T] for a in arrays]
    x = np.concatenate(arrays, axis=1).astype(np.float32)  # [T, D]
    return x, dims, min_T


def build_windows_for_subject(args):
    data_root = Path(args.data_root)
    subject = args.subject
    if not subject.startswith("subject_"):
        subject = f"subject_{subject}"

    subj_dir = data_root / subject / args.emotion_subdir
    if not subj_dir.exists():
        raise FileNotFoundError(f"Subject emotion folder not found: {subj_dir}")

    sensor_files = args.sensor_files if args.sensor_files else DEFAULT_SENSOR_FILES
    sensor_files = [s.strip() for s in sensor_files]

    cfg_name = f"ws{safe_name_float(args.window_sec)}_st{safe_name_float(args.stride_sec)}_tl{args.target_len}_fps{safe_name_float(args.sensor_fps)}"
    out_root = Path(args.output_root) / cfg_name / subject
    out_root.mkdir(parents=True, exist_ok=True)

    task_dirs = sorted([p for p in subj_dir.iterdir() if p.is_dir() and p.name.startswith("video_")])
    print(f"Data root     : {data_root}")
    print(f"Subject       : {subject}")
    print(f"Subject folder: {subj_dir}")
    print(f"Output root   : {out_root}")
    print(f"Window sec    : {args.window_sec}")
    print(f"Stride sec    : {args.stride_sec}")
    print(f"Target len    : {args.target_len}")
    print(f"Sensor FPS    : {args.sensor_fps}")
    print(f"Tasks found   : {len(task_dirs)}")
    print("Sensor files  :")
    for s in sensor_files:
        print(f"  - {s}")

    rows = []
    failures = []
    class_counts = defaultdict(int)

    window_frames = int(round(args.window_sec * args.sensor_fps))
    stride_frames = int(round(args.stride_sec * args.sensor_fps))
    if window_frames <= 0 or stride_frames <= 0:
        raise ValueError("window_sec and stride_sec must produce positive frame counts")

    for task_dir in tqdm(task_dirs, desc=f"Preparing {subject}"):
        task = task_dir.name
        label_name = task.replace("video_", "")
        task_out = out_root / task
        task_out.mkdir(parents=True, exist_ok=True)

        try:
            trial_x, sensor_dims, total_T = load_sensor_trial(task_dir, sensor_files)
        except Exception as e:
            failures.append({"task": task, "error": str(e)})
            continue

        if total_T < 2:
            failures.append({"task": task, "error": f"Too short: {total_T} frames"})
            continue

        # If trial is shorter than one window, create one padded/resampled full-window sample.
        starts = list(range(0, max(total_T - window_frames + 1, 1), stride_frames))
        if not starts:
            starts = [0]

        for win_idx, start in enumerate(starts):
            end = min(start + window_frames, total_T)
            seg = trial_x[start:end]
            if seg.shape[0] < 2:
                continue

            # Per-window normalization avoids trial-length bias and follows the training preprocessing.
            seg = zscore_per_feature(seg)
            seg = resample_time_series(seg, args.target_len)  # [target_len, D]
            seg = seg.T.astype(np.float32)                    # [D, target_len]

            start_sec = start / args.sensor_fps
            end_sec = end / args.sensor_fps
            out_name = f"win_{win_idx:04d}_{str(start_sec).replace('.', 'p')}_{str(end_sec).replace('.', 'p')}.npy"
            out_path = task_out / out_name

            if out_path.exists() and not args.overwrite:
                status = "skipped"
            else:
                np.save(out_path, seg)
                status = "written"

            rows.append({
                "subject": subject,
                "task": task,
                "label_name": label_name,
                "window_index": win_idx,
                "start_frame": start,
                "end_frame": end,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "n_sensor_frames": int(end - start),
                "target_len": args.target_len,
                "feature_dim": int(seg.shape[0]),
                "cache_path": str(out_path),
                "status": status,
            })
            class_counts[label_name] += 1

    manifest = pd.DataFrame(rows)
    manifest_path = Path(args.output_root) / cfg_name / f"{subject}_metadata_windows_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    meta = {
        "data_root": str(data_root),
        "subject": subject,
        "output_root": str(out_root),
        "config_name": cfg_name,
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec,
        "sensor_fps": args.sensor_fps,
        "target_len": args.target_len,
        "sensor_files": sensor_files,
        "total_windows": len(rows),
        "class_counts": dict(class_counts),
        "failures": failures,
    }
    meta_path = Path(args.output_root) / cfg_name / f"{subject}_metadata_windows_summary.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print("\nDone.")
    print(f"Total windows: {len(rows)}")
    print(f"Manifest     : {manifest_path}")
    print(f"Summary JSON : {meta_path}")
    print("Distribution:")
    for k in sorted(class_counts.keys()):
        print(f"  {k:10s}: {class_counts[k]}")
    if failures:
        print("Failures:")
        for x in failures:
            print(f"  {x['task']}: {x['error']}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--output_root", type=str, required=True)
    p.add_argument("--subject", type=str, required=True, help="e.g., 005 or subject_005")
    p.add_argument("--emotion_subdir", type=str, default="emotion_only")
    p.add_argument("--window_sec", type=float, default=2.0)
    p.add_argument("--stride_sec", type=float, default=2.0)
    p.add_argument("--sensor_fps", type=float, default=90.0)
    p.add_argument("--target_len", type=int, default=128)
    p.add_argument("--sensor_files", nargs="*", default=None)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    build_windows_for_subject(parse_args())
