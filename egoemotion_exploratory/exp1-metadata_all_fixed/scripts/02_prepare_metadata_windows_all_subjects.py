#!/usr/bin/env python3
"""
02_prepare_metadata_windows_all_subjects.py

Purpose:
  Build compact metadata/sensor windows for all subjects.

Important fix from yesterday:
  - Does NOT save one .npy file per window.
  - Does NOT include et.npy by default.
  - Caps high-dimensional sensors before concatenation.
  - Keeps only first --max_total_channels channels after concatenation by default.
  - Saves a single compressed NPZ + CSV manifest.

Output:
  OUTPUT_ROOT/metadata_windows_all_subjects_compact.npz
  OUTPUT_ROOT/metadata_windows_manifest.csv
  OUTPUT_ROOT/metadata_channel_report.csv
  OUTPUT_ROOT/metadata_build_summary.json

Default X shape:
  (N_windows, 16, 128)
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

SAFE_SENSOR_BASES = [
    "ecg", "eda", "gaze", "pupils", "rr",
    "ppg_ear", "ppg_nose", "imu_right", "intensity",
]

LABEL_ORDER = ["Neutral", "Fear", "Amused", "Awe", "Excited", "Angry", "Sadness", "Content", "Disgust"]


def canonical_subject_name(s: str) -> str:
    s = str(s).strip()
    if s.startswith("subject_"):
        return s
    return f"subject_{s.zfill(3)}"


def find_subject_dirs(data_root: Path, subjects: Optional[List[str]]) -> List[Path]:
    if subjects:
        out = []
        for s in subjects:
            p = data_root / canonical_subject_name(s)
            if p.exists():
                out.append(p)
            else:
                print(f"[WARN] Missing subject folder: {p}")
        return sorted(out)
    return sorted([p for p in data_root.iterdir() if p.is_dir() and p.name.startswith("subject_")])


def sensor_candidates(emotion_dir: Path, base: str) -> List[Path]:
    cands = []
    for name in [f"{base}_90fps.npy", f"{base}.npy"]:
        p = emotion_dir / name
        if p.exists():
            cands.append(p)
    cands.extend(sorted(emotion_dir.glob(f"{base}*.npy")))
    seen = set()
    out = []
    for p in cands:
        if p not in seen:
            out.append(p)
            seen.add(p)
    return out


def load_sensor_array(path: Path, max_flat_channels: int):
    info = {"file": path.name, "raw_shape": "", "final_shape": "", "used_channels": 0, "note": ""}
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as e:
        info["note"] = f"load_error: {e}"
        return None, info

    arr = np.asarray(arr)
    info["raw_shape"] = str(tuple(arr.shape))
    if arr.size == 0:
        info["note"] = "empty"
        return None, info

    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2:
        if arr.shape[0] <= 32 and arr.shape[1] > arr.shape[0] * 4:
            arr = arr.T
    else:
        arr = arr.reshape(arr.shape[0], -1)

    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if arr.shape[1] > max_flat_channels:
        arr = arr[:, :max_flat_channels]
        info["note"] = f"channel_capped_to_{max_flat_channels}"

    info["final_shape"] = str(tuple(arr.shape))
    info["used_channels"] = int(arr.shape[1])
    return arr, info


def load_emotion_sensors(emotion_dir: Path, sensor_bases: List[str], max_flat_channels: int, max_total_channels: int):
    arrays = []
    channel_names = []
    report_rows = []
    for base in sensor_bases:
        if base == "et":
            report_rows.append({"sensor": base, "file": "", "raw_shape": "", "final_shape": "", "used_channels": 0, "note": "excluded_default_high_dim"})
            continue
        paths = sensor_candidates(emotion_dir, base)
        if not paths:
            report_rows.append({"sensor": base, "file": "", "raw_shape": "", "final_shape": "", "used_channels": 0, "note": "missing"})
            continue
        arr, info = load_sensor_array(paths[0], max_flat_channels=max_flat_channels)
        info["sensor"] = base
        report_rows.append(info)
        if arr is None:
            continue
        arrays.append(arr)
        for c in range(arr.shape[1]):
            channel_names.append(base if arr.shape[1] == 1 else f"{base}_{c}")

    if not arrays:
        return None, [], report_rows

    min_len = min(a.shape[0] for a in arrays)
    if min_len < 2:
        return None, [], report_rows
    arrays = [a[:min_len] for a in arrays]
    data_tc = np.concatenate(arrays, axis=1).astype(np.float32)

    if data_tc.shape[1] > max_total_channels:
        data_tc = data_tc[:, :max_total_channels]
        channel_names = channel_names[:max_total_channels]
        report_rows.append({"sensor": "ALL", "file": "concat", "raw_shape": "", "final_shape": str(tuple(data_tc.shape)), "used_channels": int(data_tc.shape[1]), "note": f"total_channels_capped_to_{max_total_channels}"})

    return data_tc, channel_names, report_rows


def resample_time(window_tc: np.ndarray, target_len: int) -> np.ndarray:
    t, c = window_tc.shape
    if t == target_len:
        return window_tc.astype(np.float32)
    if t < 2:
        return np.zeros((target_len, c), dtype=np.float32)
    old_x = np.linspace(0.0, 1.0, t, dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = np.empty((target_len, c), dtype=np.float32)
    for i in range(c):
        out[:, i] = np.interp(new_x, old_x, window_tc[:, i]).astype(np.float32)
    return out


def zscore_window_ct(x_ct: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x_ct.mean(axis=1, keepdims=True)
    std = x_ct.std(axis=1, keepdims=True)
    std[std < eps] = 1.0
    return ((x_ct - mean) / std).astype(np.float32)


def make_windows(data_tc, target_len, window_sec, stride_sec, sensor_fps):
    window_len = int(round(window_sec * sensor_fps))
    stride_len = int(round(stride_sec * sensor_fps))
    total_len = data_tc.shape[0]
    starts = [0] if total_len < window_len else list(range(0, total_len - window_len + 1, stride_len))
    X = []
    rows = []
    for idx, start in enumerate(starts):
        end = min(start + window_len, total_len)
        w_tc = resample_time(data_tc[start:end], target_len=target_len)
        w_ct = zscore_window_ct(w_tc.T)
        X.append(w_ct.astype(np.float32))
        rows.append({"window_index": idx, "start_frame": start, "end_frame": end, "start_sec": start / sensor_fps, "end_sec": end / sensor_fps})
    return np.stack(X, axis=0), rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--output_root", "--out_root", dest="output_root", required=True)
    p.add_argument("--subjects", nargs="*", default=None)
    p.add_argument("--emotion_subdir", default="emotion_only")
    p.add_argument("--sensor_bases", nargs="*", default=SAFE_SENSOR_BASES)
    p.add_argument("--window_sec", type=float, default=4.0)
    p.add_argument("--stride_sec", type=float, default=2.0)
    p.add_argument("--sensor_fps", type=float, default=90.0)
    p.add_argument("--target_len", type=int, default=128)
    p.add_argument("--max_flat_channels", type=int, default=16)
    p.add_argument("--max_total_channels", type=int, default=16)
    p.add_argument("--label_order", nargs="*", default=LABEL_ORDER)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    npz_path = output_root / "metadata_windows_all_subjects_compact.npz"
    if npz_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {npz_path}. Use --overwrite to rebuild.")

    label_to_id = {name: i for i, name in enumerate(args.label_order)}
    subject_dirs = find_subject_dirs(data_root, args.subjects)
    print(f"Found subject folders: {len(subject_dirs)}")
    print("IMPORTANT: et.npy excluded unless you manually add it; default run is compact.")

    X_parts = []
    y_parts = []
    subj_parts = []
    label_name_parts = []
    manifest_rows = []
    channel_report_rows = []
    first_channel_names = None
    failures = []

    for subject_dir in tqdm(subject_dirs, desc="Subjects"):
        emotion_root = subject_dir / args.emotion_subdir if (subject_dir / args.emotion_subdir).exists() else subject_dir
        emotion_dirs = sorted([p for p in emotion_root.iterdir() if p.is_dir() and p.name.startswith("video_")]) if emotion_root.exists() else []
        if not emotion_dirs:
            failures.append({"subject": subject_dir.name, "emotion": "", "error": "no_video_emotion_dirs"})
            continue

        for emotion_dir in tqdm(emotion_dirs, desc=subject_dir.name, leave=False):
            label_name = emotion_dir.name.replace("video_", "")
            if label_name not in label_to_id:
                failures.append({"subject": subject_dir.name, "emotion": emotion_dir.name, "error": "label_not_in_label_order"})
                continue
            data_tc, channel_names, report_rows = load_emotion_sensors(
                emotion_dir,
                sensor_bases=args.sensor_bases,
                max_flat_channels=args.max_flat_channels,
                max_total_channels=args.max_total_channels,
            )
            for r in report_rows:
                rr = {"subject": subject_dir.name, "emotion": emotion_dir.name}
                rr.update(r)
                channel_report_rows.append(rr)

            if data_tc is None:
                failures.append({"subject": subject_dir.name, "emotion": emotion_dir.name, "error": "no_usable_sensors"})
                continue

            if first_channel_names is None:
                first_channel_names = channel_names

            # pad or crop to exact max_total_channels for stable model shape
            if data_tc.shape[1] < args.max_total_channels:
                pad = np.zeros((data_tc.shape[0], args.max_total_channels - data_tc.shape[1]), dtype=np.float32)
                data_tc = np.concatenate([data_tc, pad], axis=1)
                channel_names = channel_names + [f"pad_{i}" for i in range(args.max_total_channels - len(channel_names))]

            X, rows = make_windows(data_tc, args.target_len, args.window_sec, args.stride_sec, args.sensor_fps)
            y = np.full((X.shape[0],), label_to_id[label_name], dtype=np.int64)
            subjects = np.array([subject_dir.name] * X.shape[0])
            label_names = np.array([label_name] * X.shape[0])

            X_parts.append(X.astype(np.float32))
            y_parts.append(y)
            subj_parts.append(subjects)
            label_name_parts.append(label_names)

            for row in rows:
                row.update({
                    "subject": subject_dir.name,
                    "emotion": emotion_dir.name,
                    "label_name": label_name,
                    "label_id": label_to_id[label_name],
                    "num_channels": int(X.shape[1]),
                    "target_len": int(X.shape[2]),
                })
                manifest_rows.append(row)

    if not X_parts:
        raise RuntimeError("No metadata windows created. Check data_root and sensor filenames.")

    X_all = np.concatenate(X_parts, axis=0).astype(np.float32)
    y_all = np.concatenate(y_parts, axis=0).astype(np.int64)
    subjects_all = np.concatenate(subj_parts, axis=0)
    label_names_all = np.concatenate(label_name_parts, axis=0)

    np.savez_compressed(
        npz_path,
        X=X_all,
        y=y_all,
        subjects=subjects_all,
        label_names=label_names_all,
        label_order=np.array(args.label_order),
        channel_names=np.array(first_channel_names if first_channel_names is not None else []),
    )

    manifest_path = output_root / "metadata_windows_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    channel_report_path = output_root / "metadata_channel_report.csv"
    pd.DataFrame(channel_report_rows).to_csv(channel_report_path, index=False)

    summary = {
        "data_root": str(data_root),
        "output_root": str(output_root),
        "npz_path": str(npz_path),
        "X_shape": list(X_all.shape),
        "num_windows": int(X_all.shape[0]),
        "num_subjects": int(len(set(subjects_all.tolist()))),
        "label_order": args.label_order,
        "sensor_bases": args.sensor_bases,
        "excluded_default": ["et"],
        "max_flat_channels_per_sensor": args.max_flat_channels,
        "max_total_channels": args.max_total_channels,
        "target_len": args.target_len,
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec,
        "sensor_fps": args.sensor_fps,
        "failures": failures,
    }
    summary_path = output_root / "metadata_build_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone.")
    print(f"Saved NPZ             : {npz_path}")
    print(f"X shape               : {X_all.shape}")
    print(f"Saved manifest        : {manifest_path}")
    print(f"Saved channel report  : {channel_report_path}")
    print(f"Saved summary         : {summary_path}")


if __name__ == "__main__":
    main()
