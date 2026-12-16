#!/usr/bin/env python3
"""
01_prepare_metadata_windows_one_subject.py

Purpose:
  Sanity-check ONE subject's metadata/sensor streams.
  This script plots the selected sensor signals and optionally saves compact metadata windows.

Important fix from yesterday:
  - Does NOT include et.npy by default.
  - Caps high-dimensional sensors.
  - Accepts both --output_root and --out_root.
  - Saves plots + manifest, so you can verify something is created.

Expected input:
  DATA_ROOT/subject_005/emotion_only/video_Amused/*.npy

Outputs:
  OUT_ROOT/subject_005_signal_overview.png
  OUT_ROOT/subject_005_sensor_report.csv
  OUT_ROOT/subject_005_compact_windows.npz   [if --save_windows]
  OUT_ROOT/subject_005_window_manifest.csv   [if --save_windows]
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tqdm.auto import tqdm

SAFE_SENSOR_BASES = [
    "ecg", "eda", "gaze", "pupils", "rr",
    "ppg_ear", "ppg_nose", "imu_right", "intensity",
]

# et is intentionally excluded by default because it can become huge/high-dimensional.
DEFAULT_EXCLUDE_BASES = {"et"}


def canonical_subject_name(s: str) -> str:
    s = str(s).strip()
    if s.startswith("subject_"):
        return s
    return f"subject_{s.zfill(3)}"


def sensor_candidates(emotion_dir: Path, base: str) -> List[Path]:
    """Support both old names like ecg.npy and new names like ecg_90fps.npy."""
    cands = []
    for name in [f"{base}_90fps.npy", f"{base}.npy"]:
        p = emotion_dir / name
        if p.exists():
            cands.append(p)
    # fallback: any matching file beginning with base
    cands.extend(sorted(emotion_dir.glob(f"{base}*.npy")))
    # unique, stable
    seen = set()
    out = []
    for p in cands:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def load_sensor_array(path: Path, max_flat_channels: int) -> Tuple[Optional[np.ndarray], Dict]:
    info = {
        "file": str(path),
        "loaded": False,
        "raw_shape": None,
        "final_shape": None,
        "used_channels": 0,
        "skipped_reason": "",
    }
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as e:
        info["skipped_reason"] = f"load_error: {e}"
        return None, info

    arr = np.asarray(arr)
    info["raw_shape"] = str(tuple(arr.shape))
    if arr.size == 0:
        info["skipped_reason"] = "empty"
        return None, info

    # Convert to (T, C). Time is assumed first for egoEMOTION prepared sensor arrays.
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2:
        # If accidentally (C,T), transpose only for very small first dimension.
        if arr.shape[0] <= 32 and arr.shape[1] > arr.shape[0] * 4:
            arr = arr.T
    else:
        # Flatten all non-time dimensions, but cap later.
        arr = arr.reshape(arr.shape[0], -1)

    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if arr.shape[1] > max_flat_channels:
        arr = arr[:, :max_flat_channels]
        info["skipped_reason"] = f"channel_capped_to_{max_flat_channels}"

    info["loaded"] = True
    info["final_shape"] = str(tuple(arr.shape))
    info["used_channels"] = int(arr.shape[1])
    return arr, info


def load_emotion_sensors(emotion_dir: Path, sensor_bases: List[str], max_flat_channels: int):
    arrays = []
    channel_names = []
    report_rows = []

    for base in sensor_bases:
        if base in DEFAULT_EXCLUDE_BASES:
            continue
        paths = sensor_candidates(emotion_dir, base)
        if not paths:
            report_rows.append({"emotion": emotion_dir.name, "sensor": base, "file": "", "loaded": False, "raw_shape": "", "final_shape": "", "used_channels": 0, "note": "missing"})
            continue
        path = paths[0]
        arr, info = load_sensor_array(path, max_flat_channels=max_flat_channels)
        report_rows.append({
            "emotion": emotion_dir.name,
            "sensor": base,
            "file": path.name,
            "loaded": info["loaded"],
            "raw_shape": info["raw_shape"],
            "final_shape": info["final_shape"],
            "used_channels": info["used_channels"],
            "note": info["skipped_reason"],
        })
        if arr is None:
            continue
        arrays.append(arr)
        for c in range(arr.shape[1]):
            channel_names.append(base if arr.shape[1] == 1 else f"{base}_{c}")

    if not arrays:
        return None, [], report_rows

    min_len = min(a.shape[0] for a in arrays)
    arrays = [a[:min_len] for a in arrays]
    data_tc = np.concatenate(arrays, axis=1)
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
    if window_len <= 0 or stride_len <= 0:
        raise ValueError("window_sec and stride_sec must produce positive frame lengths")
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


def plot_subject_overview(subject: str, emotion_payloads: Dict[str, Tuple[np.ndarray, List[str]]], out_png: Path, max_points: int):
    # Plot first 6 channels from up to 3 emotions to avoid unreadable huge figures.
    selected = list(emotion_payloads.items())[:3]
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 1, figsize=(16, 4 * len(selected)), squeeze=False)
    for r, (emotion, (data_tc, channel_names)) in enumerate(selected):
        ax = axes[r][0]
        n = min(max_points, data_tc.shape[0])
        step = max(1, data_tc.shape[0] // n)
        x = np.arange(0, data_tc.shape[0], step)[:n]
        max_ch = min(6, data_tc.shape[1])
        for c in range(max_ch):
            y = data_tc[x, c]
            y = (y - np.nanmean(y)) / (np.nanstd(y) + 1e-6)
            ax.plot(x, y, label=channel_names[c], linewidth=0.8)
        ax.set_title(f"{subject} / {emotion} | first {max_ch} channels z-scored for visual check")
        ax.set_xlabel("Sensor frame")
        ax.set_ylabel("Z-score")
        ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--output_root", "--out_root", dest="output_root", required=True)
    p.add_argument("--emotion_subdir", default="emotion_only")
    p.add_argument("--sensor_bases", nargs="*", default=SAFE_SENSOR_BASES)
    p.add_argument("--window_sec", type=float, default=4.0)
    p.add_argument("--stride_sec", type=float, default=2.0)
    p.add_argument("--sensor_fps", type=float, default=90.0)
    p.add_argument("--target_len", type=int, default=128)
    p.add_argument("--max_flat_channels", type=int, default=16)
    p.add_argument("--save_windows", action="store_true")
    p.add_argument("--max_plot_points", type=int, default=2500)
    args = p.parse_args()

    data_root = Path(args.data_root)
    subject = canonical_subject_name(args.subject)
    subj_root = data_root / subject
    emotion_root = subj_root / args.emotion_subdir if (subj_root / args.emotion_subdir).exists() else subj_root
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Data root     : {data_root}")
    print(f"Subject       : {subject}")
    print(f"Emotion root  : {emotion_root}")
    print(f"Output root   : {out_root}")
    print(f"et.npy default: excluded")

    if not emotion_root.exists():
        raise FileNotFoundError(f"Emotion root does not exist: {emotion_root}")

    emotion_dirs = sorted([p for p in emotion_root.iterdir() if p.is_dir() and p.name.startswith("video_")])
    print(f"Emotion folders found: {len(emotion_dirs)}")

    all_reports = []
    emotion_payloads = {}
    X_all = []
    manifest_rows = []
    label_names = []

    for emotion_dir in tqdm(emotion_dirs, desc=f"Loading {subject} emotions"):
        data_tc, channel_names, report_rows = load_emotion_sensors(emotion_dir, args.sensor_bases, args.max_flat_channels)
        all_reports.extend(report_rows)
        if data_tc is None:
            print(f"[WARN] No usable sensor data: {emotion_dir}")
            continue
        emotion_payloads[emotion_dir.name] = (data_tc, channel_names)

        if args.save_windows:
            X, rows = make_windows(data_tc, args.target_len, args.window_sec, args.stride_sec, args.sensor_fps)
            label = emotion_dir.name.replace("video_", "")
            X_all.append(X)
            label_names.extend([label] * X.shape[0])
            for row in rows:
                row.update({"subject": subject, "emotion": emotion_dir.name, "label_name": label, "num_channels": int(X.shape[1]), "target_len": args.target_len})
                manifest_rows.append(row)

    report_df = pd.DataFrame(all_reports)
    report_path = out_root / f"{subject}_sensor_report.csv"
    report_df.to_csv(report_path, index=False)

    plot_path = out_root / f"{subject}_signal_overview.png"
    plot_subject_overview(subject, emotion_payloads, plot_path, max_points=args.max_plot_points)

    print(f"Saved sensor report: {report_path}")
    print(f"Saved signal plot  : {plot_path}")

    summary = {
        "subject": subject,
        "emotion_root": str(emotion_root),
        "num_emotions_loaded": len(emotion_payloads),
        "excluded_by_default": sorted(DEFAULT_EXCLUDE_BASES),
        "sensor_bases": args.sensor_bases,
        "max_flat_channels_per_sensor": args.max_flat_channels,
    }

    if args.save_windows and X_all:
        X = np.concatenate(X_all, axis=0).astype(np.float32)
        labels = np.array(label_names)
        npz_path = out_root / f"{subject}_compact_windows.npz"
        np.savez_compressed(npz_path, X=X, labels=labels, subject=np.array([subject] * len(labels)))
        manifest_path = out_root / f"{subject}_window_manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)
        summary.update({"windows_saved": int(X.shape[0]), "X_shape": list(X.shape), "npz_path": str(npz_path), "manifest_path": str(manifest_path)})
        print(f"Saved compact windows NPZ: {npz_path} shape={X.shape}")
        print(f"Saved window manifest    : {manifest_path}")

    summary_path = out_root / f"{subject}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary     : {summary_path}")


if __name__ == "__main__":
    main()
