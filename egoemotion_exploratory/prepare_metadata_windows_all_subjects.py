#!/usr/bin/env python3
"""
Prepare metadata/sensor windows for all subjects in egoEMOTION.

Expected input structure, for each subject:
  DATA_ROOT/subject_005/emotion_only/video_Amused/*.npy
or sometimes:
  DATA_ROOT/subject_005/video_Amused/*.npy

Each emotion folder may contain sensor arrays such as:
  ecg.npy, eda.npy, gaze.npy, imu_right.npy, intensity.npy,
  ppg_ear.npy, ppg_nose.npy, pupils.npy, rr.npy, et.npy

Output structure:
  OUTPUT_ROOT/subject_005/video_Amused/win_0000_0p00_4p00.npy

Each saved window has shape:
  (num_channels, target_len)

Default target_len is 128 because your checked sample had shape (16, 128).
"""

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from tqdm.auto import tqdm


DEFAULT_SENSOR_FILES = [
    "ecg.npy",
    "eda.npy",
    "gaze.npy",
    "imu_right.npy",
    "intensity.npy",
    "ppg_ear.npy",
    "ppg_nose.npy",
    "pupils.npy",
    "rr.npy",
    "et.npy",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root containing subject folders, e.g. prepared_emotion_only_with_metadata_all_subjects")
    parser.add_argument("--output_root", type=str, required=True,
                        help="Where metadata windows will be saved")
    parser.add_argument("--subjects", nargs="*", default=None,
                        help="Optional list of subject IDs, e.g. 005 006. If omitted, all subject_* folders are used.")
    parser.add_argument("--emotion_subdir", type=str, default="emotion_only",
                        help="Subfolder inside each subject that contains video_Emotion folders. Use empty string if not needed.")
    parser.add_argument("--window_sec", type=float, default=4.0)
    parser.add_argument("--stride_sec", type=float, default=2.0)
    parser.add_argument("--sensor_fps", type=float, default=90.0,
                        help="Original sensor sampling rate before resampling/cropping")
    parser.add_argument("--target_len", type=int, default=128,
                        help="Final time length per window. Your verified sample used 128.")
    parser.add_argument("--sensor_files", nargs="*", default=DEFAULT_SENSOR_FILES,
                        help="Sensor .npy filenames to include. Multidimensional sensors become multiple channels.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip emotion folders that already have .npy outputs.")
    return parser.parse_args()


def canonical_subject_name(s: str) -> str:
    s = str(s).strip()
    if s.startswith("subject_"):
        return s
    return f"subject_{s.zfill(3)}"


def find_subject_dirs(data_root: Path, subjects: Optional[List[str]]) -> List[Path]:
    if subjects:
        dirs = []
        for s in subjects:
            d = data_root / canonical_subject_name(s)
            if d.exists():
                dirs.append(d)
            else:
                print(f"[WARN] Missing subject folder: {d}")
        return sorted(dirs)
    return sorted([p for p in data_root.iterdir() if p.is_dir() and p.name.startswith("subject_")])


def get_emotion_root(subject_dir: Path, emotion_subdir: str) -> Path:
    if emotion_subdir and (subject_dir / emotion_subdir).exists():
        return subject_dir / emotion_subdir
    return subject_dir


def load_sensor_array(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as e:
        print(f"[WARN] Could not load {path}: {e}")
        return None

    arr = np.asarray(arr)
    if arr.size == 0:
        return None

    # Convert to shape (T, C)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim == 2:
        # Heuristic: time dimension is usually the larger one.
        # If shape is (C, T), transpose to (T, C).
        if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 32:
            arr = arr.T
    else:
        # Flatten all feature dimensions except time.
        arr = arr.reshape(arr.shape[0], -1)

    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def load_emotion_sensors(emotion_dir: Path, sensor_files: List[str]) -> Tuple[Optional[np.ndarray], List[str]]:
    arrays = []
    channel_names = []

    for fname in sensor_files:
        path = emotion_dir / fname
        arr = load_sensor_array(path)
        if arr is None:
            continue

        base = Path(fname).stem
        for c in range(arr.shape[1]):
            channel_names.append(base if arr.shape[1] == 1 else f"{base}_{c}")
        arrays.append(arr)

    if not arrays:
        return None, []

    min_len = min(a.shape[0] for a in arrays)
    if min_len < 2:
        return None, []

    arrays = [a[:min_len] for a in arrays]
    data = np.concatenate(arrays, axis=1)  # (T, C)
    return data, channel_names


def resize_time(window_tc: np.ndarray, target_len: int) -> np.ndarray:
    """Resample window from (T, C) to (target_len, C) by linear interpolation."""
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


def zscore_per_channel(x_ct: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize each channel independently for one window. Input/output shape (C, T)."""
    mean = x_ct.mean(axis=1, keepdims=True)
    std = x_ct.std(axis=1, keepdims=True)
    return ((x_ct - mean) / (std + eps)).astype(np.float32)


def save_metadata_json(out_dir: Path, channel_names: List[str], args):
    meta = {
        "channel_names": channel_names,
        "num_channels": len(channel_names),
        "target_len": args.target_len,
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec,
        "sensor_fps": args.sensor_fps,
        "sensor_files": args.sensor_files,
        "normalization": "per-window per-channel z-score",
        "shape": "(channels, time)",
    }
    with open(out_dir / "metadata_info.json", "w") as f:
        json.dump(meta, f, indent=2)


def process_emotion_dir(emotion_dir: Path, out_emotion_dir: Path, args) -> int:
    if args.skip_existing and out_emotion_dir.exists() and len(list(out_emotion_dir.glob("*.npy"))) > 0:
        return len(list(out_emotion_dir.glob("*.npy")))

    if out_emotion_dir.exists() and args.overwrite:
        shutil.rmtree(out_emotion_dir)
    out_emotion_dir.mkdir(parents=True, exist_ok=True)

    data_tc, channel_names = load_emotion_sensors(emotion_dir, args.sensor_files)
    if data_tc is None:
        print(f"[WARN] No usable sensors in {emotion_dir}")
        return 0

    window_len = int(round(args.window_sec * args.sensor_fps))
    stride_len = int(round(args.stride_sec * args.sensor_fps))

    if window_len <= 0 or stride_len <= 0:
        raise ValueError("window_sec and stride_sec must produce positive lengths")

    total_len = data_tc.shape[0]
    if total_len < window_len:
        # Still create one resized full-window sample if the emotion segment is short.
        starts = [0]
    else:
        starts = list(range(0, total_len - window_len + 1, stride_len))

    count = 0
    for idx, start in enumerate(starts):
        end = min(start + window_len, total_len)
        window_tc = data_tc[start:end]
        window_tc = resize_time(window_tc, args.target_len)  # (target_len, C)
        window_ct = window_tc.T  # (C, target_len)
        window_ct = zscore_per_channel(window_ct)

        start_sec = start / args.sensor_fps
        end_sec = end / args.sensor_fps
        start_tag = f"{start_sec:.2f}".replace(".", "p")
        end_tag = f"{end_sec:.2f}".replace(".", "p")
        out_name = f"win_{idx:04d}_{start_tag}_{end_tag}.npy"
        np.save(out_emotion_dir / out_name, window_ct.astype(np.float32))
        count += 1

    save_metadata_json(out_emotion_dir, channel_names, args)
    return count


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    subject_dirs = find_subject_dirs(data_root, args.subjects)
    print(f"Found subject folders: {len(subject_dirs)}")

    grand_total = 0
    summary = []

    for subject_dir in tqdm(subject_dirs, desc="Processing subjects", unit="subject"):
        emotion_root = get_emotion_root(subject_dir, args.emotion_subdir)
        emotion_dirs = sorted([p for p in emotion_root.iterdir() if p.is_dir() and p.name.startswith("video_")]) if emotion_root.exists() else []

        if not emotion_dirs:
            print(f"[WARN] No video_* emotion folders found for {subject_dir}")
            continue

        subject_total = 0
        for emotion_dir in tqdm(emotion_dirs, desc=f"{subject_dir.name} emotions", leave=False):
            out_emotion_dir = output_root / subject_dir.name / emotion_dir.name
            n = process_emotion_dir(emotion_dir, out_emotion_dir, args)
            subject_total += n
            summary.append((subject_dir.name, emotion_dir.name, n))

        grand_total += subject_total
        print(f"[OK] {subject_dir.name}: {subject_total} windows")

    # Save summary CSV
    summary_path = output_root / "metadata_window_summary.csv"
    with open(summary_path, "w") as f:
        f.write("subject,emotion,num_windows\n")
        for s, e, n in summary:
            f.write(f"{s},{e},{n}\n")

    print("\nDone.")
    print(f"Output root: {output_root}")
    print(f"Total windows: {grand_total}")
    print(f"Summary CSV: {summary_path}")


if __name__ == "__main__":
    main()
