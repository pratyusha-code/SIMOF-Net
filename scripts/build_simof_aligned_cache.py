#!/usr/bin/env python3
"""Align ocular sequences and LBP-TOP descriptors to cached eye-image windows."""
import json
from pathlib import Path

import numpy as np


RAW = Path("/path/to/work_dir/egoemotion_table8_9/raw_data/egoEMOTION")
IMAGE_CACHE = Path("/path/to/work_dir/et_image_cnn_cache/session_A")
OUT = Path("/path/to/work_dir/simof_net_cache/session_A")
SIGNAL_LENGTH = 128
LBPTOP_LENGTH = 32


def resample(segment, length):
    segment = np.asarray(segment, dtype=np.float32)
    if segment.ndim == 1:
        segment = segment[:, None]
    if len(segment) == 0:
        return np.zeros((length, segment.shape[1]), dtype=np.float32)
    indices = np.linspace(0, len(segment) - 1, length).astype(np.int64)
    return segment[indices]


def robust_finite(x):
    x = np.asarray(x, dtype=np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def build_subject(image_cache):
    sid = image_cache.stem.replace("subject_", "")
    image_data = np.load(image_cache, allow_pickle=True)
    windows = image_data["windows"].astype(np.int64)
    labels = image_data["labels"].astype(np.int64)
    raw_dir = RAW / sid

    gaze = np.load(raw_dir / "gaze_90fps.npy", mmap_mode="r")
    pupils = np.load(raw_dir / "pupils_90fps.npy", mmap_mode="r")
    intensity = np.load(raw_dir / "intensity_90fps.npy", mmap_mode="r")
    lbptop = np.load(raw_dir / "lbptop.npy", mmap_mode="r")

    aligned_gaze, aligned_pupils, aligned_intensity, aligned_lbptop = [], [], [], []
    for start, end in windows:
        end_signal = min(int(end), len(gaze), len(pupils), len(intensity))
        start_signal = min(max(0, int(start)), max(0, end_signal - 1))
        aligned_gaze.append(resample(gaze[start_signal:end_signal], SIGNAL_LENGTH))
        aligned_pupils.append(resample(pupils[start_signal:end_signal], SIGNAL_LENGTH))
        aligned_intensity.append(resample(intensity[start_signal:end_signal], SIGNAL_LENGTH))

        # LBP-TOP is sampled at approximately one tenth of the 90-FPS streams.
        lbp_start = min(max(0, int(start) // 10), max(0, len(lbptop) - 1))
        lbp_end = min(max(lbp_start + 1, int(np.ceil(end / 10))), len(lbptop))
        aligned_lbptop.append(resample(lbptop[lbp_start:lbp_end], LBPTOP_LENGTH))

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"subject_{sid}.npz"
    np.savez_compressed(
        out_path,
        gaze=robust_finite(np.stack(aligned_gaze)),
        pupils=robust_finite(np.stack(aligned_pupils)),
        intensity=robust_finite(np.stack(aligned_intensity)),
        lbptop=robust_finite(np.stack(aligned_lbptop)),
        labels=labels,
        windows=windows,
        subject=np.asarray([sid] * len(labels)),
    )
    return {
        "subject": sid,
        "samples": int(len(labels)),
        "gaze_shape": list(np.stack(aligned_gaze).shape),
        "pupils_shape": list(np.stack(aligned_pupils).shape),
        "intensity_shape": list(np.stack(aligned_intensity).shape),
        "lbptop_shape": list(np.stack(aligned_lbptop).shape),
        "path": str(out_path),
    }


def main():
    summaries = []
    for image_cache in sorted(IMAGE_CACHE.glob("subject_*.npz")):
        summary = build_subject(image_cache)
        summaries.append(summary)
        print(summary["subject"], summary["samples"])
    (OUT / "cache_summary.json").write_text(json.dumps(summaries, indent=2))
    print(f"Built aligned cache for {len(summaries)} subjects at {OUT}")


if __name__ == "__main__":
    main()
