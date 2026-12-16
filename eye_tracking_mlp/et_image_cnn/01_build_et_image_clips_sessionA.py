#!/usr/bin/env python3
"""
Build raw eye-tracking image clips from egoEMOTION et.npy for Session A.

Input per subject:
  RAW_ROOT/<subject_id>/et.npy               # shape usually (T,48,128), uint8/grayscale
  RAW_ROOT/task_times.npy                    # dict with video_Emotion intervals

Output per subject:
  /path/to/work_dir/et_image_cnn_cache/session_A/subject_005.npz

Each saved sample:
  clips:   (N, 16, H, W)
  labels:  (N,)
  subject: (N,)
  windows: (N,2)
"""
import sys
import json
from pathlib import Path

import numpy as np

# Compatibility for task_times.npy pickled with newer numpy
sys.modules.setdefault("numpy._core", np.core)
sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
sys.modules.setdefault("numpy._core.numeric", np.core.numeric)

RAW_ROOT = Path("/path/to/work_dir/egoemotion_table8_9/raw_data/egoEMOTION")
OUT_ROOT = Path("/path/to/work_dir/et_image_cnn_cache/session_A")

FPS = 90
WINDOW_SEC = 4
STRIDE_SEC = 2
CLIP_LEN = 16
MAX_WINDOWS_PER_EMOTION = 20  # fast first baseline; increase later if needed

EMOTION_MAP = {
    "Amused": 0,
    "Angry": 1,
    "Awe": 2,
    "Content": 3,
    "Disgust": 4,
    "Excited": 5,
    "Fear": 6,
    "Neutral": 7,
    "Sadness": 8,
}

ORDERED_EMOTIONS = [
    "Amused",
    "Angry",
    "Awe",
    "Content",
    "Disgust",
    "Excited",
    "Fear",
    "Neutral",
    "Sadness",
]


def load_task_times():
    p = RAW_ROOT / "task_times.npy"
    obj = np.load(p, allow_pickle=True)
    if isinstance(obj, np.ndarray) and obj.shape == ():
        obj = obj.item()
    if not isinstance(obj, dict):
        raise RuntimeError(f"task_times.npy did not load as dict. Got {type(obj)}")
    return obj


def sample_clip(et, start, end, clip_len=16):
    if end <= start:
        return None
    idx = np.linspace(start, end - 1, clip_len).astype(int)
    idx = np.clip(idx, 0, len(et) - 1)
    clip = et[idx]
    if clip.ndim != 3:
        return None
    # Convert to uint8 if needed
    if clip.dtype != np.uint8:
        clip = np.asarray(clip)
        if clip.max() <= 1.0:
            clip = clip * 255.0
        clip = np.clip(clip, 0, 255).astype(np.uint8)
    return clip


def build_subject(subject_id, times):
    subject_dir = RAW_ROOT / subject_id
    et_path = subject_dir / "et.npy"
    if not et_path.exists():
        print(f"[SKIP] {subject_id}: missing et.npy")
        return None

    et = np.load(et_path, allow_pickle=False)
    if et.ndim != 3:
        print(f"[SKIP] {subject_id}: bad et shape {et.shape}")
        return None

    subject_times = times.get(subject_id, None)
    if subject_times is None:
        print(f"[SKIP] {subject_id}: missing task_times")
        return None

    clips, labels, emotions, windows = [], [], [], []
    win = WINDOW_SEC * FPS
    stride = STRIDE_SEC * FPS

    for emotion in ORDERED_EMOTIONS:
        key = f"video_{emotion}"
        if key not in subject_times:
            print(f"[WARN] {subject_id}: missing {key}")
            continue

        s, e = subject_times[key]
        s, e = int(s), int(e)
        s = max(0, min(s, len(et) - 1))
        e = max(s + 1, min(e, len(et)))

        starts = list(range(s, max(s + 1, e - win + 1), stride))
        if len(starts) == 0:
            starts = [s]

        if len(starts) > MAX_WINDOWS_PER_EMOTION:
            pick = np.linspace(0, len(starts) - 1, MAX_WINDOWS_PER_EMOTION).astype(int)
            starts = [starts[i] for i in pick]

        for st in starts:
            en = min(st + win, e)
            clip = sample_clip(et, st, en, CLIP_LEN)
            if clip is None:
                continue
            clips.append(clip)
            labels.append(EMOTION_MAP[emotion])
            emotions.append(emotion)
            windows.append([int(st), int(en)])

    if len(clips) == 0:
        print(f"[SKIP] {subject_id}: no clips")
        return None

    clips = np.stack(clips, axis=0)
    labels = np.array(labels, dtype=np.int64)
    windows = np.array(windows, dtype=np.int64)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUT_ROOT / f"subject_{subject_id}.npz"
    np.savez_compressed(
        out_path,
        clips=clips,
        labels=labels,
        emotions=np.array(emotions),
        windows=windows,
        subject=np.array([subject_id] * len(labels)),
    )

    print(f"[OK] {subject_id}: clips={clips.shape}, saved={out_path}")
    return {"subject": subject_id, "n_clips": int(len(labels)), "shape": list(clips.shape), "path": str(out_path)}


def main():
    times = load_task_times()
    subjects = sorted([p.name for p in RAW_ROOT.iterdir() if p.is_dir() and p.name.isdigit()])
    summary = []
    for sid in subjects:
        r = build_subject(sid, times)
        if r is not None:
            summary.append(r)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    with open(OUT_ROOT / "cache_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDONE")
    print("Subjects cached:", len(summary))
    print("Output:", OUT_ROOT)


if __name__ == "__main__":
    main()
