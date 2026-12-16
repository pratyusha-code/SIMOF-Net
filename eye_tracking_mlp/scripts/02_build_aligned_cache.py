#!/usr/bin/env python3
"""
Build aligned MLP feature cache from raw egoEMOTION synchronized streams.

Input root:
  /path/to/work_dir/egoemotion_table8_9/raw_data/egoEMOTION

Uses:
  task_times.npy
  subject_id/*_90fps.npy where available

Output:
  /path/to/work_dir/cvip_eye_tracking_mlp_cache/session_A/aligned_samples.npz
  /path/to/work_dir/cvip_eye_tracking_mlp_cache/session_B/aligned_samples.npz

Each row = one subject-task/video interval.
Each modality = statistical feature vector extracted from the interval.

Important:
- Session A labels come from video_<Emotion> keys.
- Session B labels come from task-name mapping below.
"""

from pathlib import Path
import argparse
import json
import sys
import numpy as np


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

DATA_ROOT = Path(
    "/path/to/work_dir/egoemotion_table8_9/raw_data/egoEMOTION"
)

CACHE_ROOT = Path(
    "/path/to/work_dir/cvip_eye_tracking_mlp_cache"
)


# ---------------------------------------------------------------------
# Class labels
# ---------------------------------------------------------------------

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

INV_EMOTION_MAP = {v: k for k, v in EMOTION_MAP.items()}


# ---------------------------------------------------------------------
# Session B task mapping
# ---------------------------------------------------------------------

SESSION_B_TASK_TO_EMOTION = {
    "trynottolaugh": "Amused",
    "sadletter": "Sadness",
    "slenderman": "Fear",
    "jellybean": "Disgust",
    "painting": "Content",
    "flappybird": "Angry",
    "jenga": "Excited",
}


# ---------------------------------------------------------------------
# Modalities
# ---------------------------------------------------------------------

MODALITY_FILES = {
    # Eye tracking derived signals
    "pupils": ["pupils_90fps.npy", "pupils.npy"],
    "intensity": ["intensity_90fps.npy", "intensity.npy"],
    "gaze": ["gaze_90fps.npy", "gaze.npy"],

    # LBP-TOP / micro-expression
    # Not included in default now because it is not synchronized like _90fps streams.
    "lbptop": ["lbptop_90fps.npy", "lbptop.npy"],

    # Physiology
    "ecg": ["ecg_90fps.npy", "ecg.npy"],
    "eda": ["eda_90fps.npy", "eda.npy"],
    "rr": ["rr_90fps.npy", "rr.npy"],

    # Optional later
    "imu_right": ["imu_right_90fps.npy", "imu_right.npy"],
    "ppg_ear": ["ppg_ear_90fps.npy", "ppg_ear.npy"],
    "ppg_nose": ["ppg_nose_90fps.npy", "ppg_nose.npy"],
}


# ---------------------------------------------------------------------
# NumPy pickle compatibility
# ---------------------------------------------------------------------

def install_numpy_pickle_compat():
    """
    Fixes:
      ModuleNotFoundError: No module named 'numpy._core'

    when task_times.npy was saved with newer NumPy but loaded in older env.
    """
    try:
        import numpy as _np

        sys.modules.setdefault("numpy._core", _np.core)
        sys.modules.setdefault("numpy._core.multiarray", _np.core.multiarray)
        sys.modules.setdefault("numpy._core.numeric", _np.core.numeric)

        try:
            sys.modules.setdefault(
                "numpy._core._multiarray_umath",
                _np.core._multiarray_umath,
            )
        except Exception:
            pass
    except Exception:
        pass


def load_task_times():
    install_numpy_pickle_compat()

    p = DATA_ROOT / "task_times.npy"
    if not p.exists():
        raise FileNotFoundError(f"Missing task_times.npy: {p}")

    x = np.load(p, allow_pickle=True)

    try:
        obj = x.item()
    except Exception:
        obj = x

    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict from task_times.npy, got {type(obj)}")

    return obj


# ---------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------

def load_array(subject_dir: Path, modality: str):
    candidates = MODALITY_FILES[modality]

    for name in candidates:
        p = subject_dir / name
        if p.exists():
            x = np.load(p, allow_pickle=False)
            return p, x

    return None, None


def as_2d(x):
    """
    Convert array into shape (T, C).
    """
    x = np.asarray(x)

    if x.ndim == 0:
        x = x.reshape(1, 1)
    elif x.ndim == 1:
        x = x.reshape(-1, 1)
    else:
        x = x.reshape(x.shape[0], -1)

    return x.astype(np.float32)


def finite_clean(x):
    x = np.asarray(x, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def stats_features(seg):
    """
    seg: (T, C)

    Returns:
      mean, std, min, max, median, q25, q75,
      mean absolute diff, std diff
    """
    seg = as_2d(seg)
    seg = finite_clean(seg)

    if seg.shape[0] == 0:
        raise ValueError("Empty segment")

    feats = []

    feats.append(np.mean(seg, axis=0))
    feats.append(np.std(seg, axis=0))
    feats.append(np.min(seg, axis=0))
    feats.append(np.max(seg, axis=0))
    feats.append(np.median(seg, axis=0))
    feats.append(np.percentile(seg, 25, axis=0))
    feats.append(np.percentile(seg, 75, axis=0))

    if seg.shape[0] >= 2:
        diff = np.diff(seg, axis=0)
        feats.append(np.mean(np.abs(diff), axis=0))
        feats.append(np.std(diff, axis=0))
    else:
        feats.append(np.zeros(seg.shape[1], dtype=np.float32))
        feats.append(np.zeros(seg.shape[1], dtype=np.float32))

    out = np.concatenate([np.ravel(f) for f in feats]).astype(np.float32)
    return finite_clean(out)


def remap_interval_to_array(start, end, session_start, session_end, n):
    """
    Maps global task_times interval to available synchronized array length.

    Used especially for Session B, where task_times end indices are larger
    than *_90fps array length.
    """
    denom = float(session_end - session_start)

    if denom <= 0:
        return None, None

    rel_start = (start - session_start) / denom
    rel_end = (end - session_start) / denom

    rel_start = max(0.0, min(1.0, rel_start))
    rel_end = max(0.0, min(1.0, rel_end))

    new_start = int(round(rel_start * n))
    new_end = int(round(rel_end * n))

    new_start = max(0, min(n - 1, new_start))
    new_end = max(new_start + 1, min(n, new_end))

    return new_start, new_end


def extract_interval_feature(
    x,
    start,
    end,
    interval_index=None,
    n_intervals=None,
    session_start=None,
    session_end=None,
):
    """
    Handles:

    1. Direct frame-aligned stream:
       len(x) >= end
       Use x[start:end].

    2. Session-relative remapping:
       Used when task_times frame indices exceed synchronized stream length.

    3. Task-level feature matrix:
       len(x) == n_intervals
       Use row interval_index.
    """
    x = np.asarray(x)
    n = x.shape[0]

    # Case 1: direct frame slicing works.
    if n >= end:
        seg = x[start:end]
        return stats_features(seg)

    # Case 2: remap through session boundary.
    if session_start is not None and session_end is not None:
        new_start, new_end = remap_interval_to_array(
            start=start,
            end=end,
            session_start=session_start,
            session_end=session_end,
            n=n,
        )

        if new_start is not None and new_end is not None and new_end > new_start:
            seg = x[new_start:new_end]
            return stats_features(seg)

    # Case 3: task-level rows.
    if (
        interval_index is not None
        and n_intervals is not None
        and x.ndim >= 2
        and x.shape[0] == n_intervals
    ):
        row = x[interval_index]
        row = np.asarray(row).reshape(-1).astype(np.float32)
        return finite_clean(row)

    return None


# ---------------------------------------------------------------------
# Intervals
# ---------------------------------------------------------------------

def session_a_intervals(subject_times):
    """
    Session A = video_<Emotion> tasks.
    """
    rows = []

    for key, value in subject_times.items():
        if not key.startswith("video_"):
            continue

        emotion = key.replace("video_", "")
        if emotion not in EMOTION_MAP:
            continue

        start, end = value
        rows.append((key, emotion, int(start), int(end)))

    rows.sort(key=lambda r: r[2])
    return rows


def session_b_intervals(subject_times):
    """
    Session B = interactive affective tasks.
    """
    rows = []

    for task, emotion in SESSION_B_TASK_TO_EMOTION.items():
        if task not in subject_times:
            continue

        start, end = subject_times[task]
        rows.append((task, emotion, int(start), int(end)))

    rows.sort(key=lambda r: r[2])
    return rows


# ---------------------------------------------------------------------
# Build cache
# ---------------------------------------------------------------------

def write_report(outdir, metadata=None, skipped=None):
    outdir.mkdir(parents=True, exist_ok=True)

    if metadata is not None:
        (outdir / "cache_metadata.json").write_text(json.dumps(metadata, indent=2))

    if skipped is not None:
        (outdir / "cache_build_skipped.json").write_text(json.dumps(skipped, indent=2))


def build_cache(session: str, modalities):
    task_times = load_task_times()

    subjects = []
    labels = []
    interval_names = []
    modality_chunks = {m: [] for m in modalities}

    skipped = []
    used_subjects = []

    outdir = CACHE_ROOT / f"session_{session}"
    outdir.mkdir(parents=True, exist_ok=True)

    for subject in sorted(task_times.keys()):
        subject_dir = DATA_ROOT / subject

        if not subject_dir.exists():
            skipped.append(
                {
                    "subject": subject,
                    "reason": "subject_dir_missing",
                    "path": str(subject_dir),
                }
            )
            continue

        subject_times = task_times[subject]

        if session == "A":
            intervals = session_a_intervals(subject_times)
        else:
            intervals = session_b_intervals(subject_times)

        session_key = f"session_{session}"

        if session_key not in subject_times:
            skipped.append(
                {
                    "subject": subject,
                    "reason": "missing_session_boundary",
                    "session_key": session_key,
                }
            )
            continue

        session_start, session_end = subject_times[session_key]
        session_start = int(session_start)
        session_end = int(session_end)

        if not intervals:
            skipped.append(
                {
                    "subject": subject,
                    "reason": f"no_session_{session}_intervals",
                }
            )
            continue

        arrays = {}
        paths = {}

        missing = False

        for m in modalities:
            p, x = load_array(subject_dir, m)
            if x is None:
                skipped.append(
                    {
                        "subject": subject,
                        "reason": "missing_modality",
                        "modality": m,
                    }
                )
                missing = True
                break

            arrays[m] = x
            paths[m] = str(p)

        if missing:
            continue

        subject_rows = {m: [] for m in modalities}
        subject_labels = []
        subject_interval_names = []

        n_intervals = len(intervals)
        ok = True

        for interval_index, (interval_name, emotion, start, end) in enumerate(intervals):
            if end <= start:
                skipped.append(
                    {
                        "subject": subject,
                        "interval": interval_name,
                        "reason": "bad_interval",
                        "start": start,
                        "end": end,
                    }
                )
                ok = False
                break

            for m in modalities:
                feat = extract_interval_feature(
                    arrays[m],
                    start,
                    end,
                    interval_index=interval_index,
                    n_intervals=n_intervals,
                    session_start=session_start,
                    session_end=session_end,
                )

                if feat is None:
                    skipped.append(
                        {
                            "subject": subject,
                            "interval": interval_name,
                            "modality": m,
                            "reason": "feature_extraction_failed",
                            "array_shape": list(np.asarray(arrays[m]).shape),
                            "start": start,
                            "end": end,
                            "session_start": session_start,
                            "session_end": session_end,
                            "path": paths[m],
                        }
                    )
                    ok = False
                    break

                subject_rows[m].append(feat)

            if not ok:
                break

            subject_labels.append(EMOTION_MAP[emotion])
            subject_interval_names.append(interval_name)

        if not ok:
            continue

        for m in modalities:
            try:
                subject_rows[m] = np.stack(subject_rows[m], axis=0).astype(np.float32)
            except Exception as e:
                skipped.append(
                    {
                        "subject": subject,
                        "modality": m,
                        "reason": "stack_failed",
                        "error": repr(e),
                    }
                )
                ok = False
                break

        if not ok:
            continue

        for m in modalities:
            modality_chunks[m].append(subject_rows[m])

        labels.extend(subject_labels)
        subjects.extend([subject] * len(subject_labels))
        interval_names.extend(subject_interval_names)
        used_subjects.append(subject)

    if not labels:
        metadata = {
            "session": session,
            "data_root": str(DATA_ROOT),
            "modalities": modalities,
            "n_samples": 0,
            "n_subjects": 0,
            "subjects": [],
            "class_counts": {},
            "modality_dims": {},
            "used_subjects": [],
            "skipped_count": len(skipped),
            "error": "No samples built.",
        }
        write_report(outdir, metadata=metadata, skipped=skipped)
        raise RuntimeError(
            f"No samples built for session {session}. "
            f"See {outdir / 'cache_build_skipped.json'}"
        )

    payload = {
        "subjects": np.asarray(subjects),
        "y": np.asarray(labels, dtype=np.int64),
        "interval_names": np.asarray(interval_names),
        "class_names": np.asarray(
            [INV_EMOTION_MAP[i] for i in range(len(INV_EMOTION_MAP))]
        ),
    }

    modality_dims = {}

    for m in modalities:
        try:
            X = np.concatenate(modality_chunks[m], axis=0).astype(np.float32)
        except Exception as e:
            raise RuntimeError(f"Failed concatenating modality {m}: {e}")

        payload[f"X__{m}"] = X
        modality_dims[m] = int(X.shape[1])

    out = outdir / "aligned_samples.npz"
    np.savez_compressed(out, **payload)

    y_arr = np.asarray(labels, dtype=np.int64)

    metadata = {
        "session": session,
        "data_root": str(DATA_ROOT),
        "modalities": modalities,
        "n_samples": int(len(labels)),
        "n_subjects": int(len(set(subjects))),
        "subjects": sorted(set(subjects)),
        "class_counts": {
            INV_EMOTION_MAP[i]: int(np.sum(y_arr == i))
            for i in sorted(INV_EMOTION_MAP)
        },
        "modality_dims": modality_dims,
        "used_subjects": used_subjects,
        "skipped_count": len(skipped),
        "note": (
            "Rows are task/video intervals. Features are interval-level "
            "statistics over synchronized raw streams. If task_times frame "
            "indices exceed stream length, intervals are remapped relative "
            "to session_A/session_B boundaries."
        ),
    }

    write_report(outdir, metadata=metadata, skipped=skipped)

    print(f"\nSaved: {out}")
    print(json.dumps(metadata, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", choices=["A", "B"], required=True)
    ap.add_argument(
        "--modalities",
        nargs="+",
        default=[
            "pupils",
            "intensity",
            "gaze",
            "ecg",
            "eda",
            "rr",
        ],
        help=(
            "Modalities to include in the cache. "
            "Default excludes lbptop because it is not always 90fps aligned."
        ),
    )

    args = ap.parse_args()

    unknown = [m for m in args.modalities if m not in MODALITY_FILES]
    if unknown:
        raise ValueError(f"Unknown modalities: {unknown}")

    build_cache(args.session, args.modalities)


if __name__ == "__main__":
    main()