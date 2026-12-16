#!/usr/bin/env python3
"""
01_cache_one_subject_faces.py

Cache temporally aligned webcam FACE-CROP windows for one subject.

Input (default):
  ADA_ROOT/subject_005/emotion_only/video_Amused/webcam.mp4
  BBOX_ROOT/subject_005/video_Amused/webcam_face_bboxes.json

The bbox JSON parser is deliberately flexible. It supports:
  - {"0": [x1,y1,x2,y2], "1": ...}
  - {"frames": {"0": ...}}
  - [{"frame_idx": 0, "bbox": [...]}, ...]
  - per-frame dicts with bbox / box / boxes / detections / faces
  - boxes encoded as x1,y1,x2,y2 or x,y,w,h dictionaries

Output:
  OUT_ROOT/subject_005/video_Amused/win_0000_0p00_4p00.npy
  shape: (3, T, H, W), RGB uint8

Important:
  1) Bboxes are applied in ORIGINAL webcam coordinates.
  2) Crop first, resize second.
  3) There is NO fallback to the whole webcam frame.
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm


DEFAULT_ADA_ROOT = Path(
    "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
    "experiment1_codes/data/backup_data/prepared_emotion_only_with_metadata_all_subjects"
)

DEFAULT_BBOX_ROOT = Path(
    "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
    "experiment1_codes/data/backup_data/webcam_face_bboxes_all_subjects"
)
DEFAULT_OUT_ROOT = Path(
    "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
    "experiment1_codes/exp2_webcam_i3d/cached_face_windows"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--subject", type=str, default="005")
    p.add_argument("--ada-root", type=Path, default=DEFAULT_ADA_ROOT)
    p.add_argument("--bbox-root", type=Path, default=DEFAULT_BBOX_ROOT)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)

    p.add_argument("--window-sec", type=float, default=4.0)
    p.add_argument("--stride-sec", type=float, default=2.0)
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--size", type=int, default=112)

    p.add_argument("--bbox-pad", type=float, default=0.0,
                   help="Additional padding around bbox. Use 0 because JSON boxes are already expanded.")
    p.add_argument("--nearest-bbox-tol", type=int, default=3,
                   help="Nearest valid bbox allowed within +/- this many frames.")
    p.add_argument("--min-valid-ratio", type=float, default=0.75,
                   help="Minimum fraction of sampled frames that must have valid crops.")
    p.add_argument("--min-box-side", type=int, default=8)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def normalize_subject_id(subject: str) -> str:
    s = str(subject).strip()
    if s.startswith("subject_"):
        s = s.split("subject_", 1)[1]
    return s.zfill(3)


def _numeric(v: Any) -> Optional[float]:
    try:
        x = float(v)
        if math.isfinite(x):
            return x
    except Exception:
        pass
    return None


def _box_from_dict(d: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    # x1,y1,x2,y2 families
    keysets = [
        ("x1", "y1", "x2", "y2"),
        ("xmin", "ymin", "xmax", "ymax"),
        ("left", "top", "right", "bottom"),
    ]
    for ks in keysets:
        if all(k in d for k in ks):
            vals = [_numeric(d[k]) for k in ks]
            if all(v is not None for v in vals):
                return tuple(vals)  # type: ignore

    # x,y,w,h families
    keysets_wh = [
        ("x", "y", "w", "h"),
        ("x", "y", "width", "height"),
        ("left", "top", "width", "height"),
    ]
    for ks in keysets_wh:
        if all(k in d for k in ks):
            vals = [_numeric(d[k]) for k in ks]
            if all(v is not None for v in vals):
                x, y, w, h = vals
                return (x, y, x + w, y + h)  # type: ignore

    # recurse into common bbox containers
    for k in ("bbox", "box", "rect", "face_bbox", "bounding_box"):
        if k in d:
            b = extract_one_box(d[k])
            if b is not None:
                return b
    return None


def _box_area(b: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = b
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def extract_one_box(obj: Any) -> Optional[Tuple[float, float, float, float]]:
    """Extract one face box. If multiple detections exist, use largest box."""
    if obj is None:
        return None

    if isinstance(obj, dict):
        direct = _box_from_dict(obj)
        if direct is not None:
            return direct

        candidates = []
        for k in ("boxes", "bboxes", "detections", "faces", "predictions"):
            if k in obj:
                val = obj[k]
                if isinstance(val, dict):
                    val = list(val.values())
                if isinstance(val, list):
                    for item in val:
                        b = extract_one_box(item)
                        if b is not None:
                            candidates.append(b)
        if candidates:
            return max(candidates, key=_box_area)
        return None

    if isinstance(obj, (list, tuple)):
        # flat numeric [x1,y1,x2,y2]
        if len(obj) >= 4 and all(_numeric(x) is not None for x in obj[:4]):
            a, b, c, d = map(float, obj[:4])
            return (a, b, c, d)

        # list of detection objects
        candidates = []
        for item in obj:
            bb = extract_one_box(item)
            if bb is not None:
                candidates.append(bb)
        if candidates:
            return max(candidates, key=_box_area)

    return None


def _frame_idx_from_record(d: Dict[str, Any]) -> Optional[int]:
    for k in ("frame_idx", "frame_index", "frame", "frame_id", "index", "idx"):
        if k in d:
            try:
                return int(d[k])
            except Exception:
                pass
    return None


def parse_bbox_json(path: Path) -> Dict[int, Tuple[float, float, float, float]]:
    with path.open("r") as f:
        data = json.load(f)

    # Unwrap common top-level containers.
    for k in ("frames", "frame_bboxes", "bboxes_by_frame", "annotations"):
        if isinstance(data, dict) and k in data:
            data = data[k]
            break

    out: Dict[int, Tuple[float, float, float, float]] = {}

    if isinstance(data, dict):
        for k, v in data.items():
            # Numeric keys, or names containing a frame number.
            idx = None
            try:
                idx = int(k)
            except Exception:
                m = re.search(r"(\d+)", str(k))
                if m:
                    idx = int(m.group(1))
            if idx is None and isinstance(v, dict):
                idx = _frame_idx_from_record(v)

            if idx is not None:
                b = extract_one_box(v)
                if b is not None:
                    out[idx] = b

    elif isinstance(data, list):
        for i, rec in enumerate(data):
            idx = _frame_idx_from_record(rec) if isinstance(rec, dict) else None
            if idx is None:
                idx = i
            b = extract_one_box(rec)
            if b is not None:
                out[int(idx)] = b

    if not out:
        raise ValueError(
            f"No frame-indexed bounding boxes could be parsed from: {path}\n"
            "Inspect the JSON structure before proceeding."
        )
    return out


def resolve_bbox_json(bbox_root: Path, subject_dir_name: str, emotion_dir_name: str) -> Optional[Path]:
    candidates = [
        bbox_root / subject_dir_name / emotion_dir_name / "webcam_face_bboxes.json",
        bbox_root / subject_dir_name / emotion_dir_name / "webcam_bboxes.json",
        bbox_root / subject_dir_name / emotion_dir_name / "face_bboxes.json",
    ]
    for p in candidates:
        if p.exists():
            return p

    # Flexible recursive fallback only inside this subject.
    subject_root = bbox_root / subject_dir_name
    if subject_root.exists():
        matches = list(subject_root.glob(f"**/{emotion_dir_name}/**/*bbox*.json"))
        matches += list(subject_root.glob(f"**/{emotion_dir_name}*/*bbox*.json"))
        if matches:
            return sorted(set(matches))[0]
    return None


def bbox_at(
    frame_idx: int,
    boxes: Dict[int, Tuple[float, float, float, float]],
    tol: int
) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[int]]:
    if frame_idx in boxes:
        return boxes[frame_idx], frame_idx
    for d in range(1, tol + 1):
        for j in (frame_idx - d, frame_idx + d):
            if j in boxes:
                return boxes[j], j
    return None, None


def sanitize_and_pad_box(
    box: Tuple[float, float, float, float],
    width: int,
    height: int,
    pad: float,
    min_side: int,
) -> Optional[Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = map(float, box)

    # Some JSONs store [x,y,w,h]. We cannot always infer this safely.
    # The parser converts dict xywh explicitly. Flat arrays are treated as xyxy.
    if x2 <= x1 or y2 <= y1:
        return None

    bw, bh = x2 - x1, y2 - y1
    x1 -= pad * bw
    x2 += pad * bw
    y1 -= pad * bh
    y2 += pad * bh

    x1 = int(max(0, math.floor(x1)))
    y1 = int(max(0, math.floor(y1)))
    x2 = int(min(width, math.ceil(x2)))
    y2 = int(min(height, math.ceil(y2)))

    if (x2 - x1) < min_side or (y2 - y1) < min_side:
        return None
    return x1, y1, x2, y2


def read_frame(cap: cv2.VideoCapture, frame_idx: int) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def safe_time_token(x: float) -> str:
    return f"{x:.2f}".replace(".", "p")


def cache_subject(args: argparse.Namespace) -> Dict[str, Any]:
    sid = normalize_subject_id(args.subject)
    subject_name = f"subject_{sid}"
    subject_root = args.ada_root / subject_name
    emotion_root = subject_root / "emotion_only"

    if not emotion_root.exists():
        raise FileNotFoundError(f"Missing emotion root: {emotion_root}")

    out_subject = args.out_root / subject_name
    out_subject.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "subject": subject_name,
        "settings": {
            "window_sec": args.window_sec,
            "stride_sec": args.stride_sec,
            "num_frames": args.num_frames,
            "size": args.size,
            "bbox_pad": args.bbox_pad,
            "nearest_bbox_tol": args.nearest_bbox_tol,
            "min_valid_ratio": args.min_valid_ratio,
        },
        "emotions": {},
        "total_windows_saved": 0,
        "total_windows_skipped": 0,
    }

    emotion_dirs = sorted([p for p in emotion_root.iterdir() if p.is_dir() and p.name.startswith("video_")])
    print(f"Subject: {subject_name}")
    print(f"Emotion folders found: {len(emotion_dirs)}")

    for emo_dir in emotion_dirs:
        video_path = emo_dir / "webcam.mp4"
        if not video_path.exists():
            print(f"[SKIP] Missing webcam: {video_path}")
            summary["emotions"][emo_dir.name] = {"status": "missing_webcam"}
            continue

        bbox_path = resolve_bbox_json(args.bbox_root, subject_name, emo_dir.name)
        if bbox_path is None:
            print(f"[SKIP] Missing bbox JSON for {subject_name}/{emo_dir.name}")
            summary["emotions"][emo_dir.name] = {"status": "missing_bbox_json"}
            continue

        try:
            boxes = parse_bbox_json(bbox_path)
        except Exception as e:
            print(f"[SKIP] Bbox parse failed: {bbox_path} :: {e}")
            summary["emotions"][emo_dir.name] = {"status": "bbox_parse_failed", "error": str(e)}
            continue

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[SKIP] Cannot open video: {video_path}")
            summary["emotions"][emo_dir.name] = {"status": "video_open_failed"}
            continue

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = nframes / fps if fps > 0 else 0.0

        if fps <= 0 or nframes <= 0 or duration < args.window_sec:
            cap.release()
            summary["emotions"][emo_dir.name] = {
                "status": "too_short_or_bad_video", "fps": fps, "nframes": nframes
            }
            continue

        starts = np.arange(
            0.0,
            max(0.0, duration - args.window_sec) + 1e-8,
            args.stride_sec,
            dtype=np.float64,
        )

        out_emo = out_subject / emo_dir.name
        out_emo.mkdir(parents=True, exist_ok=True)

        emo_summary = {
            "status": "ok",
            "video": str(video_path),
            "bbox_json": str(bbox_path),
            "fps": fps,
            "nframes": nframes,
            "duration_sec": duration,
            "bbox_frames_parsed": len(boxes),
            "windows_attempted": int(len(starts)),
            "windows_saved": 0,
            "windows_skipped": 0,
            "frames_requested": 0,
            "frames_exact_bbox": 0,
            "frames_nearest_bbox": 0,
            "frames_missing_bbox": 0,
            "frames_bad_crop": 0,
        }

        for wi, start_sec in enumerate(tqdm(starts, desc=emo_dir.name, leave=False)):
            end_sec = float(start_sec + args.window_sec)
            out_name = (
                f"win_{wi:04d}_{safe_time_token(float(start_sec))}_"
                f"{safe_time_token(end_sec)}.npy"
            )
            out_path = out_emo / out_name

            if out_path.exists() and not args.overwrite:
                emo_summary["windows_saved"] += 1
                continue

            # Uniform temporal sampling over [start, end), mapped to ORIGINAL frame indices.
            sample_times = np.linspace(
                start_sec,
                end_sec,
                args.num_frames,
                endpoint=False,
                dtype=np.float64,
            )
            sample_idx = np.floor(sample_times * fps).astype(np.int64)
            sample_idx = np.clip(sample_idx, 0, nframes - 1)

            crops: List[Optional[np.ndarray]] = []
            valid = 0

            for frame_idx in sample_idx.tolist():
                emo_summary["frames_requested"] += 1
                box, used_idx = bbox_at(int(frame_idx), boxes, args.nearest_bbox_tol)
                if box is None:
                    emo_summary["frames_missing_bbox"] += 1
                    crops.append(None)
                    continue

                if used_idx == frame_idx:
                    emo_summary["frames_exact_bbox"] += 1
                else:
                    emo_summary["frames_nearest_bbox"] += 1

                frame = read_frame(cap, int(frame_idx))
                if frame is None:
                    emo_summary["frames_bad_crop"] += 1
                    crops.append(None)
                    continue

                clean = sanitize_and_pad_box(
                    box, width, height, args.bbox_pad, args.min_box_side
                )
                if clean is None:
                    emo_summary["frames_bad_crop"] += 1
                    crops.append(None)
                    continue

                x1, y1, x2, y2 = clean
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    emo_summary["frames_bad_crop"] += 1
                    crops.append(None)
                    continue

                # CROP FIRST, RESIZE SECOND.
                crop = cv2.resize(
                    crop,
                    (args.size, args.size),
                    interpolation=cv2.INTER_AREA if crop.shape[0] > args.size else cv2.INTER_LINEAR,
                )
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crops.append(crop)
                valid += 1

            valid_ratio = valid / float(args.num_frames)
            if valid_ratio < args.min_valid_ratio:
                emo_summary["windows_skipped"] += 1
                continue

            # Fill occasional missing sampled crops only from neighboring VALID crops
            # inside the same temporal window. Never use full frames.
            valid_positions = [i for i, c in enumerate(crops) if c is not None]
            for i, c in enumerate(crops):
                if c is None:
                    nearest_pos = min(valid_positions, key=lambda j: abs(j - i))
                    crops[i] = crops[nearest_pos].copy()  # type: ignore

            arr = np.stack(crops, axis=0)             # T,H,W,C
            arr = np.transpose(arr, (3, 0, 1, 2))    # C,T,H,W
            arr = np.ascontiguousarray(arr, dtype=np.uint8)

            if arr.shape != (3, args.num_frames, args.size, args.size):
                raise RuntimeError(f"Unexpected output shape {arr.shape} for {out_path}")

            np.save(out_path, arr)
            emo_summary["windows_saved"] += 1

        cap.release()
        summary["emotions"][emo_dir.name] = emo_summary
        summary["total_windows_saved"] += emo_summary["windows_saved"]
        summary["total_windows_skipped"] += emo_summary["windows_skipped"]

        print(
            f"{emo_dir.name}: saved={emo_summary['windows_saved']} "
            f"skipped={emo_summary['windows_skipped']} "
            f"bbox_frames={len(boxes)}"
        )

    summary_path = out_subject / "cache_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone: {subject_name}")
    print(f"Saved windows: {summary['total_windows_saved']}")
    print(f"Skipped windows: {summary['total_windows_skipped']}")
    print(f"Summary: {summary_path}")
    return summary


if __name__ == "__main__":
    args = parse_args()
    cache_subject(args)
