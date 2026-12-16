#!/usr/bin/env python3
"""
Cache webcam face-crop windows for ONE subject first.
Use this for sanity check: cache -> download a few .npy/.png -> plot and verify faces.

Expected input structure, flexible:
  ADA_ROOT/subject_005/emotion_only/video_Amused/webcam.mp4
  BBOX_ROOT/subject_005/video_Amused/webcam_face_bboxes.json
or bbox json can also be inside the video emotion folder.

Output:
  OUT_ROOT/subject_005/video_Amused/win_0000_0p00_4p00.npy   # shape (3,T,H,W), RGB uint8
  OUT_ROOT/subject_005/video_Amused/win_0000_0p00_4p00.json
  OUT_ROOT/subject_005/_preview/video_Amused_win_0000.png
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm


EMOTION_PREFIX = "video_"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ada_root", required=True, type=Path,
                   help="Root with prepared_emotion_only_with_metadata_all_subjects")
    p.add_argument("--bbox_root", required=True, type=Path,
                   help="Root with webcam_face_bboxes_all_subjects")
    p.add_argument("--out_root", required=True, type=Path,
                   help="Where cached face windows will be written")
    p.add_argument("--subject", required=True, type=str, help="Subject id, e.g. 005 or subject_005")
    p.add_argument("--stream", default="webcam.mp4")
    p.add_argument("--bbox_file", default="webcam_face_bboxes.json")
    p.add_argument("--clip_len", default=16, type=int)
    p.add_argument("--frame_size", default=112, type=int)
    p.add_argument("--window_sec", default=4.0, type=float)
    p.add_argument("--stride_sec", default=2.0, type=float)
    p.add_argument("--pad", default=0.35, type=float, help="Face bbox padding ratio")
    p.add_argument("--min_bbox_frac", default=0.50, type=float,
                   help="Minimum fraction of sampled frames that must have a valid bbox")
    p.add_argument("--max_windows_per_emotion", default=-1, type=int,
                   help="Debug limit. -1 means all windows")
    p.add_argument("--save_preview", action="store_true")
    p.add_argument("--preview_per_emotion", default=4, type=int)
    return p.parse_args()


def norm_subject(s: str) -> str:
    return s if s.startswith("subject_") else f"subject_{s.zfill(3)}"


def find_subject_dir(root: Path, subject: str) -> Path:
    subject = norm_subject(subject)
    direct = root / subject
    if direct.exists():
        return direct
    # fallback: search one level
    hits = sorted(root.glob(subject))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Subject folder not found: {root}/{subject}")


def emotion_dirs(subject_dir: Path) -> List[Path]:
    candidates = []
    for base in [subject_dir / "emotion_only", subject_dir]:
        if base.exists():
            candidates.extend([p for p in base.iterdir() if p.is_dir() and p.name.startswith(EMOTION_PREFIX)])
    return sorted(set(candidates), key=lambda x: x.name)


def find_bbox_json(bbox_root: Path, subject: str, emotion_name: str, bbox_file: str, video_dir: Path) -> Optional[Path]:
    subject = norm_subject(subject)
    candidates = [
        bbox_root / subject / emotion_name / bbox_file,
        bbox_root / subject / "emotion_only" / emotion_name / bbox_file,
        bbox_root / subject / emotion_name.replace("video_", "") / bbox_file,
        video_dir / bbox_file,
    ]
    for c in candidates:
        if c.exists():
            return c
    # fallback search, still limited to subject folder
    subj_bbox = bbox_root / subject
    if subj_bbox.exists():
        hits = list(subj_bbox.rglob(bbox_file))
        hits = [h for h in hits if emotion_name in str(h)]
        if hits:
            return sorted(hits)[0]
    return None


def load_bbox_map(path: Optional[Path]) -> Dict[int, Tuple[float, float, float, float]]:
    """Return frame_idx -> (x1,y1,x2,y2). Handles common JSON formats."""
    if path is None or not path.exists():
        return {}
    with open(path, "r") as f:
        data = json.load(f)

    items = None
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ["frames", "bboxes", "detections", "data", "results"]:
            if key in data and isinstance(data[key], list):
                items = data[key]
                break
        if items is None:
            # dict keyed by frame number
            out = {}
            for k, v in data.items():
                try:
                    frame_idx = int(float(str(k).replace("frame_", "")))
                except Exception:
                    continue
                box = extract_box(v)
                if box is not None:
                    out[frame_idx] = box
            return out
    else:
        return {}

    out = {}
    for row in items or []:
        if not isinstance(row, dict):
            continue
        frame_idx = None
        for fk in ["frame_idx", "frame", "frame_id", "index", "idx"]:
            if fk in row:
                try:
                    frame_idx = int(float(row[fk]))
                except Exception:
                    pass
                break
        if frame_idx is None:
            continue
        box = extract_box(row)
        if box is not None:
            out[frame_idx] = box
    return out


def extract_box(obj: Any) -> Optional[Tuple[float, float, float, float]]:
    if obj is None:
        return None
    if isinstance(obj, dict):
        # Direct xyxy keys
        if all(k in obj for k in ["x1", "y1", "x2", "y2"]):
            return float(obj["x1"]), float(obj["y1"]), float(obj["x2"]), float(obj["y2"])
        # xywh keys
        if all(k in obj for k in ["x", "y", "w", "h"]):
            x, y, w, h = float(obj["x"]), float(obj["y"]), float(obj["w"]), float(obj["h"])
            return x, y, x + w, y + h
        # nested bbox/box/face_bbox
        for key in ["bbox", "box", "face_bbox", "face_box"]:
            if key in obj:
                return extract_box(obj[key])
        # list under detections: choose highest score / first
        for key in ["detections", "faces"]:
            if key in obj and isinstance(obj[key], list) and obj[key]:
                best = sorted(obj[key], key=lambda d: d.get("score", d.get("conf", 0)) if isinstance(d, dict) else 0, reverse=True)[0]
                return extract_box(best)
    if isinstance(obj, (list, tuple)) and len(obj) >= 4:
        x1, y1, a, b = map(float, obj[:4])
        # If a,b look like width,height, convert to x2,y2. Otherwise keep xyxy.
        if a > x1 and b > y1:
            return x1, y1, a, b
        return x1, y1, x1 + a, y1 + b
    return None


def nearest_box(bbox_map: Dict[int, Tuple[float, float, float, float]], frame_idx: int, max_dist: int = 5):
    if frame_idx in bbox_map:
        return bbox_map[frame_idx]
    for d in range(1, max_dist + 1):
        if frame_idx - d in bbox_map:
            return bbox_map[frame_idx - d]
        if frame_idx + d in bbox_map:
            return bbox_map[frame_idx + d]
    return None


def crop_resize(frame_bgr: np.ndarray, box, size: int, pad: float) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if box is None:
        # center square fallback
        side = min(h, w)
        x1 = (w - side) // 2
        y1 = (h - side) // 2
        x2 = x1 + side
        y2 = y1 + side
    else:
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        side = max(bw, bh) * (1.0 + pad)
        x1, y1 = cx - side / 2, cy - side / 2
        x2, y2 = cx + side / 2, cy + side / 2
        x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
        x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
        if x2 <= x1 or y2 <= y1:
            side = min(h, w)
            x1 = (w - side) // 2
            y1 = (h - side) // 2
            x2 = x1 + side
            y2 = y1 + side
    crop = frame_bgr[y1:y2, x1:x2]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return crop_rgb


def read_window(cap: cv2.VideoCapture, frame_indices: np.ndarray, bbox_map: Dict[int, Tuple], size: int, pad: float):
    frames = []
    used = 0
    for fi in frame_indices:
        fi = int(fi)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        box = nearest_box(bbox_map, fi)
        if box is not None:
            used += 1
        frames.append(crop_resize(frame, box, size, pad))
    if len(frames) == 0:
        return None, 0.0
    # pad by repeating last frame if video read is short
    while len(frames) < len(frame_indices):
        frames.append(frames[-1].copy())
    arr = np.stack(frames, axis=0)  # T,H,W,C RGB
    arr = arr.transpose(3, 0, 1, 2).astype(np.uint8)  # C,T,H,W
    return arr, used / max(1, len(frame_indices))


def save_preview_png(arr_cthw: np.ndarray, out_png: Path):
    out_png.parent.mkdir(parents=True, exist_ok=True)
    arr = arr_cthw.transpose(1, 2, 3, 0)  # T,H,W,C
    T, H, W, C = arr.shape
    cols = min(8, T)
    rows = int(np.ceil(T / cols))
    canvas = np.zeros((rows * H, cols * W, C), dtype=np.uint8)
    for i in range(T):
        r, c = divmod(i, cols)
        canvas[r*H:(r+1)*H, c*W:(c+1)*W] = arr[i]
    cv2.imwrite(str(out_png), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def process_subject(args):
    subject = norm_subject(args.subject)
    subj_dir = find_subject_dir(args.ada_root, subject)
    edirs = emotion_dirs(subj_dir)
    if not edirs:
        raise RuntimeError(f"No video_* emotion folders found under {subj_dir}")

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary = []

    for edir in tqdm(edirs, desc=f"{subject} emotions"):
        emotion_name = edir.name
        emotion = emotion_name.replace(EMOTION_PREFIX, "")
        video_path = edir / args.stream
        if not video_path.exists():
            print(f"[SKIP] Missing video: {video_path}")
            continue

        bbox_path = find_bbox_json(args.bbox_root, subject, emotion_name, args.bbox_file, edir)
        bbox_map = load_bbox_map(bbox_path)

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if nframes <= 0:
            print(f"[SKIP] Cannot read frames: {video_path}")
            cap.release()
            continue

        win_frames = max(1, int(round(args.window_sec * fps)))
        stride_frames = max(1, int(round(args.stride_sec * fps)))
        starts = list(range(0, max(1, nframes - win_frames + 1), stride_frames))
        if args.max_windows_per_emotion > 0:
            starts = starts[:args.max_windows_per_emotion]

        out_dir = args.out_root / subject / emotion_name
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = 0
        skipped_low_bbox = 0

        for wi, st in enumerate(tqdm(starts, desc=emotion_name, leave=False)):
            en = min(nframes - 1, st + win_frames - 1)
            frame_indices = np.linspace(st, en, args.clip_len).round().astype(int)
            arr, bbox_frac = read_window(cap, frame_indices, bbox_map, args.frame_size, args.pad)
            if arr is None:
                continue
            if bbox_frac < args.min_bbox_frac:
                skipped_low_bbox += 1
                continue

            t0 = st / fps
            t1 = (st + win_frames) / fps
            stem = f"win_{wi:04d}_{t0:.2f}_{t1:.2f}".replace(".", "p")
            npy_path = out_dir / f"{stem}.npy"
            meta_path = out_dir / f"{stem}.json"
            np.save(npy_path, arr)
            with open(meta_path, "w") as f:
                json.dump({
                    "subject": subject,
                    "emotion": emotion,
                    "label_name": emotion,
                    "video_path": str(video_path),
                    "bbox_path": str(bbox_path) if bbox_path else None,
                    "window_index": wi,
                    "start_frame": int(st),
                    "end_frame": int(st + win_frames - 1),
                    "start_sec": float(t0),
                    "end_sec": float(t1),
                    "fps": float(fps),
                    "clip_len": int(args.clip_len),
                    "frame_size": int(args.frame_size),
                    "array_shape": list(arr.shape),
                    "bbox_fraction": float(bbox_frac),
                }, f, indent=2)

            if args.save_preview and saved < args.preview_per_emotion:
                save_preview_png(arr, args.out_root / subject / "_preview" / f"{emotion_name}_{stem}.png")
            saved += 1

        cap.release()
        summary.append({
            "subject": subject,
            "emotion": emotion,
            "video": str(video_path),
            "bbox_json": str(bbox_path) if bbox_path else None,
            "num_video_frames": nframes,
            "fps": fps,
            "saved_windows": saved,
            "skipped_low_bbox": skipped_low_bbox,
        })

    with open(args.out_root / subject / "cache_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    total = sum(x["saved_windows"] for x in summary)
    print(f"\nDone: {subject}. Saved {total} windows to {args.out_root / subject}")
    print(f"Summary: {args.out_root / subject / 'cache_summary.json'}")


if __name__ == "__main__":
    process_subject(parse_args())
