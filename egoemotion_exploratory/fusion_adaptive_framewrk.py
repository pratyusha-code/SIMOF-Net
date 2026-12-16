#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cached Window-level Adaptive Reliability-Aware Fusion for egoEMOTION
------------------------------------------------------------
Main task: webcam face video + physiological signals only. POV is excluded.

This version fixes the trial-level sample problem:
  - each emotion trial/video is split into temporal windows
  - each window becomes one training sample
  - validation/test are reported at BOTH window level and trial level
  - trial-level prediction = average probabilities across all windows of that trial
  - optional disk cache for face-window tensors to avoid decoding webcam.mp4 every epoch

Modalities/groups:
  1) Face       : webcam.mp4 face crops using webcam_face_bboxes.json
  2) Cardiac    : ecg, rr, ppg_ear, ppg_nose
  3) Arousal    : eda, pupils
  4) Behavioral : gaze, imu_right

Example:
CUDA_VISIBLE_DEVICES=0,1,2,3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python fusion_adaptive_window_framework.py \
  --ada_root /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects \
  --bbox_root /path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/webcam_face_bboxes_all_subjects \
  --out_dir runs_adaptive_fusion_window_4s \
  --epochs 40 --batch_size 32 --num_workers 4 \
  --window_sec 4 --stride_sec 2 --clip_len 16 --face_cache_root face_window_cache_4s --use_sampler
"""

import os
import cv2
import json
import math
import random
import argparse
import warnings
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# =========================================================
# Arguments
# =========================================================

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ada_root", type=str, required=True,
                        help="Root containing subject_xxx/emotion_only/video_Emotion folders")
    parser.add_argument("--bbox_root", type=str, default=None,
                        help="Root containing webcam face bbox jsons. Optional but recommended.")
    parser.add_argument("--out_dir", type=str, default="runs_adaptive_fusion_window")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Total batch size across all visible GPUs when DataParallel is used")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    # Window-level settings
    parser.add_argument("--window_sec", type=float, default=4.0,
                        help="Temporal window size in seconds. Suggested: 4")
    parser.add_argument("--stride_sec", type=float, default=2.0,
                        help="Window stride in seconds. Suggested: 2")
    parser.add_argument("--clip_len", type=int, default=16,
                        help="Number of webcam face frames sampled from each window")
    parser.add_argument("--frame_size", type=int, default=112)
    parser.add_argument("--sensor_len", type=int, default=128,
                        help="Each sensor window is resampled to this temporal length")
    parser.add_argument("--min_window_sec", type=float, default=1.0,
                        help="Keep the final short window only if it is at least this long")

    # Loss / regularization
    parser.add_argument("--aux_weight", type=float, default=0.10,
                        help="Weight for each unimodal auxiliary CE loss; lower than trial-level version")
    parser.add_argument("--gate_entropy_weight", type=float, default=0.005,
                        help="Small entropy regularizer to avoid immediate gate collapse")
    parser.add_argument("--modality_dropout", type=float, default=0.10,
                        help="Probability of dropping each modality group during training")
    parser.add_argument("--use_sampler", action="store_true",
                        help="Use weighted sampler for class imbalance")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--save_every", type=int, default=1,
                        help="Save last checkpoint every N epochs")
    parser.add_argument("--disable_multi_gpu", action="store_true",
                        help="Disable torch.nn.DataParallel even if multiple CUDA GPUs are visible")
    parser.add_argument("--device_ids", type=str, default=None,
                        help="Comma-separated visible GPU ids for DataParallel, e.g. '0,1,2,3'. Usually leave None and use CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--limit_windows_per_trial_train", type=int, default=0,
                        help="Debug/speed option: randomly keep at most N windows per trial in train. 0 = use all.")

    # Disk cache for face-window tensors
    parser.add_argument("--face_cache_root", type=str, default=None,
                        help="Directory containing/saving cached face-window .npy tensors. If provided, training loads cached tensors when available.")
    parser.add_argument("--build_face_cache", action="store_true",
                        help="Only pre-extract and save face-window tensors to --face_cache_root, then exit.")
    parser.add_argument("--cache_splits", type=str, default="train,val,test",
                        help="Comma-separated splits to cache when --build_face_cache is used. Options: train,val,test,all")
    parser.add_argument("--overwrite_cache", action="store_true",
                        help="Overwrite existing cached face-window .npy files during cache building.")
    parser.add_argument("--require_face_cache", action="store_true",
                        help="During training, raise an error if a cached face window is missing instead of falling back to webcam.mp4 decoding.")
    return parser.parse_args()

# =========================================================
# Reproducibility and labels
# =========================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

EMOTIONS = [
    "Neutral", "Fear", "Amused", "Awe", "Excited",
    "Angry", "Sadness", "Content", "Disgust"
]
LABEL2ID = {e: i for i, e in enumerate(EMOTIONS)}
ID2LABEL = {i: e for e, i in LABEL2ID.items()}

CARDIAC_FILES = ["ecg.npy", "rr.npy", "ppg_ear.npy", "ppg_nose.npy"]
AROUSAL_FILES = ["eda.npy", "pupils.npy"]
BEHAVIOR_FILES = ["gaze.npy", "imu_right.npy"]

# =========================================================
# Utility functions
# =========================================================

def safe_load_json(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def find_subject_dirs(root):
    root = Path(root)
    subject_dirs = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and (p.name.startswith("subject_") or p.name.isdigit()):
            if (p / "emotion_only").exists():
                subject_dirs.append(p)
    return subject_dirs


def get_subject_id(subject_dir: Path):
    name = subject_dir.name
    if name.startswith("subject_"):
        return name.split("subject_")[-1]
    return name


def emotion_from_folder(folder_name):
    if folder_name.startswith("video_"):
        return folder_name.replace("video_", "")
    return folder_name


def get_video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0 or n_frames <= 0:
        return 0.0, 0, 0.0
    duration = n_frames / fps
    return fps, n_frames, duration


def list_trials(ada_root):
    """One row per subject-emotion trial/video."""
    trials = []
    subject_dirs = find_subject_dirs(ada_root)
    for sdir in subject_dirs:
        sid = get_subject_id(sdir)
        emotion_root = sdir / "emotion_only"
        for edir in sorted(emotion_root.iterdir()):
            if not edir.is_dir():
                continue
            emo = emotion_from_folder(edir.name)
            if emo not in LABEL2ID:
                continue
            webcam = edir / "webcam.mp4"
            if not webcam.exists():
                continue
            fps, n_frames, duration = get_video_info(webcam)
            if duration <= 0:
                continue
            trial_id = f"{sid}_{emo}"
            trials.append({
                "trial_id": trial_id,
                "subject": sid,
                "subject_dir": str(sdir),
                "emotion_dir": str(edir),
                "emotion": emo,
                "label": LABEL2ID[emo],
                "webcam": str(webcam),
                "fps": fps,
                "n_frames": n_frames,
                "duration_sec": duration,
            })
    return trials


def split_by_subject(trials, seed=42, train_ratio=0.70, val_ratio=0.15):
    subjects = sorted(list({s["subject"] for s in trials}))
    rng = random.Random(seed)
    rng.shuffle(subjects)
    n = len(subjects)
    n_train = max(1, int(train_ratio * n))
    n_val = max(1, int(val_ratio * n))
    train_sub = set(subjects[:n_train])
    val_sub = set(subjects[n_train:n_train + n_val])
    test_sub = set(subjects[n_train + n_val:])
    train = [s for s in trials if s["subject"] in train_sub]
    val = [s for s in trials if s["subject"] in val_sub]
    test = [s for s in trials if s["subject"] in test_sub]
    return train, val, test, train_sub, val_sub, test_sub


def make_windows_from_trials(trials, window_sec=4.0, stride_sec=2.0, min_window_sec=1.0,
                             train=False, limit_windows_per_trial=0, seed=42):
    """Convert trial rows into window rows.

    A window row still carries trial_id, so we can aggregate window predictions back
    to trial-level metrics without leaking across train/val/test.
    """
    rng = random.Random(seed)
    windows = []
    for t in trials:
        dur = float(t["duration_sec"])
        starts = []
        cur = 0.0
        while cur < dur:
            end = min(cur + window_sec, dur)
            if end - cur >= min_window_sec:
                starts.append(cur)
            cur += stride_sec
            if stride_sec <= 0:
                break
        if len(starts) == 0:
            starts = [0.0]

        if train and limit_windows_per_trial and limit_windows_per_trial > 0 and len(starts) > limit_windows_per_trial:
            starts = sorted(rng.sample(starts, k=limit_windows_per_trial))

        for wi, st in enumerate(starts):
            en = min(st + window_sec, dur)
            w = dict(t)
            w.update({
                "window_index": wi,
                "window_start_sec": float(st),
                "window_end_sec": float(en),
                "window_duration_sec": float(en - st),
                "window_id": f"{t['trial_id']}_w{wi:04d}_{st:.2f}_{en:.2f}",
            })
            windows.append(w)
    return windows


def load_npy_if_exists(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        arr = np.load(path, allow_pickle=True)
        arr = np.asarray(arr)
        return arr
    except Exception:
        return None


def sanitize_sensor_array(arr):
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 0:
        return None
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def temporal_resample(arr, target_len):
    arr = sanitize_sensor_array(arr)
    if arr is None:
        return None
    T, C = arr.shape
    if T == target_len:
        return arr
    if T <= 1:
        return np.repeat(arr[:1], target_len, axis=0)
    old_x = np.linspace(0, 1, T)
    new_x = np.linspace(0, 1, target_len)
    out = np.zeros((target_len, C), dtype=np.float32)
    for c in range(C):
        out[:, c] = np.interp(new_x, old_x, arr[:, c])
    return out


def zscore_per_channel(arr, eps=1e-6):
    arr = np.asarray(arr, dtype=np.float32)
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    return (arr - mean) / (std + eps)


def slice_by_time_fraction(arr, start_sec, end_sec, total_sec):
    """Slice a sensor array using window time relative to the whole trial duration.

    This is robust when exact sensor Hz differs, because prepared emotion-only files
    should cover the same emotion interval as webcam.mp4. We therefore map seconds
    to array indices by fraction of trial duration.
    """
    arr = sanitize_sensor_array(arr)
    if arr is None:
        return None
    T = arr.shape[0]
    if T <= 1 or total_sec <= 0:
        return arr
    s = int(round((start_sec / total_sec) * T))
    e = int(round((end_sec / total_sec) * T))
    s = max(0, min(T - 1, s))
    e = max(s + 1, min(T, e))
    return arr[s:e]

# =========================================================
# Face bbox helpers
# =========================================================

def possible_bbox_paths(bbox_root, subject, emotion):
    if bbox_root is None:
        return []
    br = Path(bbox_root)
    return [
        br / f"subject_{subject}" / f"video_{emotion}" / "webcam_face_bboxes.json",
        br / subject / f"video_{emotion}" / "webcam_face_bboxes.json",
        br / f"subject_{subject}" / emotion / "webcam_face_bboxes.json",
        br / subject / emotion / "webcam_face_bboxes.json",
        br / f"subject_{subject}" / f"webcam_face_bboxes_{emotion}.json",
        br / subject / f"webcam_face_bboxes_{emotion}.json",
    ]


def load_bbox_dict(bbox_root, subject, emotion):
    for p in possible_bbox_paths(bbox_root, subject, emotion):
        if p.exists():
            data = safe_load_json(p)
            if data is not None:
                return data
    return None


def get_bbox_for_frame(bbox_data, frame_idx):
    """Supports common bbox formats. Returns x1,y1,x2,y2 or None."""
    if bbox_data is None:
        return None
    key_candidates = [str(frame_idx), frame_idx, f"frame_{frame_idx}"]
    item = None
    if isinstance(bbox_data, dict):
        for k in key_candidates:
            if k in bbox_data:
                item = bbox_data[k]
                break
        if item is None and "frames" in bbox_data and isinstance(bbox_data["frames"], list):
            if 0 <= frame_idx < len(bbox_data["frames"]):
                item = bbox_data["frames"][frame_idx]
    elif isinstance(bbox_data, list):
        if 0 <= frame_idx < len(bbox_data):
            item = bbox_data[frame_idx]
    if item is None:
        return None
    if isinstance(item, dict):
        if "bbox" in item:
            item = item["bbox"]
        elif all(k in item for k in ["x", "y", "w", "h"]):
            x, y, w, h = item["x"], item["y"], item["w"], item["h"]
            return [x, y, x + w, y + h]
        elif all(k in item for k in ["x1", "y1", "x2", "y2"]):
            return [item["x1"], item["y1"], item["x2"], item["y2"]]
        else:
            return None
    if isinstance(item, (list, tuple)) and len(item) >= 4:
        x1, y1, a, b = item[:4]
        if a <= x1 or b <= y1:
            return None
        return [x1, y1, a, b]
    return None


def crop_face(frame, bbox, margin=0.20):
    H, W = frame.shape[:2]
    if bbox is None:
        return frame
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    if bw <= 5 or bh <= 5:
        return frame
    mx, my = margin * bw, margin * bh
    x1 = int(max(0, x1 - mx))
    y1 = int(max(0, y1 - my))
    x2 = int(min(W, x2 + mx))
    y2 = int(min(H, y2 + my))
    if x2 <= x1 or y2 <= y1:
        return frame
    return frame[y1:y2, x1:x2]


def safe_name(x):
    return str(x).replace("/", "_").replace(" ", "_").replace(":", "_")


def cache_config_name(window_sec, stride_sec, clip_len, frame_size):
    ws = str(window_sec).replace(".", "p")
    st = str(stride_sec).replace(".", "p")
    return f"ws{ws}_st{st}_cl{clip_len}_fs{frame_size}_uint8"


def face_cache_path(face_cache_root, sample, window_sec, stride_sec, clip_len, frame_size):
    if face_cache_root is None:
        return None
    root = Path(face_cache_root) / cache_config_name(window_sec, stride_sec, clip_len, frame_size)
    subject = f"subject_{sample['subject']}"
    emotion = f"video_{sample['emotion']}"
    # Include window index and boundaries so cache remains deterministic and human-readable.
    wi = int(sample.get("window_index", 0))
    st = f"{float(sample['window_start_sec']):.2f}".replace(".", "p")
    en = f"{float(sample['window_end_sec']):.2f}".replace(".", "p")
    fname = f"win_{wi:04d}_{st}_{en}.npy"
    return root / subject / emotion / fname


def normalize_face_uint8_to_tensor(arr_uint8):
    arr = np.asarray(arr_uint8)
    # Expected cached shape: [C,T,H,W]. Also tolerate [T,H,W,C].
    if arr.ndim != 4:
        raise ValueError(f"Cached face tensor must be 4D, got shape {arr.shape}")
    if arr.shape[0] != 3 and arr.shape[-1] == 3:
        arr = arr.transpose(3, 0, 1, 2)
    arr = arr.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).float()

# =========================================================
# Dataset
# =========================================================

class EgoEmotionWindowAdaptiveDataset(Dataset):
    def __init__(self, windows, bbox_root=None, clip_len=16, frame_size=112,
                 sensor_len=128, train=True, face_cache_root=None,
                 window_sec=4.0, stride_sec=2.0, require_face_cache=False):
        self.windows = windows
        self.bbox_root = bbox_root
        self.clip_len = clip_len
        self.frame_size = frame_size
        self.sensor_len = sensor_len
        self.train = train
        self.face_cache_root = face_cache_root
        self.window_sec = window_sec
        self.stride_sec = stride_sec
        self.require_face_cache = require_face_cache
        self._bbox_cache = {}

    def __len__(self):
        return len(self.windows)

    def _get_bbox_data(self, subject, emotion):
        key = (subject, emotion)
        if key not in self._bbox_cache:
            self._bbox_cache[key] = load_bbox_dict(self.bbox_root, subject, emotion)
        return self._bbox_cache[key]

    def _sample_frame_indices(self, sample):
        video_path = sample["webcam"]
        fps = float(sample.get("fps", 0.0))
        n_frames = int(sample.get("n_frames", 0))
        if fps <= 0 or n_frames <= 0:
            fps, n_frames, _ = get_video_info(video_path)
        if fps <= 0 or n_frames <= 0:
            return None, fps, n_frames

        start_sec = float(sample["window_start_sec"])
        end_sec = float(sample["window_end_sec"])
        start_frame = int(max(0, min(n_frames - 1, round(start_sec * fps))))
        end_frame = int(max(start_frame + 1, min(n_frames, round(end_sec * fps))))
        if end_frame - start_frame <= 1:
            idxs = np.full((self.clip_len,), start_frame, dtype=int)
        else:
            idxs = np.linspace(start_frame, end_frame - 1, self.clip_len).astype(int)

        if self.train and len(idxs) > 1:
            max_jitter = max(0, int(0.05 * fps))
            if max_jitter > 0:
                jitter = random.randint(-max_jitter, max_jitter)
                idxs = np.clip(idxs + jitter, start_frame, end_frame - 1)
        return idxs, fps, n_frames

    def _face_reliability_from_bboxes(self, sample, bbox_data):
        idxs, _, _ = self._sample_frame_indices(sample)
        if idxs is None:
            return 0.0
        valid = 0
        for idx in idxs:
            if get_bbox_for_frame(bbox_data, int(idx)) is not None:
                valid += 1
        return float(valid / max(1, len(idxs)))

    def _decode_face_window_uint8(self, sample, bbox_data):
        video_path = sample["webcam"]
        idxs, fps, n_frames = self._sample_frame_indices(sample)
        if idxs is None:
            arr = np.zeros((3, self.clip_len, self.frame_size, self.frame_size), dtype=np.uint8)
            return arr, 0.0

        cap = cv2.VideoCapture(video_path)
        frames = []
        valid_face_count = 0
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                bbox = get_bbox_for_frame(bbox_data, int(idx))
                if bbox is not None:
                    valid_face_count += 1
                frame = crop_face(frame, bbox)
                frame = cv2.resize(frame, (self.frame_size, self.frame_size), interpolation=cv2.INTER_AREA)
            if self.train and random.random() < 0.5:
                frame = np.ascontiguousarray(frame[:, ::-1, :])
            frames.append(frame.astype(np.uint8))
        cap.release()
        arr = np.stack(frames, axis=0)       # [T,H,W,C]
        arr = arr.transpose(3, 0, 1, 2)      # [C,T,H,W]
        reliability = valid_face_count / max(1, len(idxs))
        return arr.astype(np.uint8), float(reliability)

    def _load_cached_face_window(self, sample, bbox_data):
        cpath = face_cache_path(self.face_cache_root, sample, self.window_sec, self.stride_sec, self.clip_len, self.frame_size)
        if cpath is None or not cpath.exists():
            return None, None
        try:
            arr = np.load(cpath, allow_pickle=False)
            face = normalize_face_uint8_to_tensor(arr)
            rel = self._face_reliability_from_bboxes(sample, bbox_data)
            return face, float(rel)
        except Exception as e:
            if self.require_face_cache:
                raise RuntimeError(f"Could not read cached face window: {cpath}. Error: {e}")
            return None, None

    def _read_face_window(self, sample, bbox_data):
        # Fast path: load pre-extracted uint8 tensor from disk.
        if self.face_cache_root is not None:
            face, rel = self._load_cached_face_window(sample, bbox_data)
            if face is not None:
                return face, rel
            if self.require_face_cache:
                cpath = face_cache_path(self.face_cache_root, sample, self.window_sec, self.stride_sec, self.clip_len, self.frame_size)
                raise FileNotFoundError(f"Missing cached face window: {cpath}")

        # Slow fallback: decode webcam.mp4 and crop using bbox JSON.
        arr_uint8, rel = self._decode_face_window_uint8(sample, bbox_data)
        face = normalize_face_uint8_to_tensor(arr_uint8)
        return face, rel

    def _load_sensor_group_window(self, sample, filenames):
        arrays = []
        valid = 0
        start_sec = float(sample["window_start_sec"])
        end_sec = float(sample["window_end_sec"])
        total_sec = float(sample["duration_sec"])
        for fn in filenames:
            full = load_npy_if_exists(Path(sample["emotion_dir"]) / fn)
            arr = slice_by_time_fraction(full, start_sec, end_sec, total_sec)
            arr = temporal_resample(arr, self.sensor_len)
            if arr is None:
                arr = np.zeros((self.sensor_len, 1), dtype=np.float32)
            else:
                valid += 1
                arr = zscore_per_channel(arr)
            arrays.append(arr)
        out = np.concatenate(arrays, axis=1).astype(np.float32)
        reliability = valid / max(1, len(filenames))
        return torch.from_numpy(out).float(), float(reliability)

    def __getitem__(self, idx):
        s = self.windows[idx]
        bbox_data = self._get_bbox_data(s["subject"], s["emotion"])
        face, face_rel = self._read_face_window(s, bbox_data)
        cardiac, cardiac_rel = self._load_sensor_group_window(s, CARDIAC_FILES)
        arousal, arousal_rel = self._load_sensor_group_window(s, AROUSAL_FILES)
        behavior, behavior_rel = self._load_sensor_group_window(s, BEHAVIOR_FILES)

        reliability = torch.tensor([face_rel, cardiac_rel, arousal_rel, behavior_rel], dtype=torch.float32)
        label = torch.tensor(s["label"], dtype=torch.long)
        return {
            "face": face,
            "cardiac": cardiac,
            "arousal": arousal,
            "behavior": behavior,
            "reliability": reliability,
            "label": label,
            "emotion": s["emotion"],
            "subject": s["subject"],
            "trial_id": s["trial_id"],
            "window_id": s["window_id"],
        }

# =========================================================
# Model
# =========================================================

class Face3DEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),
            nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),
            nn.Conv3d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(), nn.Linear(256, out_dim), nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True), nn.Dropout(0.2),
        )
    def forward(self, x):
        return self.proj(self.net(x))

class SensorEncoder(nn.Module):
    def __init__(self, in_dim, out_dim=256):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, 64)
        self.conv = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=7, padding=3),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(), nn.Linear(256, out_dim), nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True), nn.Dropout(0.2),
        )
    def forward(self, x):
        x = self.input_proj(x)       # [B,T,64]
        x = x.transpose(1, 2)        # [B,64,T]
        return self.proj(self.conv(x))

class AdaptiveFusionGate(nn.Module):
    def __init__(self, dim=256, num_modalities=4):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * num_modalities + num_modalities, 512),
            nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(512, num_modalities),
        )
    def forward(self, feats, reliability):
        x = torch.cat(feats + [reliability], dim=1)
        logits = self.gate(x)
        weights = torch.softmax(logits, dim=1)
        fused = 0.0
        for i, h in enumerate(feats):
            fused = fused + weights[:, i:i+1] * h
        return fused, weights

class AdaptiveEmotionFusionModel(nn.Module):
    def __init__(self, cardiac_dim, arousal_dim, behavior_dim,
                 num_classes=9, hidden_dim=256, modality_dropout=0.10):
        super().__init__()
        self.modality_dropout = modality_dropout
        self.face_encoder = Face3DEncoder(out_dim=hidden_dim)
        self.cardiac_encoder = SensorEncoder(cardiac_dim, out_dim=hidden_dim)
        self.arousal_encoder = SensorEncoder(arousal_dim, out_dim=hidden_dim)
        self.behavior_encoder = SensorEncoder(behavior_dim, out_dim=hidden_dim)
        self.fusion_gate = AdaptiveFusionGate(hidden_dim, num_modalities=4)
        self.fused_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(hidden_dim, num_classes),
        )
        self.face_classifier = nn.Linear(hidden_dim, num_classes)
        self.cardiac_classifier = nn.Linear(hidden_dim, num_classes)
        self.arousal_classifier = nn.Linear(hidden_dim, num_classes)
        self.behavior_classifier = nn.Linear(hidden_dim, num_classes)

    def _apply_modality_dropout(self, feats, reliability):
        if not self.training or self.modality_dropout <= 0:
            return feats, reliability
        B = reliability.size(0)
        new_feats = []
        rel = reliability.clone()
        for i, h in enumerate(feats):
            keep = (torch.rand(B, 1, device=h.device) > self.modality_dropout).float()
            new_feats.append(h * keep)
            rel[:, i:i+1] = rel[:, i:i+1] * keep
        all_zero = (rel.sum(dim=1, keepdim=True) == 0).float()
        rel = rel + all_zero * (1.0 / rel.size(1))
        return new_feats, rel

    def forward(self, face, cardiac, arousal, behavior, reliability):
        h_face = self.face_encoder(face)
        h_cardiac = self.cardiac_encoder(cardiac)
        h_arousal = self.arousal_encoder(arousal)
        h_behavior = self.behavior_encoder(behavior)
        feats = [h_face, h_cardiac, h_arousal, h_behavior]
        gate_feats, gate_rel = self._apply_modality_dropout(feats, reliability)
        fused, weights = self.fusion_gate(gate_feats, gate_rel)
        return {
            "fused_logits": self.fused_classifier(fused),
            "face_logits": self.face_classifier(h_face),
            "cardiac_logits": self.cardiac_classifier(h_cardiac),
            "arousal_logits": self.arousal_classifier(h_arousal),
            "behavior_logits": self.behavior_classifier(h_behavior),
            "gate_weights": weights,
        }

# =========================================================
# Training / evaluation
# =========================================================

def infer_group_dims(dataset):
    item = dataset[0]
    return {
        "cardiac_dim": item["cardiac"].shape[-1],
        "arousal_dim": item["arousal"].shape[-1],
        "behavior_dim": item["behavior"].shape[-1],
    }

def compute_class_weights(samples, num_classes=9):
    labels = [s["label"] for s in samples]
    cnt = Counter(labels)
    total = len(labels)
    weights = []
    for c in range(num_classes):
        weights.append(total / (num_classes * max(1, cnt.get(c, 0))))
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(samples):
    labels = [s["label"] for s in samples]
    cnt = Counter(labels)
    weights = [1.0 / cnt[y] for y in labels]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def gate_entropy(weights, eps=1e-8):
    ent = -(weights * torch.log(weights + eps)).sum(dim=1).mean()
    return ent / math.log(weights.size(1))


def loss_fn(outputs, labels, ce, aux_weight=0.10, gate_entropy_weight=0.005):
    fused_loss = ce(outputs["fused_logits"], labels)
    aux_loss = (
        ce(outputs["face_logits"], labels) +
        ce(outputs["cardiac_logits"], labels) +
        ce(outputs["arousal_logits"], labels) +
        ce(outputs["behavior_logits"], labels)
    )
    ent_reg = -gate_entropy_weight * gate_entropy(outputs["gate_weights"])
    return fused_loss + aux_weight * aux_loss + ent_reg, {
        "fused": fused_loss.item(),
        "aux": aux_loss.item(),
        "entropy": gate_entropy(outputs["gate_weights"]).item(),
    }


def move_batch(batch, device):
    return {
        "face": batch["face"].to(device, non_blocking=True),
        "cardiac": batch["cardiac"].to(device, non_blocking=True),
        "arousal": batch["arousal"].to(device, non_blocking=True),
        "behavior": batch["behavior"].to(device, non_blocking=True),
        "reliability": batch["reliability"].to(device, non_blocking=True),
        "label": batch["label"].to(device, non_blocking=True),
        "emotion": batch["emotion"],
        "subject": batch["subject"],
        "trial_id": batch["trial_id"],
        "window_id": batch["window_id"],
    }


def train_one_epoch(model, loader, optimizer, ce, device, args):
    model.train()
    total_loss = 0.0
    all_y, all_pred = [], []
    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(batch["face"], batch["cardiac"], batch["arousal"], batch["behavior"], batch["reliability"])
        loss, logs = loss_fn(outputs, batch["label"], ce, args.aux_weight, args.gate_entropy_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        bs = batch["label"].size(0)
        total_loss += loss.item() * bs
        pred = outputs["fused_logits"].argmax(dim=1)
        all_y.extend(batch["label"].detach().cpu().numpy().tolist())
        all_pred.extend(pred.detach().cpu().numpy().tolist())
        pbar.set_postfix(loss=f"{loss.item():.3f}", ent=f"{logs['entropy']:.2f}")
    avg_loss = total_loss / max(1, len(loader.dataset))
    acc = accuracy_score(all_y, all_pred) if all_y else 0.0
    mf1 = f1_score(all_y, all_pred, average="macro", zero_division=0) if all_y else 0.0
    return avg_loss, acc, mf1


@torch.no_grad()
def evaluate(model, loader, ce, device, args, split_name="val"):
    """Return both window-level and trial-aggregated metrics."""
    model.eval()
    total_loss = 0.0
    all_y, all_pred = [], []
    gate_by_emotion = defaultdict(list)
    trial_probs = defaultdict(list)
    trial_label = {}

    for batch in tqdm(loader, desc=split_name, leave=False):
        batch = move_batch(batch, device)
        outputs = model(batch["face"], batch["cardiac"], batch["arousal"], batch["behavior"], batch["reliability"])
        loss, _ = loss_fn(outputs, batch["label"], ce, args.aux_weight, args.gate_entropy_weight)
        total_loss += loss.item() * batch["label"].size(0)

        logits = outputs["fused_logits"]
        probs = torch.softmax(logits, dim=1)
        pred = logits.argmax(dim=1)
        labels_np = batch["label"].detach().cpu().numpy()
        pred_np = pred.detach().cpu().numpy()
        probs_np = probs.detach().cpu().numpy()
        all_y.extend(labels_np.tolist())
        all_pred.extend(pred_np.tolist())

        weights = outputs["gate_weights"].detach().cpu().numpy()
        for w, y in zip(weights, labels_np):
            gate_by_emotion[ID2LABEL[int(y)]].append(w)

        for tid, y, p in zip(batch["trial_id"], labels_np, probs_np):
            trial_probs[str(tid)].append(p)
            trial_label[str(tid)] = int(y)

    avg_loss = total_loss / max(1, len(loader.dataset))
    win_acc = accuracy_score(all_y, all_pred) if all_y else 0.0
    win_f1 = f1_score(all_y, all_pred, average="macro", zero_division=0) if all_y else 0.0

    trial_y, trial_pred = [], []
    for tid, plist in trial_probs.items():
        avg_prob = np.mean(np.stack(plist, axis=0), axis=0)
        trial_y.append(trial_label[tid])
        trial_pred.append(int(np.argmax(avg_prob)))
    trial_acc = accuracy_score(trial_y, trial_pred) if trial_y else 0.0
    trial_f1 = f1_score(trial_y, trial_pred, average="macro", zero_division=0) if trial_y else 0.0

    gate_summary = {}
    for emo, ws in gate_by_emotion.items():
        gate_summary[emo] = np.mean(np.stack(ws, axis=0), axis=0).tolist()

    return {
        "loss": avg_loss,
        "window_acc": win_acc,
        "window_macro_f1": win_f1,
        "trial_acc": trial_acc,
        "trial_macro_f1": trial_f1,
        "window_y_true": all_y,
        "window_y_pred": all_pred,
        "trial_y_true": trial_y,
        "trial_y_pred": trial_pred,
        "gate_summary": gate_summary,
    }


# =========================================================
# Face-window cache builder
# =========================================================

def build_face_cache_for_windows(windows, bbox_root, face_cache_root, clip_len, frame_size,
                                 window_sec, stride_sec, overwrite=False,
                                 num_workers=0, split_name="split"):
    """Pre-extract face windows to uint8 .npy files on disk.

    This does NOT load the full dataset into RAM. It reads one window, writes one
    uint8 file, and moves on. During training, DataLoader loads only the current
    batch from disk.
    """
    if face_cache_root is None:
        raise ValueError("--face_cache_root is required when --build_face_cache is used")

    # Use a dataset with train=False so cached windows are deterministic
    # and do not include random horizontal flip / jitter.
    ds = EgoEmotionWindowAdaptiveDataset(
        windows, bbox_root=bbox_root, clip_len=clip_len, frame_size=frame_size,
        sensor_len=1, train=False, face_cache_root=None,
        window_sec=window_sec, stride_sec=stride_sec, require_face_cache=False
    )

    written = 0
    skipped = 0
    failed = 0
    pbar = tqdm(range(len(ds)), desc=f"cache_{split_name}", leave=True)
    for i in pbar:
        sample = ds.windows[i]
        out_path = face_cache_path(face_cache_root, sample, window_sec, stride_sec, clip_len, frame_size)
        if out_path.exists() and not overwrite:
            skipped += 1
            pbar.set_postfix(written=written, skipped=skipped, failed=failed)
            continue
        try:
            bbox_data = ds._get_bbox_data(sample["subject"], sample["emotion"])
            arr_uint8, _ = ds._decode_face_window_uint8(sample, bbox_data)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, arr_uint8, allow_pickle=False)
            written += 1
        except Exception as e:
            failed += 1
            # Keep going, but report a few failures.
            if failed <= 10:
                print(f"[WARN] cache failed for {sample.get('window_id')}: {e}")
        pbar.set_postfix(written=written, skipped=skipped, failed=failed)
    return {"written": written, "skipped": skipped, "failed": failed}

# =========================================================
# IO helpers
# =========================================================

def save_gate_summary(gate_summary, out_path):
    names = ["face", "cardiac", "arousal", "behavior"]
    with open(out_path, "w") as f:
        f.write("emotion," + ",".join(names) + "\n")
        for emo in EMOTIONS:
            if emo not in gate_summary:
                continue
            vals = gate_summary[emo]
            f.write(emo + "," + ",".join([f"{v:.6f}" for v in vals]) + "\n")


def print_trial_stats(name, trials):
    cnt = Counter([s["emotion"] for s in trials])
    hours = sum(float(s["duration_sec"]) for s in trials) / 3600.0
    print(f"\n{name} trials: {len(trials)} | webcam hours approx: {hours:.2f}")
    for e in EMOTIONS:
        print(f"  {e:8s}: {cnt.get(e, 0)}")


def print_window_stats(name, windows):
    cnt = Counter([s["emotion"] for s in windows])
    print(f"\n{name} windows/samples: {len(windows)}")
    for e in EMOTIONS:
        print(f"  {e:8s}: {cnt.get(e, 0)}")


def append_metrics_csv(path, row):
    header = [
        "epoch", "lr",
        "train_loss", "train_window_acc", "train_window_macro_f1",
        "val_loss", "val_window_acc", "val_window_macro_f1",
        "val_trial_acc", "val_trial_macro_f1",
        "best_val_trial_macro_f1", "best_epoch"
    ]
    exists = os.path.exists(path)
    with open(path, "a") as f:
        if not exists:
            f.write(",".join(header) + "\n")
        f.write(",".join(str(row.get(k, "")) for k in header) + "\n")


def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def clean_state_dict_keys(state_dict):
    if not state_dict:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith("module.") for k in keys):
        return {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    return state_dict


def load_model_state(model, state_dict):
    base_model = unwrap_model(model)
    base_model.load_state_dict(clean_state_dict_keys(state_dict))


def parse_device_ids(device_ids_arg):
    if device_ids_arg is None or str(device_ids_arg).strip() == "":
        return None
    return [int(x.strip()) for x in str(device_ids_arg).split(",") if x.strip() != ""]


def save_checkpoint(path, epoch, model, optimizer, scheduler, args, dims, best_val_f1, best_epoch):
    torch.save({
        "epoch": epoch,
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "args": vars(args),
        "dims": dims,
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
        "best_val_f1": best_val_f1,
        "best_epoch": best_epoch,
    }, path)

# =========================================================
# Main
# =========================================================

def main():
    args = get_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    print("\n========== Window-Level Adaptive Fusion Training ==========")
    print("POV is excluded. Using webcam face + physiological groups only.")
    print(f"ADA root : {args.ada_root}")
    print(f"BBox root: {args.bbox_root}")
    print(f"Face cache root: {args.face_cache_root}")
    print(f"Window: {args.window_sec:.2f}s | stride: {args.stride_sec:.2f}s | clip_len: {args.clip_len} frames | frame_size: {args.frame_size} | sensor_len: {args.sensor_len}")

    trials = list_trials(args.ada_root)
    if len(trials) == 0:
        raise RuntimeError("No trials found. Check ada_root structure.")

    train_trials, val_trials, test_trials, train_sub, val_sub, test_sub = split_by_subject(trials, seed=args.seed)
    print(f"\nSubjects: train={len(train_sub)}, val={len(val_sub)}, test={len(test_sub)}")
    print(f"Train subjects: {sorted(train_sub)}")
    print(f"Val subjects  : {sorted(val_sub)}")
    print(f"Test subjects : {sorted(test_sub)}")

    print_trial_stats("Train", train_trials)
    print_trial_stats("Val", val_trials)
    print_trial_stats("Test", test_trials)

    train_windows = make_windows_from_trials(
        train_trials, args.window_sec, args.stride_sec, args.min_window_sec,
        train=True, limit_windows_per_trial=args.limit_windows_per_trial_train, seed=args.seed
    )
    val_windows = make_windows_from_trials(val_trials, args.window_sec, args.stride_sec, args.min_window_sec, train=False)
    test_windows = make_windows_from_trials(test_trials, args.window_sec, args.stride_sec, args.min_window_sec, train=False)

    print_window_stats("Train", train_windows)
    print_window_stats("Val", val_windows)
    print_window_stats("Test", test_windows)

    if args.build_face_cache:
        cache_splits = {x.strip().lower() for x in args.cache_splits.split(",") if x.strip()}
        if "all" in cache_splits:
            cache_splits = {"train", "val", "test"}
        print("\n========== Building face-window cache ==========")
        print(f"Cache root: {args.face_cache_root}")
        print(f"Cache config: {cache_config_name(args.window_sec, args.stride_sec, args.clip_len, args.frame_size)}")
        if "train" in cache_splits:
            print("\nCaching train windows...")
            print(build_face_cache_for_windows(train_windows, args.bbox_root, args.face_cache_root, args.clip_len, args.frame_size, args.window_sec, args.stride_sec, args.overwrite_cache, args.num_workers, "train"))
        if "val" in cache_splits:
            print("\nCaching val windows...")
            print(build_face_cache_for_windows(val_windows, args.bbox_root, args.face_cache_root, args.clip_len, args.frame_size, args.window_sec, args.stride_sec, args.overwrite_cache, args.num_workers, "val"))
        if "test" in cache_splits:
            print("\nCaching test windows...")
            print(build_face_cache_for_windows(test_windows, args.bbox_root, args.face_cache_root, args.clip_len, args.frame_size, args.window_sec, args.stride_sec, args.overwrite_cache, args.num_workers, "test"))
        print("\nCache build complete. Now train with the same --face_cache_root.")
        return

    if args.face_cache_root is not None:
        print(f"\nFace cache enabled: {args.face_cache_root}")
        print(f"Cache config     : {cache_config_name(args.window_sec, args.stride_sec, args.clip_len, args.frame_size)}")
        print(f"Require cache    : {args.require_face_cache}")
    else:
        print("\nFace cache disabled: webcam.mp4 will be decoded during every epoch.")

    train_ds = EgoEmotionWindowAdaptiveDataset(train_windows, args.bbox_root, args.clip_len, args.frame_size, args.sensor_len, train=True, face_cache_root=args.face_cache_root, window_sec=args.window_sec, stride_sec=args.stride_sec, require_face_cache=args.require_face_cache)
    val_ds = EgoEmotionWindowAdaptiveDataset(val_windows, args.bbox_root, args.clip_len, args.frame_size, args.sensor_len, train=False, face_cache_root=args.face_cache_root, window_sec=args.window_sec, stride_sec=args.stride_sec, require_face_cache=args.require_face_cache)
    test_ds = EgoEmotionWindowAdaptiveDataset(test_windows, args.bbox_root, args.clip_len, args.frame_size, args.sensor_len, train=False, face_cache_root=args.face_cache_root, window_sec=args.window_sec, stride_sec=args.stride_sec, require_face_cache=args.require_face_cache)

    dims = infer_group_dims(train_ds)
    print("\nSensor group dims:", dims)

    sampler = make_weighted_sampler(train_windows) if args.use_sampler else None
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        persistent_workers=(args.num_workers > 0)
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        persistent_workers=(args.num_workers > 0)
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False,
        persistent_workers=(args.num_workers > 0)
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print(f"Visible CUDA GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            try:
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            except Exception:
                pass

    model = AdaptiveEmotionFusionModel(
        cardiac_dim=dims["cardiac_dim"],
        arousal_dim=dims["arousal_dim"],
        behavior_dim=dims["behavior_dim"],
        num_classes=len(EMOTIONS),
        hidden_dim=256,
        modality_dropout=args.modality_dropout,
    ).to(device)

    device_ids = parse_device_ids(args.device_ids)
    if device.type == "cuda" and torch.cuda.device_count() > 1 and not args.disable_multi_gpu:
        model = nn.DataParallel(model, device_ids=device_ids)
        used_ids = device_ids if device_ids is not None else list(range(torch.cuda.device_count()))
        print(f"Using DataParallel on visible GPU ids: {used_ids}")
    else:
        print("Using single-device training")

    class_weights = compute_class_weights(train_windows, num_classes=len(EMOTIONS)).to(device)
    ce = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    best_val_f1 = -1.0
    best_epoch = -1
    start_epoch = 1
    best_path = os.path.join(args.out_dir, "best_adaptive_window_fusion.pt")
    last_path = os.path.join(args.out_dir, "last_adaptive_window_fusion.pt")
    metrics_path = os.path.join(args.out_dir, "metrics_log.csv")

    if args.resume is not None:
        print(f"\nResuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        load_model_state(model, ckpt["model_state"])
        if "optimizer_state" in ckpt and ckpt["optimizer_state"] is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt and ckpt["scheduler_state"] is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        best_epoch = int(ckpt.get("best_epoch", -1))
        print(f"Resume start epoch: {start_epoch}; previous best val trial macro F1: {best_val_f1:.4f} at epoch {best_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss, train_acc, train_f1 = train_one_epoch(model, train_loader, optimizer, ce, device, args)
        val = evaluate(model, val_loader, ce, device, args, split_name="val")
        scheduler.step(val["trial_macro_f1"])

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Train Window Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | Macro F1: {train_f1:.4f}")
        print(f"Val   Window Loss: {val['loss']:.4f} | Acc: {val['window_acc']:.4f} | Macro F1: {val['window_macro_f1']:.4f}")
        print(f"Val   Trial  Acc : {val['trial_acc']:.4f} | Macro F1: {val['trial_macro_f1']:.4f} | LR: {lr_now:.2e}")

        append_metrics_csv(metrics_path, {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": f"{train_loss:.6f}",
            "train_window_acc": f"{train_acc:.6f}",
            "train_window_macro_f1": f"{train_f1:.6f}",
            "val_loss": f"{val['loss']:.6f}",
            "val_window_acc": f"{val['window_acc']:.6f}",
            "val_window_macro_f1": f"{val['window_macro_f1']:.6f}",
            "val_trial_acc": f"{val['trial_acc']:.6f}",
            "val_trial_macro_f1": f"{val['trial_macro_f1']:.6f}",
            "best_val_trial_macro_f1": f"{max(best_val_f1, val['trial_macro_f1']):.6f}",
            "best_epoch": epoch if val["trial_macro_f1"] > best_val_f1 else best_epoch,
        })

        if args.save_every > 0 and (epoch % args.save_every == 0):
            save_checkpoint(last_path, epoch, model, optimizer, scheduler, args, dims, best_val_f1, best_epoch)
            print(f"Saved last checkpoint: {last_path}")

        if val["trial_macro_f1"] > best_val_f1:
            best_val_f1 = val["trial_macro_f1"]
            best_epoch = epoch
            save_checkpoint(best_path, epoch, model, optimizer, scheduler, args, dims, best_val_f1, best_epoch)
            save_gate_summary(val["gate_summary"], os.path.join(args.out_dir, "val_gate_summary_best.csv"))
            print(f"Saved best model: {best_path}")

    save_checkpoint(last_path, args.epochs, model, optimizer, scheduler, args, dims, best_val_f1, best_epoch)

    print("\n========== Testing Best Model ==========")
    ckpt = torch.load(best_path, map_location=device)
    load_model_state(model, ckpt["model_state"])
    test = evaluate(model, test_loader, ce, device, args, split_name="test")

    print(f"Best Validation Epoch: {best_epoch}")
    print(f"Best Validation Trial Macro F1: {best_val_f1:.4f}")
    print(f"Test Window Loss       : {test['loss']:.4f}")
    print(f"Test Window Accuracy   : {test['window_acc']:.4f}")
    print(f"Test Window Macro F1   : {test['window_macro_f1']:.4f}")
    print(f"Test Trial Accuracy    : {test['trial_acc']:.4f}")
    print(f"Test Trial Macro F1    : {test['trial_macro_f1']:.4f}")

    print("\nWindow-level Classification Report:")
    print(classification_report(
        test["window_y_true"], test["window_y_pred"],
        target_names=EMOTIONS, labels=list(range(len(EMOTIONS))),
        digits=4, zero_division=0,
    ))

    print("\nTrial-level Classification Report:")
    print(classification_report(
        test["trial_y_true"], test["trial_y_pred"],
        target_names=EMOTIONS, labels=list(range(len(EMOTIONS))),
        digits=4, zero_division=0,
    ))

    win_cm = confusion_matrix(test["window_y_true"], test["window_y_pred"], labels=list(range(len(EMOTIONS))))
    trial_cm = confusion_matrix(test["trial_y_true"], test["trial_y_pred"], labels=list(range(len(EMOTIONS))))
    print("Window Confusion Matrix:")
    print(win_cm)
    print("Trial Confusion Matrix:")
    print(trial_cm)

    np.save(os.path.join(args.out_dir, "test_window_confusion_matrix.npy"), win_cm)
    np.save(os.path.join(args.out_dir, "test_trial_confusion_matrix.npy"), trial_cm)
    save_gate_summary(test["gate_summary"], os.path.join(args.out_dir, "test_gate_summary.csv"))

    print("\nAverage gate weights by emotion on test windows:")
    print("Emotion, Face, Cardiac, Arousal, Behavioral")
    for emo in EMOTIONS:
        if emo in test["gate_summary"]:
            vals = test["gate_summary"][emo]
            print(f"{emo:8s}: face={vals[0]:.3f}, cardiac={vals[1]:.3f}, arousal={vals[2]:.3f}, behavior={vals[3]:.3f}")

    print(f"\nSaved outputs in: {args.out_dir}")

if __name__ == "__main__":
    main()
