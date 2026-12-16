#!/usr/bin/env python3
"""
Webcam-only window-level emotion recognition using cached face-window tensors.

This script is meant to replace the older webcam-only I3D code that decoded
webcam.mp4 inside every __getitem__. It expects the face cache produced by the
cached adaptive-fusion script, e.g.:

face_window_cache_4s/ws4p0_st2p0_cl16_fs112_uint8/subject_007/video_Fear/win_0000_0p00_4p00.npy

Each cached .npy should contain a uint8 face clip, usually [C,T,H,W] or [T,H,W,C].
The script trains a webcam-only I3D classifier, reports both window-level and
trial-level metrics, and saves last/best checkpoints + metrics_log.csv.
"""
"""
Webcam-only window-level emotion recognition using cached face-window tensors.

This script is meant to replace the older webcam-only I3D code that decoded
webcam.mp4 inside every __getitem__. It expects the face cache produced by the
cached adaptive-fusion script, e.g.:

face_window_cache_4s/ws4p0_st2p0_cl16_fs112_uint8/subject_007/video_Fear/win_0000_0p00_4p00.npy

Each cached .npy should contain a uint8 face clip, usually [C,T,H,W] or [T,H,W,C].
The script trains a webcam-only I3D classifier, reports both window-level and
trial-level metrics, and saves last/best checkpoints + metrics_log.csv.
"""

import os
import csv
import json
import random
import argparse
import warnings
from pathlib import Path
from collections import Counter, defaultdict

import cv2  # kept for compatibility; not used for training when cache exists
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")


# =========================================================
# ARGUMENTS
# =========================================================

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--ada_root", type=str,
                   default="/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/prepared_emotion_only_with_metadata_all_subjects")
    p.add_argument("--bbox_root", type=str,
                   default="/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/webcam_face_bboxes_all_subjects")
    p.add_argument("--face_cache_root", type=str,
                   default="/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/experiment1_codes/face_window_cache_4s")

    p.add_argument("--video_stream", type=str, default="webcam.mp4")
    p.add_argument("--bbox_file", type=str, default="webcam_face_bboxes.json")

    p.add_argument("--window_sec", type=float, default=4.0)
    p.add_argument("--stride_sec", type=float, default=2.0)
    p.add_argument("--clip_len", type=int, default=16)
    p.add_argument("--frame_size", type=int, default=112)

    p.add_argument("--out_dir", type=str, default="runs_webcam_only_window_i3d_cached_4s")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--resume", type=str, default="")
    p.add_argument("--use_sampler", action="store_true")
    p.add_argument("--strict_cache", action="store_true",
                   help="If set, error if any discovered trial has zero cached windows.")
    p.add_argument("--no_dataparallel", action="store_true")

    return p.parse_args()


args = parse_args()
os.makedirs(args.out_dir, exist_ok=True)
LOG_PATH = os.path.join(args.out_dir, "training_log.txt")
METRICS_CSV = os.path.join(args.out_dir, "metrics_log.csv")
LAST_CKPT = os.path.join(args.out_dir, "last_webcam_window_i3d.pt")
BEST_CKPT = os.path.join(args.out_dir, "best_webcam_window_i3d.pt")


# =========================================================
# SEED / LOGGING
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def log_text(text):
    print(text, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(str(text) + "\n")


set_seed(args.seed)
with open(LOG_PATH, "w") as f:
    f.write("Cached Window Webcam-only I3D Training Log\n")
    f.write("=" * 70 + "\n\n")


# =========================================================
# CACHE PATH HELPERS
# =========================================================

def fmt_num(x: float) -> str:
    # matches names like ws4p0_st2p0_cl16_fs112_uint8
    s = f"{x:.1f}".replace(".", "p")
    if s.endswith("p0"):
        # keep p0 because cache builder used ws4p0 style
        return s
    return s


def cache_config_name(window_sec, stride_sec, clip_len, frame_size):
    return f"ws{fmt_num(window_sec)}_st{fmt_num(stride_sec)}_cl{clip_len}_fs{frame_size}_uint8"


CACHE_CFG = cache_config_name(args.window_sec, args.stride_sec, args.clip_len, args.frame_size)
CACHE_DIR = Path(args.face_cache_root) / CACHE_CFG

log_text(f"ADA root        : {args.ada_root}")
log_text(f"BBOX root       : {args.bbox_root}")
log_text(f"Face cache root : {args.face_cache_root}")
log_text(f"Cache config    : {CACHE_CFG}")
log_text(f"Cache dir       : {CACHE_DIR}")
log_text(f"Cache exists    : {CACHE_DIR.exists()}")

if not CACHE_DIR.exists():
    raise FileNotFoundError(
        f"Cache dir not found: {CACHE_DIR}\n"
        f"Build cache first using the cached adaptive-fusion script."
    )


# =========================================================
# DISCOVER TRIALS AND CACHED WINDOWS
# =========================================================

def list_all_trials(ada_root, bbox_root, video_stream, bbox_file):
    rows = []
    ada_root = Path(ada_root)
    bbox_root = Path(bbox_root)

    subject_dirs = sorted([p for p in ada_root.iterdir() if p.is_dir() and p.name.startswith("subject_")])
    log_text(f"\nFound subject folders: {len(subject_dirs)}")

    for subj_dir in tqdm(subject_dirs, desc="Scanning trials"):
        subject_name = subj_dir.name
        emotion_root = subj_dir / "emotion_only"
        if not emotion_root.exists():
            continue

        task_dirs = sorted([p for p in emotion_root.iterdir() if p.is_dir() and p.name.startswith("video_")])
        for task_dir in task_dirs:
            task_name = task_dir.name
            vid_path = task_dir / video_stream
            bbox_path = bbox_root / subject_name / "emotion_only" / task_name / bbox_file

            if not vid_path.exists() or not bbox_path.exists():
                continue

            label_name = task_name.replace("video_", "")
            rows.append({
                "subject": subject_name,
                "task": task_name,
                "label_name": label_name,
                "video_path": str(vid_path),
                "bbox_path": str(bbox_path),
            })
    return rows


trials = list_all_trials(args.ada_root, args.bbox_root, args.video_stream, args.bbox_file)
if len(trials) == 0:
    raise RuntimeError("No valid webcam+bbox trials found.")

# Use a stable emotion order if all expected emotions are available.
preferred_order = ["Neutral", "Fear", "Amused", "Awe", "Excited", "Angry", "Sadness", "Content", "Disgust"]
found_classes = sorted(set(t["label_name"] for t in trials))
classes = [c for c in preferred_order if c in found_classes] + [c for c in found_classes if c not in preferred_order]
label2id = {c: i for i, c in enumerate(classes)}
id2label = {i: c for c, i in label2id.items()}

for t in trials:
    t["label"] = label2id[t["label_name"]]

subjects = sorted(set(t["subject"] for t in trials))
random.seed(args.seed)
random.shuffle(subjects)

n_total = len(subjects)
n_train = int(0.70 * n_total)
n_val = int(0.15 * n_total)
train_subjects = sorted(subjects[:n_train])
val_subjects = sorted(subjects[n_train:n_train + n_val])
test_subjects = sorted(subjects[n_train + n_val:])

log_text(f"\nClasses: {classes}")
log_text(f"label2id: {label2id}")
log_text(f"\nSubjects: train={len(train_subjects)}, val={len(val_subjects)}, test={len(test_subjects)}")
log_text(f"Train subjects: {train_subjects}")
log_text(f"Val subjects  : {val_subjects}")
log_text(f"Test subjects : {test_subjects}")


def make_window_rows(trial_rows, split_name):
    window_rows = []
    missing_trials = []

    for tr in tqdm(trial_rows, desc=f"Indexing {split_name} cache"):
        cache_trial_dir = CACHE_DIR / tr["subject"] / tr["task"]
        files = sorted(cache_trial_dir.glob("win_*.npy"))
        if len(files) == 0:
            missing_trials.append((tr["subject"], tr["task"], str(cache_trial_dir)))
            continue

        trial_id = f"{tr['subject']}::{tr['task']}"
        for wf in files:
            row = dict(tr)
            row["cache_path"] = str(wf)
            row["trial_id"] = trial_id
            row["window_name"] = wf.stem
            window_rows.append(row)

    if missing_trials:
        msg = f"[WARN] {split_name}: {len(missing_trials)} trials have zero cached windows."
        log_text(msg)
        for m in missing_trials[:10]:
            log_text(f"  missing cache: {m}")
        if args.strict_cache:
            raise RuntimeError(msg)

    return window_rows


train_trials = [t for t in trials if t["subject"] in train_subjects]
val_trials = [t for t in trials if t["subject"] in val_subjects]
test_trials = [t for t in trials if t["subject"] in test_subjects]

train_rows = make_window_rows(train_trials, "train")
val_rows = make_window_rows(val_trials, "val")
test_rows = make_window_rows(test_trials, "test")

log_text(f"\nTrial split: train={len(train_trials)}, val={len(val_trials)}, test={len(test_trials)}")
log_text(f"Window split: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")


def print_distribution(name, data):
    c = Counter(x["label_name"] for x in data)
    log_text(f"\n{name} window distribution:")
    for cls in classes:
        log_text(f"  {cls:10s}: {c.get(cls, 0)}")


print_distribution("Train", train_rows)
print_distribution("Val", val_rows)
print_distribution("Test", test_rows)

if len(train_rows) == 0 or len(val_rows) == 0 or len(test_rows) == 0:
    raise RuntimeError("One split has zero cached windows. Check whether cache building has completed.")


# =========================================================
# DATASET
# =========================================================

class CachedFaceWindowDataset(Dataset):
    def __init__(self, rows, frame_size=112, clip_len=16):
        self.rows = rows
        self.frame_size = frame_size
        self.clip_len = clip_len
        self.mean = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        item = self.rows[idx]
        arr = np.load(item["cache_path"], mmap_mode=None)

        # Accept [C,T,H,W] or [T,H,W,C]. Store internally as [C,T,H,W].
        if arr.ndim != 4:
            raise ValueError(f"Bad cache shape {arr.shape}: {item['cache_path']}")

        if arr.shape[0] == 3:
            # [C,T,H,W]
            clip = torch.from_numpy(arr.copy())
        elif arr.shape[-1] == 3:
            # [T,H,W,C]
            clip = torch.from_numpy(arr.copy()).permute(3, 0, 1, 2)
        else:
            raise ValueError(f"Cannot infer channel dim from shape {arr.shape}: {item['cache_path']}")

        # In case cache was saved as float, support it, but expected is uint8.
        clip = clip.float()
        if clip.max() > 2.0:
            clip = clip / 255.0

        # Safety fix if temporal/spatial size mismatches.
        if clip.shape[1] != self.clip_len:
            # sample/pad temporal dimension to clip_len
            T = clip.shape[1]
            idxs = np.linspace(0, max(T - 1, 0), self.clip_len).astype(int)
            clip = clip[:, idxs]

        if clip.shape[2] != self.frame_size or clip.shape[3] != self.frame_size:
            clip = F.interpolate(
                clip.permute(1, 0, 2, 3),
                size=(self.frame_size, self.frame_size),
                mode="bilinear",
                align_corners=False,
            ).permute(1, 0, 2, 3)

        clip = (clip - self.mean) / self.std

        return {
            "video": clip,
            "label": torch.tensor(item["label"], dtype=torch.long),
            "subject": item["subject"],
            "task": item["task"],
            "trial_id": item["trial_id"],
            "window_name": item["window_name"],
            "cache_path": item["cache_path"],
        }


def collate_fn(batch):
    return {
        "video": torch.stack([b["video"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "subject": [b["subject"] for b in batch],
        "task": [b["task"] for b in batch],
        "trial_id": [b["trial_id"] for b in batch],
        "window_name": [b["window_name"] for b in batch],
        "cache_path": [b["cache_path"] for b in batch],
    }


train_ds = CachedFaceWindowDataset(train_rows, args.frame_size, args.clip_len)
val_ds = CachedFaceWindowDataset(val_rows, args.frame_size, args.clip_len)
test_ds = CachedFaceWindowDataset(test_rows, args.frame_size, args.clip_len)

if args.use_sampler:
    label_counts = Counter(r["label"] for r in train_rows)
    weights = [1.0 / label_counts[r["label"]] for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    train_shuffle = False
else:
    sampler = None
    train_shuffle = True

train_loader = DataLoader(
    train_ds,
    batch_size=args.batch_size,
    shuffle=train_shuffle,
    sampler=sampler,
    num_workers=args.num_workers,
    pin_memory=True,
    collate_fn=collate_fn,
    persistent_workers=(args.num_workers > 0),
    prefetch_factor=2 if args.num_workers > 0 else None,
)
val_loader = DataLoader(
    val_ds,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=args.num_workers,
    pin_memory=True,
    collate_fn=collate_fn,
    persistent_workers=(args.num_workers > 0),
    prefetch_factor=2 if args.num_workers > 0 else None,
)
test_loader = DataLoader(
    test_ds,
    batch_size=args.batch_size,
    shuffle=False,
    num_workers=args.num_workers,
    pin_memory=True,
    collate_fn=collate_fn,
    persistent_workers=(args.num_workers > 0),
    prefetch_factor=2 if args.num_workers > 0 else None,
)


# =========================================================
# I3D MODEL
# =========================================================

class MaxPool3dSamePadding(nn.MaxPool3d):
    def compute_pad(self, dim, s):
        stride = self.stride if isinstance(self.stride, tuple) else (self.stride,) * 3
        kernel = self.kernel_size if isinstance(self.kernel_size, tuple) else (self.kernel_size,) * 3
        if s % stride[dim] == 0:
            return max(kernel[dim] - stride[dim], 0)
        return max(kernel[dim] - (s % stride[dim]), 0)

    def forward(self, x):
        _, _, t, h, w = x.size()
        pad_t = self.compute_pad(0, t)
        pad_h = self.compute_pad(1, h)
        pad_w = self.compute_pad(2, w)
        pad_t_f = pad_t // 2
        pad_t_b = pad_t - pad_t_f
        pad_h_f = pad_h // 2
        pad_h_b = pad_h - pad_h_f
        pad_w_f = pad_w // 2
        pad_w_b = pad_w - pad_w_f
        pad = (pad_w_f, pad_w_b, pad_h_f, pad_h_b, pad_t_f, pad_t_b)
        return super().forward(F.pad(x, pad))


class Unit3D(nn.Module):
    def __init__(self, in_channels, output_channels, kernel_shape=(1, 1, 1),
                 stride=(1, 1, 1), activation_fn=F.relu, use_batch_norm=True,
                 use_bias=False, name="unit_3d"):
        super().__init__()
        self._output_channels = output_channels
        self._kernel_shape = kernel_shape
        self._stride = stride
        self._use_batch_norm = use_batch_norm
        self._activation_fn = activation_fn
        self._use_bias = use_bias
        self.name = name

        self.conv3d = nn.Conv3d(
            in_channels=in_channels,
            out_channels=output_channels,
            kernel_size=kernel_shape,
            stride=stride,
            padding=0,
            bias=use_bias,
        )
        if use_batch_norm:
            self.bn = nn.BatchNorm3d(output_channels, eps=0.001, momentum=0.01)

    def compute_pad(self, dim, s):
        if s % self._stride[dim] == 0:
            return max(self._kernel_shape[dim] - self._stride[dim], 0)
        return max(self._kernel_shape[dim] - (s % self._stride[dim]), 0)

    def forward(self, x):
        _, _, t, h, w = x.size()
        pad_t = self.compute_pad(0, t)
        pad_h = self.compute_pad(1, h)
        pad_w = self.compute_pad(2, w)
        pad_t_f = pad_t // 2
        pad_t_b = pad_t - pad_t_f
        pad_h_f = pad_h // 2
        pad_h_b = pad_h - pad_h_f
        pad_w_f = pad_w // 2
        pad_w_b = pad_w - pad_w_f
        x = F.pad(x, (pad_w_f, pad_w_b, pad_h_f, pad_h_b, pad_t_f, pad_t_b))
        x = self.conv3d(x)
        if self._use_batch_norm:
            x = self.bn(x)
        if self._activation_fn is not None:
            x = self._activation_fn(x)
        return x


class InceptionModule(nn.Module):
    def __init__(self, in_channels, out_channels, name):
        super().__init__()
        self.b0 = Unit3D(in_channels, out_channels[0], kernel_shape=(1, 1, 1), name=name + "/Branch_0")
        self.b1a = Unit3D(in_channels, out_channels[1], kernel_shape=(1, 1, 1), name=name + "/Branch_1a")
        self.b1b = Unit3D(out_channels[1], out_channels[2], kernel_shape=(3, 3, 3), name=name + "/Branch_1b")
        self.b2a = Unit3D(in_channels, out_channels[3], kernel_shape=(1, 1, 1), name=name + "/Branch_2a")
        self.b2b = Unit3D(out_channels[3], out_channels[4], kernel_shape=(3, 3, 3), name=name + "/Branch_2b")
        self.b3a = MaxPool3dSamePadding(kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=0)
        self.b3b = Unit3D(in_channels, out_channels[5], kernel_shape=(1, 1, 1), name=name + "/Branch_3b")

    def forward(self, x):
        b0 = self.b0(x)
        b1 = self.b1b(self.b1a(x))
        b2 = self.b2b(self.b2a(x))
        b3 = self.b3b(self.b3a(x))
        return torch.cat([b0, b1, b2, b3], dim=1)


class InceptionI3d(nn.Module):
    VALID_ENDPOINTS = (
        "Conv3d_1a_7x7",
        "MaxPool3d_2a_3x3",
        "Conv3d_2b_1x1",
        "Conv3d_2c_3x3",
        "MaxPool3d_3a_3x3",
        "Mixed_3b",
        "Mixed_3c",
        "MaxPool3d_4a_3x3",
        "Mixed_4b",
        "Mixed_4c",
        "Mixed_4d",
        "Mixed_4e",
        "Mixed_4f",
        "MaxPool3d_5a_2x2",
        "Mixed_5b",
        "Mixed_5c",
    )

    def __init__(self, num_classes=9, in_channels=3, dropout_keep_prob=0.5):
        super().__init__()
        self.end_points = nn.ModuleDict()
        self.end_points["Conv3d_1a_7x7"] = Unit3D(in_channels, 64, kernel_shape=(7, 7, 7), stride=(2, 2, 2))
        self.end_points["MaxPool3d_2a_3x3"] = MaxPool3dSamePadding(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=0)
        self.end_points["Conv3d_2b_1x1"] = Unit3D(64, 64, kernel_shape=(1, 1, 1))
        self.end_points["Conv3d_2c_3x3"] = Unit3D(64, 192, kernel_shape=(3, 3, 3))
        self.end_points["MaxPool3d_3a_3x3"] = MaxPool3dSamePadding(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=0)
        self.end_points["Mixed_3b"] = InceptionModule(192, [64, 96, 128, 16, 32, 32], "Mixed_3b")
        self.end_points["Mixed_3c"] = InceptionModule(256, [128, 128, 192, 32, 96, 64], "Mixed_3c")
        self.end_points["MaxPool3d_4a_3x3"] = MaxPool3dSamePadding(kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=0)
        self.end_points["Mixed_4b"] = InceptionModule(480, [192, 96, 208, 16, 48, 64], "Mixed_4b")
        self.end_points["Mixed_4c"] = InceptionModule(512, [160, 112, 224, 24, 64, 64], "Mixed_4c")
        self.end_points["Mixed_4d"] = InceptionModule(512, [128, 128, 256, 24, 64, 64], "Mixed_4d")
        self.end_points["Mixed_4e"] = InceptionModule(512, [112, 144, 288, 32, 64, 64], "Mixed_4e")
        self.end_points["Mixed_4f"] = InceptionModule(528, [256, 160, 320, 32, 128, 128], "Mixed_4f")
        self.end_points["MaxPool3d_5a_2x2"] = MaxPool3dSamePadding(kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=0)
        self.end_points["Mixed_5b"] = InceptionModule(832, [256, 160, 320, 32, 128, 128], "Mixed_5b")
        self.end_points["Mixed_5c"] = InceptionModule(832, [384, 192, 384, 48, 128, 128], "Mixed_5c")

        # Adaptive pooling makes I3D work for 16x112x112 cached windows.
        self.avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(dropout_keep_prob)
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x):
        for end_point in self.VALID_ENDPOINTS:
            x = self.end_points[end_point](x)
        x = self.avg_pool(x).flatten(1)
        x = self.dropout(x)
        return self.classifier(x)


# =========================================================
# TRAIN / EVAL HELPERS
# =========================================================

def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_trial_f1):
    ckpt = {
        "epoch": epoch,
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "classes": classes,
        "label2id": label2id,
        "id2label": id2label,
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
        "best_val_trial_f1": best_val_trial_f1,
        "args": vars(args),
        "cache_config": CACHE_CFG,
    }
    torch.save(ckpt, path)


def compute_trial_metrics(y_true, probs, trial_ids):
    trial_prob = defaultdict(list)
    trial_label = {}

    for yt, pr, tid in zip(y_true, probs, trial_ids):
        trial_prob[tid].append(pr)
        trial_label[tid] = yt

    trial_true, trial_pred = [], []
    for tid in sorted(trial_prob.keys()):
        p = np.mean(np.stack(trial_prob[tid], axis=0), axis=0)
        trial_true.append(trial_label[tid])
        trial_pred.append(int(np.argmax(p)))

    acc = accuracy_score(trial_true, trial_pred)
    f1 = f1_score(trial_true, trial_pred, average="macro", zero_division=0)
    return acc, f1, trial_true, trial_pred


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []

    pbar = tqdm(loader, desc=f"train epoch {epoch}", leave=False)
    for batch in pbar:
        x = batch["video"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        preds = logits.argmax(dim=1)
        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())
        pbar.set_postfix(loss=f"{loss.item():.3f}")

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return avg_loss, acc, f1


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc="val"):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []
    all_probs = []
    all_trial_ids = []

    for batch in tqdm(loader, desc=desc, leave=False):
        x = batch["video"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        total_loss += loss.item() * y.size(0)
        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())
        all_probs.extend(probs.detach().cpu().numpy())
        all_trial_ids.extend(batch["trial_id"])

    avg_loss = total_loss / len(loader.dataset)
    win_acc = accuracy_score(y_true, y_pred)
    win_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    trial_acc, trial_f1, trial_true, trial_pred = compute_trial_metrics(y_true, all_probs, all_trial_ids)

    return {
        "loss": avg_loss,
        "window_acc": win_acc,
        "window_macro_f1": win_f1,
        "trial_acc": trial_acc,
        "trial_macro_f1": trial_f1,
        "window_true": y_true,
        "window_pred": y_pred,
        "trial_true": trial_true,
        "trial_pred": trial_pred,
    }


def append_metrics_csv(row):
    write_header = not os.path.exists(METRICS_CSV)
    with open(METRICS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# =========================================================
# MODEL / OPTIMIZER / RESUME
# =========================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
log_text(f"\nDevice: {device}")
if torch.cuda.is_available():
    log_text(f"Visible CUDA GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        log_text(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

model = InceptionI3d(num_classes=len(classes), in_channels=3).to(device)
if torch.cuda.is_available() and torch.cuda.device_count() > 1 and not args.no_dataparallel:
    model = nn.DataParallel(model)
    log_text(f"Using DataParallel on GPUs: {list(range(torch.cuda.device_count()))}")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

start_epoch = 1
best_val_trial_f1 = -1.0

if args.resume:
    if not os.path.exists(args.resume):
        raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
    ckpt = torch.load(args.resume, map_location=device)
    unwrap_model(model).load_state_dict(ckpt["model"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    if ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best_val_trial_f1 = float(ckpt.get("best_val_trial_f1", -1.0))
    log_text(f"\nResumed from: {args.resume}")
    log_text(f"Start epoch: {start_epoch}")
    log_text(f"Best val trial Macro F1 so far: {best_val_trial_f1:.4f}")

log_text("\nTraining input: cached webcam face-window tensors")
log_text(f"clip_len={args.clip_len}, frame_size={args.frame_size}, window_sec={args.window_sec}, stride_sec={args.stride_sec}")


# =========================================================
# TRAINING LOOP
# =========================================================

for epoch in range(start_epoch, args.epochs + 1):
    log_text(f"\nEpoch {epoch}/{args.epochs}")

    tr_loss, tr_acc, tr_f1 = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
    val = evaluate(model, val_loader, criterion, device, desc="val")
    lr = optimizer.param_groups[0]["lr"]
    scheduler.step()

    row = {
        "epoch": epoch,
        "lr": lr,
        "train_loss": round(tr_loss, 6),
        "train_window_acc": round(tr_acc, 6),
        "train_window_macro_f1": round(tr_f1, 6),
        "val_loss": round(val["loss"], 6),
        "val_window_acc": round(val["window_acc"], 6),
        "val_window_macro_f1": round(val["window_macro_f1"], 6),
        "val_trial_acc": round(val["trial_acc"], 6),
        "val_trial_macro_f1": round(val["trial_macro_f1"], 6),
        "best_val_trial_macro_f1": round(max(best_val_trial_f1, val["trial_macro_f1"]), 6),
        "best_epoch": epoch if val["trial_macro_f1"] > best_val_trial_f1 else "",
    }
    append_metrics_csv(row)

    log_text(f"Train Window Loss: {tr_loss:.4f} | Acc: {tr_acc:.4f} | Macro F1: {tr_f1:.4f}")
    log_text(f"Val   Window Loss: {val['loss']:.4f} | Acc: {val['window_acc']:.4f} | Macro F1: {val['window_macro_f1']:.4f}")
    log_text(f"Val   Trial  Acc : {val['trial_acc']:.4f} | Macro F1: {val['trial_macro_f1']:.4f} | LR: {lr:.2e}")

    save_checkpoint(LAST_CKPT, model, optimizer, scheduler, epoch, best_val_trial_f1)
    log_text(f"Saved last checkpoint: {LAST_CKPT}")

    if val["trial_macro_f1"] > best_val_trial_f1:
        best_val_trial_f1 = val["trial_macro_f1"]
        save_checkpoint(BEST_CKPT, model, optimizer, scheduler, epoch, best_val_trial_f1)
        log_text(f"Saved best model: {BEST_CKPT}")


# =========================================================
# FINAL TEST EVALUATION
# =========================================================

log_text("\n" + "=" * 70)
log_text("FINAL TEST EVALUATION USING BEST CHECKPOINT")
log_text("=" * 70)

if os.path.exists(BEST_CKPT):
    ckpt = torch.load(BEST_CKPT, map_location=device)
    unwrap_model(model).load_state_dict(ckpt["model"], strict=True)
    log_text(f"Loaded best checkpoint from epoch {ckpt['epoch']} with best val trial F1 {ckpt['best_val_trial_f1']:.4f}")
else:
    log_text("[WARN] Best checkpoint not found. Evaluating current model.")
    ckpt = {"epoch": args.epochs, "best_val_trial_f1": best_val_trial_f1}

test = evaluate(model, test_loader, criterion, device, desc="test")

log_text(f"Test Window Loss: {test['loss']:.4f}")
log_text(f"Test Window Acc : {test['window_acc']:.4f}")
log_text(f"Test Window F1  : {test['window_macro_f1']:.4f}")
log_text(f"Test Trial Acc  : {test['trial_acc']:.4f}")
log_text(f"Test Trial F1   : {test['trial_macro_f1']:.4f}")

win_report = classification_report(test["window_true"], test["window_pred"], target_names=classes, zero_division=0)
trial_report = classification_report(test["trial_true"], test["trial_pred"], target_names=classes, zero_division=0)
win_cm = confusion_matrix(test["window_true"], test["window_pred"])
trial_cm = confusion_matrix(test["trial_true"], test["trial_pred"])

log_text("\nWindow-level Classification Report:")
log_text(win_report)
log_text("\nTrial-level Classification Report:")
log_text(trial_report)
log_text("\nWindow-level Confusion Matrix:")
log_text(win_cm)
log_text("\nTrial-level Confusion Matrix:")
log_text(trial_cm)

with open(os.path.join(args.out_dir, "test_window_classification_report.txt"), "w") as f:
    f.write(win_report)
with open(os.path.join(args.out_dir, "test_trial_classification_report.txt"), "w") as f:
    f.write(trial_report)

np.save(os.path.join(args.out_dir, "test_window_y_true.npy"), np.array(test["window_true"]))
np.save(os.path.join(args.out_dir, "test_window_y_pred.npy"), np.array(test["window_pred"]))
np.save(os.path.join(args.out_dir, "test_trial_y_true.npy"), np.array(test["trial_true"]))
np.save(os.path.join(args.out_dir, "test_trial_y_pred.npy"), np.array(test["trial_pred"]))
np.save(os.path.join(args.out_dir, "test_window_confusion_matrix.npy"), win_cm)
np.save(os.path.join(args.out_dir, "test_trial_confusion_matrix.npy"), trial_cm)

log_text("\nSaved files:")
log_text(f"Best checkpoint : {BEST_CKPT}")
log_text(f"Last checkpoint : {LAST_CKPT}")
log_text(f"Metrics CSV     : {METRICS_CSV}")
log_text(f"Training log    : {LOG_PATH}")
