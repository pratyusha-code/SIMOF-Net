#!/usr/bin/env python3
"""
Adaptive fusion training: cached webcam face windows + synchronized sensor/stat metadata features.

Uses cached face windows from 02 and the original prepared subject folders for sensor .npy files.
For every cached window, it reads the sidecar JSON start_sec/end_sec and extracts statistics from sensor arrays.

Default sensor files intentionally skip et.npy because it is high-dimensional and often makes huge metadata files.
You can add it later after fixing metadata separately.

Fusion design:
  face branch: small 3D CNN -> face feature
  sensor branch: MLP over per-window sensor stats -> sensor feature
  adaptive gate: predicts 2 weights [face_weight, sensor_weight]
  fused feature = face_weight * face_feature + sensor_weight * sensor_feature
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


EMOTIONS = ["Amused", "Angry", "Awe", "Content", "Disgust", "Excited", "Fear", "Neutral", "Sadness"]
DEFAULT_SENSOR_FILES = [
    "ecg.npy", "eda.npy", "gaze.npy", "imu_right.npy", "intensity.npy",
    "ppg_ear.npy", "ppg_nose.npy", "pupils.npy", "rr.npy"
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_root", required=True, type=Path, help="Cached face windows from 02")
    p.add_argument("--prepared_root", required=True, type=Path, help="prepared_emotion_only_with_metadata_all_subjects")
    p.add_argument("--out_dir", required=True, type=Path)
    p.add_argument("--sensor_files", nargs="*", default=DEFAULT_SENSOR_FILES)
    p.add_argument("--sensor_fps", default=90.0, type=float)
    p.add_argument("--max_sensor_dims", default=32, type=int, help="Cap channels per sensor after flattening")
    p.add_argument("--epochs", default=60, type=int)
    p.add_argument("--batch_size", default=16, type=int)
    p.add_argument("--lr", default=1e-4, type=float)
    p.add_argument("--weight_decay", default=1e-4, type=float)
    p.add_argument("--num_workers", default=4, type=int)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--patience", default=15, type=int)
    p.add_argument("--train_subjects", nargs="*", default=None)
    p.add_argument("--val_subjects", nargs="*", default=None)
    p.add_argument("--test_subjects", nargs="*", default=None)
    p.add_argument("--val_frac", default=0.15, type=float)
    p.add_argument("--test_frac", default=0.15, type=float)
    p.add_argument("--clip_len", default=16, type=int)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--cache_sensor_features", action="store_true",
                   help="Save extracted feature vectors beside each window as *_sensorfeat.npy")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def norm_subject(s: str):
    return s if s.startswith("subject_") else f"subject_{s.zfill(3)}"


def collect_samples(cache_root: Path):
    samples = []
    for npy in sorted(cache_root.glob("subject_*/video_*/*.npy")):
        subject = npy.parts[-3]
        emotion = npy.parts[-2].replace("video_", "")
        if emotion not in EMOTIONS:
            continue
        meta = npy.with_suffix(".json")
        if not meta.exists():
            continue
        samples.append({"path": npy, "meta": meta, "subject": subject, "emotion": emotion})
    if not samples:
        raise RuntimeError(f"No cached windows with JSON found under {cache_root}")
    return samples


def make_subject_split(samples, args):
    subjects = sorted(set(s["subject"] for s in samples))
    if args.train_subjects or args.val_subjects or args.test_subjects:
        train = [norm_subject(s) for s in (args.train_subjects or [])]
        val = [norm_subject(s) for s in (args.val_subjects or [])]
        test = [norm_subject(s) for s in (args.test_subjects or [])]
        if not train:
            train = [s for s in subjects if s not in set(val + test)]
        return train, val, test
    rng = random.Random(args.seed)
    rng.shuffle(subjects)
    n = len(subjects)
    n_test = max(1, int(round(n * args.test_frac)))
    n_val = max(1, int(round(n * args.val_frac)))
    test = subjects[:n_test]
    val = subjects[n_test:n_test + n_val]
    train = subjects[n_test + n_val:]
    return train, val, test


def emotion_dir(prepared_root: Path, subject: str, emotion: str) -> Path:
    candidates = [
        prepared_root / subject / "emotion_only" / f"video_{emotion}",
        prepared_root / subject / f"video_{emotion}",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def safe_window_stats(arr: np.ndarray, start_sec: float, end_sec: float, fps: float, max_dims: int) -> np.ndarray:
    """Extract mean/std/min/max/median from a time window. Handles 1D/2D/moderate arrays."""
    if arr is None or arr.size == 0:
        return np.zeros(max_dims * 5, dtype=np.float32)
    arr = np.asarray(arr)
    # Assume first dimension is time. Flatten non-time dims.
    if arr.ndim == 1:
        arr2 = arr.reshape(-1, 1)
    else:
        arr2 = arr.reshape(arr.shape[0], -1)
    if arr2.shape[1] > max_dims:
        arr2 = arr2[:, :max_dims]
    else:
        pad = max_dims - arr2.shape[1]
        if pad > 0:
            arr2 = np.pad(arr2, ((0, 0), (0, pad)), mode="constant")

    s = max(0, int(round(start_sec * fps)))
    e = min(arr2.shape[0], max(s + 1, int(round(end_sec * fps))))
    win = arr2[s:e]
    if win.size == 0:
        return np.zeros(max_dims * 5, dtype=np.float32)
    win = win.astype(np.float32)
    win = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0)
    feats = np.concatenate([
        win.mean(axis=0),
        win.std(axis=0),
        win.min(axis=0),
        win.max(axis=0),
        np.median(win, axis=0),
    ], axis=0)
    return feats.astype(np.float32)


class FusionDataset(Dataset):
    def __init__(self, samples, label2idx: Dict[str, int], prepared_root: Path, sensor_files: List[str],
                 sensor_fps: float, max_sensor_dims: int, clip_len: int, train=False, cache_sensor_features=False):
        self.samples = samples
        self.label2idx = label2idx
        self.prepared_root = prepared_root
        self.sensor_files = sensor_files
        self.sensor_fps = sensor_fps
        self.max_sensor_dims = max_sensor_dims
        self.clip_len = clip_len
        self.train = train
        self.cache_sensor_features = cache_sensor_features
        self.sensor_feat_dim = len(sensor_files) * max_sensor_dims * 5

    def __len__(self):
        return len(self.samples)

    def load_face(self, path: Path):
        x = np.asarray(np.load(path, mmap_mode="r"))
        if x.shape[1] != self.clip_len:
            ids = np.linspace(0, x.shape[1] - 1, self.clip_len).round().astype(int)
            x = x[:, ids]
        x = torch.from_numpy(x.copy()).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        x = (x - mean) / std
        if self.train and random.random() < 0.5:
            x = torch.flip(x, dims=[3])
        return x

    def load_sensor_features(self, sample):
        feat_path = sample["path"].with_name(sample["path"].stem + "_sensorfeat.npy")
        if feat_path.exists():
            f = np.load(feat_path).astype(np.float32)
            if f.shape[0] == self.sensor_feat_dim:
                return torch.from_numpy(f)

        meta = json.loads(sample["meta"].read_text())
        start_sec = float(meta.get("start_sec", 0.0))
        end_sec = float(meta.get("end_sec", start_sec + 4.0))
        edir = emotion_dir(self.prepared_root, sample["subject"], sample["emotion"])

        feats = []
        for sf in self.sensor_files:
            sp = edir / sf
            if not sp.exists():
                feats.append(np.zeros(self.max_sensor_dims * 5, dtype=np.float32))
                continue
            try:
                arr = np.load(sp, mmap_mode="r")
                feats.append(safe_window_stats(arr, start_sec, end_sec, self.sensor_fps, self.max_sensor_dims))
            except Exception:
                feats.append(np.zeros(self.max_sensor_dims * 5, dtype=np.float32))
        f = np.concatenate(feats, axis=0).astype(np.float32)
        f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
        if self.cache_sensor_features:
            np.save(feat_path, f)
        return torch.from_numpy(f)

    def __getitem__(self, idx):
        s = self.samples[idx]
        face = self.load_face(s["path"])
        sensor = self.load_sensor_features(s)
        y = torch.tensor(self.label2idx[s["emotion"]], dtype=torch.long)
        return face, sensor, y


class FaceEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            nn.Conv3d(32, 64, 3, stride=(1, 2, 2), padding=1, bias=False),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.Conv3d(64, 128, 3, stride=(2, 2, 2), padding=1, bias=False),
            nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.Conv3d(128, out_dim, 3, stride=(2, 2, 2), padding=1, bias=False),
            nn.BatchNorm3d(out_dim), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d(1),
        )
    def forward(self, x):
        return self.net(x).flatten(1)


class AdaptiveFusionNet(nn.Module):
    def __init__(self, sensor_dim, num_classes, feat_dim=256):
        super().__init__()
        self.face = FaceEncoder(feat_dim)
        self.sensor = nn.Sequential(
            nn.LayerNorm(sensor_dim),
            nn.Linear(sensor_dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.25),
            nn.Linear(512, feat_dim), nn.ReLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 2)
        )
        self.cls = nn.Sequential(nn.Dropout(0.35), nn.Linear(feat_dim, num_classes))

    def forward(self, face_x, sensor_x, return_gate=False):
        f = self.face(face_x)
        s = self.sensor(sensor_x)
        w = torch.softmax(self.gate(torch.cat([f, s], dim=1)), dim=1)
        z = w[:, 0:1] * f + w[:, 1:2] * s
        logits = self.cls(z)
        if return_gate:
            return logits, w
        return logits


def class_weights(samples, label2idx):
    counts = np.zeros(len(label2idx), dtype=np.float32)
    for s in samples:
        counts[label2idx[s["emotion"]]] += 1
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, optimizer, scaler, criterion, device, train, amp):
    model.train(train)
    losses, ys, ps, gates = [], [], [], []
    for face, sensor, y in tqdm(loader, leave=False):
        face = face.to(device, non_blocking=True)
        sensor = sensor.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=amp):
                logits, w = model(face, sensor, return_gate=True)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        losses.append(loss.item() * y.size(0))
        ys.extend(y.detach().cpu().tolist())
        ps.extend(logits.argmax(1).detach().cpu().tolist())
        gates.append(w.detach().cpu().numpy())
    gates = np.concatenate(gates, axis=0) if gates else np.zeros((0, 2))
    return {
        "loss": sum(losses) / max(1, len(loader.dataset)),
        "acc": accuracy_score(ys, ps),
        "macro_f1": f1_score(ys, ps, average="macro", zero_division=0),
        "y_true": ys,
        "y_pred": ps,
        "gate_mean": gates.mean(axis=0).tolist() if len(gates) else [0.0, 0.0],
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Sensor files: {args.sensor_files}")

    samples = collect_samples(args.cache_root)
    label2idx = {e: i for i, e in enumerate(EMOTIONS)}
    idx2label = {i: e for e, i in label2idx.items()}
    train_subj, val_subj, test_subj = make_subject_split(samples, args)
    (args.out_dir / "split_subjects.json").write_text(json.dumps({"train_subjects": train_subj, "val_subjects": val_subj, "test_subjects": test_subj}, indent=2))
    (args.out_dir / "label2idx.json").write_text(json.dumps(label2idx, indent=2))
    (args.out_dir / "sensor_files.json").write_text(json.dumps(args.sensor_files, indent=2))

    train_samples = [s for s in samples if s["subject"] in train_subj]
    val_samples = [s for s in samples if s["subject"] in val_subj]
    test_samples = [s for s in samples if s["subject"] in test_subj]
    print(f"Samples: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    train_ds = FusionDataset(train_samples, label2idx, args.prepared_root, args.sensor_files, args.sensor_fps, args.max_sensor_dims, args.clip_len, train=True, cache_sensor_features=args.cache_sensor_features)
    val_ds = FusionDataset(val_samples, label2idx, args.prepared_root, args.sensor_files, args.sensor_fps, args.max_sensor_dims, args.clip_len, train=False, cache_sensor_features=args.cache_sensor_features)
    test_ds = FusionDataset(test_samples, label2idx, args.prepared_root, args.sensor_files, args.sensor_fps, args.max_sensor_dims, args.clip_len, train=False, cache_sensor_features=args.cache_sensor_features)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = AdaptiveFusionNet(sensor_dim=train_ds.sensor_feat_dim, num_classes=len(label2idx)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_samples, label2idx).to(device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_f1, bad = -1, 0
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, scaler, criterion, device, True, args.amp)
        va = run_epoch(model, val_loader, optimizer, scaler, criterion, device, False, args.amp)
        scheduler.step()
        print(
            f"Epoch {epoch:03d} | train loss {tr['loss']:.4f} f1 {tr['macro_f1']:.4f} "
            f"gate(face,sensor)={tr['gate_mean']} | val loss {va['loss']:.4f} acc {va['acc']:.4f} "
            f"f1 {va['macro_f1']:.4f} gate={va['gate_mean']}"
        )
        if va["macro_f1"] > best_f1:
            best_f1 = va["macro_f1"]
            bad = 0
            torch.save({"model": model.state_dict(), "label2idx": label2idx, "args": vars(args), "best_val_macro_f1": best_f1}, args.out_dir / "best_model.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping after {args.patience} non-improving epochs.")
                break

    print("\nLoading best checkpoint for test evaluation...")
    ckpt = torch.load(args.out_dir / "best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    te = run_epoch(model, test_loader, optimizer, scaler, criterion, device, False, args.amp)
    names = [idx2label[i] for i in range(len(idx2label))]
    report = classification_report(te["y_true"], te["y_pred"], target_names=names, digits=4, zero_division=0)
    cm = confusion_matrix(te["y_true"], te["y_pred"], labels=list(range(len(names))))
    np.save(args.out_dir / "confusion_matrix.npy", cm)
    (args.out_dir / "test_report.txt").write_text(
        f"Best Val Macro F1: {best_f1:.4f}\nTest Loss: {te['loss']:.4f}\nTest Accuracy: {te['acc']:.4f}\nTest Macro F1: {te['macro_f1']:.4f}\nMean Gate [face, sensor]: {te['gate_mean']}\n\n{report}\n"
    )
    print("\n================ TEST RESULTS ================")
    print(f"Best Validation Macro F1: {best_f1:.4f}")
    print(f"Test Loss     : {te['loss']:.4f}")
    print(f"Test Accuracy : {te['acc']:.4f}")
    print(f"Test Macro F1 : {te['macro_f1']:.4f}")
    print(f"Mean adaptive gate [face, sensor]: {te['gate_mean']}")
    print(report)


if __name__ == "__main__":
    main()
