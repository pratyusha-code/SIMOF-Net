#!/usr/bin/env python3
"""
Extract subject/emotion-level CNN embeddings from the trained ET image CNN.

This averages clip embeddings per (subject, emotion), producing one 128-D vector
per subject-emotion pair, aligned with the Table-8 paper feature rows.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

CACHE_ROOT = Path("/path/to/work_dir/et_image_cnn_cache/session_A")
MODEL_PATH = Path("/path/to/work_dir/et_image_cnn_results/session_A_fixed_split/best_et_cnn.pt")
OUT_ROOT = Path("/path/to/work_dir/et_image_cnn_embeddings/session_A")

EMOTIONS = ["Amused", "Angry", "Awe", "Content", "Disgust", "Excited", "Fear", "Neutral", "Sadness"]


class ETCachedDataset(Dataset):
    def __init__(self, subject_files):
        clips, labels, subjects = [], [], []
        for f in subject_files:
            d = np.load(f, allow_pickle=True)
            clips.append(d["clips"])
            labels.append(d["labels"])
            subjects.extend([str(x) for x in d["subject"]])
        self.clips = np.concatenate(clips, axis=0)
        self.labels = np.concatenate(labels, axis=0).astype(np.int64)
        self.subjects = np.array(subjects)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.clips[idx].astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        sid = self.subjects[idx]
        return x, y, sid


class FrameCNN(nn.Module):
    def __init__(self, emb_dim=128, num_classes=9):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(nn.Linear(64, emb_dim), nn.ReLU(), nn.Dropout(0.3))
        self.cls = nn.Linear(emb_dim, num_classes)

    def forward(self, x, return_embedding=False):
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        feat = self.cnn(x).reshape(B * T, 64)
        feat = self.proj(feat).reshape(B, T, -1)
        emb = feat.mean(dim=1)
        logits = self.cls(emb)
        if return_embedding:
            return logits, emb
        return logits


def main():
    files = sorted(CACHE_ROOT.glob("subject_*.npz"))
    if len(files) == 0:
        raise RuntimeError(f"No cache files found in {CACHE_ROOT}")
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Missing trained model: {MODEL_PATH}")

    ds = ETCachedDataset(files)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FrameCNN(emb_dim=128, num_classes=9).to(device)
    state = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    emb_by_key = {}

    with torch.no_grad():
        for x, y, sid in loader:
            x = x.to(device)
            _, emb = model(x, return_embedding=True)
            emb = emb.cpu().numpy()
            y = y.numpy()
            for evec, label, subject in zip(emb, y, sid):
                key = (str(subject), int(label))
                emb_by_key.setdefault(key, []).append(evec)

    subjects = sorted({k[0] for k in emb_by_key.keys()})
    X, y, groups = [], [], []

    for sid in subjects:
        for label in range(9):
            key = (sid, label)
            if key not in emb_by_key:
                continue
            X.append(np.mean(np.stack(emb_by_key[key], axis=0), axis=0))
            y.append(label)
            groups.append(sid)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    groups = np.asarray(groups)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = OUT_ROOT / "et_cnn_embeddings.npz"
    np.savez_compressed(out_path, X=X, y=y, groups=groups, emotions=np.array(EMOTIONS))

    summary = {"n_samples": int(len(y)), "n_features": int(X.shape[1]), "n_subjects": int(len(set(groups))), "path": str(out_path)}
    with open(OUT_ROOT / "embedding_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved:", out_path)
    print(summary)


if __name__ == "__main__":
    main()
