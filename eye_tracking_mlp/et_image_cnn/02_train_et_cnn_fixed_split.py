#!/usr/bin/env python3
"""
Train a small CNN + temporal mean pooling model on raw et.npy eye-image clips.
Fixed subject-disjoint split: 25 train / 6 val / 6 test.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

CACHE_ROOT = Path("/path/to/work_dir/et_image_cnn_cache/session_A")
RESULTS_ROOT = Path("/path/to/work_dir/et_image_cnn_results/session_A_fixed_split")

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
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(1)  # T,1,H,W
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


class FrameCNN(nn.Module):
    def __init__(self, emb_dim=128, num_classes=9):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(nn.Linear(64, emb_dim), nn.ReLU(), nn.Dropout(0.3))
        self.cls = nn.Linear(emb_dim, num_classes)

    def forward(self, x, return_embedding=False):
        # x: B,T,1,H,W
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        feat = self.cnn(x).reshape(B * T, 64)
        feat = self.proj(feat).reshape(B, T, -1)
        emb = feat.mean(dim=1)
        logits = self.cls(emb)
        if return_embedding:
            return logits, emb
        return logits


def fixed_subject_split(subject_ids, seed=42):
    rng = np.random.RandomState(seed)
    subject_ids = np.array(sorted(subject_ids))
    rng.shuffle(subject_ids)
    n_test, n_val = 6, 6
    n_train = len(subject_ids) - n_val - n_test
    return subject_ids[:n_train], subject_ids[n_train:n_train + n_val], subject_ids[n_train + n_val:]


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            pred = torch.argmax(logits, dim=1).cpu().numpy()
            y_true.extend(y.numpy().tolist())
            y_pred.extend(pred.tolist())
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def train(seed=42, epochs=20, batch_size=32, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)

    files = sorted(CACHE_ROOT.glob("subject_*.npz"))
    if len(files) == 0:
        raise RuntimeError(f"No cache files found in {CACHE_ROOT}. Run 01_build first.")

    subject_ids = [f.stem.replace("subject_", "") for f in files]
    train_subjects, val_subjects, test_subjects = fixed_subject_split(subject_ids, seed=seed)

    def select_files(subs):
        subs = set(subs)
        return [f for f in files if f.stem.replace("subject_", "") in subs]

    train_files = select_files(train_subjects)
    val_files = select_files(val_subjects)
    test_files = select_files(test_subjects)

    print("Train subjects:", train_subjects)
    print("Val subjects  :", val_subjects)
    print("Test subjects :", test_subjects)

    train_ds, val_ds, test_ds = ETCachedDataset(train_files), ETCachedDataset(val_files), ETCachedDataset(test_files)
    print("Train samples:", len(train_ds))
    print("Val samples  :", len(val_ds))
    print("Test samples :", len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = FrameCNN(emb_dim=128, num_classes=9).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_f1, best_state = -1, None
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val_metrics = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:03d}/{epochs} loss={np.mean(losses):.4f} val_acc={val_metrics['accuracy']:.4f} val_mf1={val_metrics['macro_f1']:.4f}")
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, device)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    summary = {
        "method": "ET_Image_CNN_TemporalMeanPool",
        "session": "A",
        "split": "fixed_subject_disjoint",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_subjects": train_subjects.tolist(),
        "val_subjects": val_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
        "n_train_samples": len(train_ds),
        "n_val_samples": len(val_ds),
        "n_test_samples": len(test_ds),
        "best_val_macro_f1": float(best_val_f1),
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
    }
    with open(RESULTS_ROOT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(RESULTS_ROOT / "classification_report.txt", "w") as f:
        f.write(classification_report(test_metrics["y_true"], test_metrics["y_pred"], target_names=EMOTIONS, zero_division=0))
    cm = confusion_matrix(test_metrics["y_true"], test_metrics["y_pred"], labels=list(range(9)))
    pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).to_csv(RESULTS_ROOT / "confusion_matrix.csv")
    pd.DataFrame([summary]).to_csv(RESULTS_ROOT / "ET_IMAGE_CNN_FIXED_SPLIT_RESULTS.csv", index=False)
    torch.save(model.state_dict(), RESULTS_ROOT / "best_et_cnn.pt")

    print("\nDONE")
    print("Test Accuracy :", test_metrics["accuracy"])
    print("Test Macro-F1 :", test_metrics["macro_f1"])
    print("Saved to:", RESULTS_ROOT)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
