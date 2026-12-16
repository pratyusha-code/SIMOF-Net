#!/usr/bin/env python3
"""
03_train_metadata_cnn.py

Train a compact 1D CNN on metadata windows saved by:
  02_prepare_metadata_windows_all_subjects.py

Input NPZ keys:
  X:        (N, C, T), float32
  y:        (N,), int64
  subjects: (N,), str

Subject-wise split:
  default test subjects = last 20% of sorted subjects
  default val subjects  = previous 20% of remaining sorted subjects
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm.auto import tqdm


class MetadataDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MetadataCNN(nn.Module):
    def __init__(self, in_channels, num_classes, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),

            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        return self.head(self.net(x))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def subject_split(subjects, val_frac=0.2, test_frac=0.2, seed=42):
    unique = sorted(set(subjects.tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n = len(unique)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))
    test_subj = set(unique[:n_test])
    val_subj = set(unique[n_test:n_test + n_val])
    train_subj = set(unique[n_test + n_val:])
    return train_subj, val_subj, test_subj


def make_loader(X, y, idx, batch_size, shuffle):
    ds = MetadataDataset(X[idx], y[idx])
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=2, pin_memory=True)


def run_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses, preds, gts = [], [], []
    for xb, yb in tqdm(loader, leave=False):
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        preds.extend(logits.argmax(1).detach().cpu().numpy().tolist())
        gts.extend(yb.detach().cpu().numpy().tolist())
    return np.mean(losses), accuracy_score(gts, preds), f1_score(gts, preds, average="macro", zero_division=0)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses, preds, gts = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        losses.append(float(loss.item()))
        preds.extend(logits.argmax(1).cpu().numpy().tolist())
        gts.extend(yb.cpu().numpy().tolist())
    return np.mean(losses), accuracy_score(gts, preds), f1_score(gts, preds, average="macro", zero_division=0), np.array(gts), np.array(preds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--test_frac", type=float, default=0.2)
    p.add_argument("--dropout", type=float, default=0.3)
    args = p.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.npz, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    subjects = data["subjects"].astype(str)
    label_order = data["label_order"].astype(str).tolist() if "label_order" in data else [str(i) for i in sorted(set(y.tolist()))]

    print(f"Loaded X: {X.shape}")
    print(f"Loaded y: {y.shape}")
    print(f"Subjects: {len(set(subjects.tolist()))}")

    train_subj, val_subj, test_subj = subject_split(subjects, args.val_frac, args.test_frac, args.seed)
    train_idx = np.array([s in train_subj for s in subjects])
    val_idx = np.array([s in val_subj for s in subjects])
    test_idx = np.array([s in test_subj for s in subjects])

    # Normalize using train split only, channel-wise across windows and time.
    mean = X[train_idx].mean(axis=(0, 2), keepdims=True)
    std = X[train_idx].std(axis=(0, 2), keepdims=True)
    std[std < 1e-6] = 1.0
    X = (X - mean) / std

    split_info = {
        "train_subjects": sorted(train_subj),
        "val_subjects": sorted(val_subj),
        "test_subjects": sorted(test_subj),
        "n_train": int(train_idx.sum()),
        "n_val": int(val_idx.sum()),
        "n_test": int(test_idx.sum()),
        "X_shape": list(X.shape),
        "label_order": label_order,
    }
    with open(out_dir / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)

    train_loader = make_loader(X, y, train_idx, args.batch_size, True)
    val_loader = make_loader(X, y, val_idx, args.batch_size, False)
    test_loader = make_loader(X, y, test_idx, args.batch_size, False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MetadataCNN(in_channels=X.shape[1], num_classes=len(label_order), dropout=args.dropout).to(device)

    counts = np.bincount(y[train_idx], minlength=len(label_order)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_f1 = -1.0
    best_epoch = -1
    no_improve = 0
    history = []
    ckpt_path = out_dir / "best_metadata_cnn.pt"

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, va_f1, _, _ = evaluate(model, val_loader, criterion, device)
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "train_macro_f1": tr_f1, "val_loss": va_loss, "val_acc": va_acc, "val_macro_f1": va_f1}
        history.append(row)
        print(f"Epoch {epoch:03d} | train f1 {tr_f1:.4f} acc {tr_acc:.4f} | val f1 {va_f1:.4f} acc {va_acc:.4f}")

        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_epoch = epoch
            no_improve = 0
            torch.save({"model": model.state_dict(), "args": vars(args), "label_order": label_order, "mean": mean, "std": std}, ckpt_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping after {args.patience} non-improving epochs.")
                break

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    te_loss, te_acc, te_f1, gts, preds = evaluate(model, test_loader, criterion, device)

    report = classification_report(gts, preds, target_names=label_order, zero_division=0, digits=4)
    cm = confusion_matrix(gts, preds, labels=list(range(len(label_order))))

    results = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": float(best_val_f1),
        "test_loss": float(te_loss),
        "test_accuracy": float(te_acc),
        "test_macro_f1": float(te_f1),
        "classification_report": report,
    }
    with open(out_dir / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    np.savetxt(out_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")

    print("\n================ TEST RESULTS ================")
    print(f"Best Validation Epoch: {best_epoch}")
    print(f"Best Validation Macro F1: {best_val_f1:.4f}")
    print(f"Test Loss     : {te_loss:.4f}")
    print(f"Test Accuracy : {te_acc:.4f}")
    print(f"Test Macro F1 : {te_f1:.4f}")
    print("\nClassification Report:")
    print(report)
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
