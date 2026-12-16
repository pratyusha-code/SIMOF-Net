#!/usr/bin/env python3
"""
Train metadata-only 1D CNN for egoEMOTION metadata windows.

Expected data structure:
  DATA_ROOT/subject_005/video_Amused/*.npy
  DATA_ROOT/subject_005/video_Angry/*.npy
  ...

Each .npy should be shape:
  (channels, time), e.g. (16, 128)

Example:
  python train_metadata_cnn_all_subjects.py \
    --data_root /path/to/work_dir/metadata_windows_all_subjects \
    --epochs 50 \
    --batch_size 64 \
    --lr 1e-3 \
    --seed 42
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from tqdm.auto import tqdm


EMOTIONS = [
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="metadata_cnn_runs")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--val_subject_ratio", type=float, default=0.15)
    parser.add_argument("--test_subject_ratio", type=float, default=0.15)
    parser.add_argument("--input_channels", type=int, default=16)
    parser.add_argument("--input_len", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--balanced_loss", action="store_true",
                        help="Use class-weighted cross entropy based on training set counts")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def emotion_from_dirname(name: str) -> str:
    return name.replace("video_", "")


def collect_samples(data_root: Path) -> Tuple[List[Tuple[Path, int, str]], Dict[str, int]]:
    label2id = {e: i for i, e in enumerate(EMOTIONS)}
    samples = []

    subject_dirs = sorted([p for p in data_root.iterdir() if p.is_dir() and p.name.startswith("subject_")])
    if not subject_dirs:
        raise RuntimeError(f"No subject_* folders found inside {data_root}")

    for subject_dir in subject_dirs:
        for emotion_dir in sorted(subject_dir.glob("video_*")):
            if not emotion_dir.is_dir():
                continue
            emotion = emotion_from_dirname(emotion_dir.name)
            if emotion not in label2id:
                print(f"[WARN] Unknown emotion folder skipped: {emotion_dir}")
                continue
            label = label2id[emotion]
            for f in sorted(emotion_dir.glob("*.npy")):
                samples.append((f, label, subject_dir.name))

    if not samples:
        raise RuntimeError(f"No .npy samples found inside {data_root}")

    return samples, label2id


def split_by_subject(samples, val_ratio: float, test_ratio: float, seed: int):
    subjects = sorted(list(set(s for _, _, s in samples)))
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))

    test_subjects = set(subjects[:n_test])
    val_subjects = set(subjects[n_test:n_test + n_val])
    train_subjects = set(subjects[n_test + n_val:])

    train = [x for x in samples if x[2] in train_subjects]
    val = [x for x in samples if x[2] in val_subjects]
    test = [x for x in samples if x[2] in test_subjects]

    return train, val, test, sorted(train_subjects), sorted(val_subjects), sorted(test_subjects)


class MetadataWindowDataset(Dataset):
    def __init__(self, samples, input_channels=16, input_len=128):
        self.samples = samples
        self.input_channels = input_channels
        self.input_len = input_len

    def __len__(self):
        return len(self.samples)

    def _fix_shape(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)

        if x.ndim == 1:
            x = x[None, :]
        elif x.ndim != 2:
            x = x.reshape(x.shape[0], -1)

        # Expected channels-first: (C, T)
        # If it looks like (T, C), transpose.
        if x.shape[0] != self.input_channels and x.shape[1] == self.input_channels:
            x = x.T

        # Fix channel count if needed.
        c, t = x.shape
        if c < self.input_channels:
            pad = np.zeros((self.input_channels - c, t), dtype=np.float32)
            x = np.concatenate([x, pad], axis=0)
        elif c > self.input_channels:
            x = x[:self.input_channels]

        # Fix time length if needed by interpolation.
        c, t = x.shape
        if t != self.input_len:
            old_x = np.linspace(0.0, 1.0, t, dtype=np.float32)
            new_x = np.linspace(0.0, 1.0, self.input_len, dtype=np.float32)
            out = np.empty((c, self.input_len), dtype=np.float32)
            for i in range(c):
                out[i] = np.interp(new_x, old_x, x[i]).astype(np.float32)
            x = out

        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x.astype(np.float32)

    def __getitem__(self, idx):
        path, label, subject = self.samples[idx]
        x = np.load(path, allow_pickle=False)
        x = self._fix_shape(x)
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.long)


class MetadataCNN(nn.Module):
    def __init__(self, input_channels=16, num_classes=9, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),

            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.net(x)
        return self.classifier(x)


def count_labels(samples, num_classes):
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, y, _ in samples:
        counts[y] += 1
    return counts


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    total_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(loader, leave=False, desc="train" if train else "eval")
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1).detach().cpu().numpy().tolist()
        labels = y.detach().cpu().numpy().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels)

    avg_loss = total_loss / max(1, len(loader.dataset))
    acc = accuracy_score(all_labels, all_preds) if all_labels else 0.0
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0) if all_labels else 0.0
    return avg_loss, acc, macro_f1, all_labels, all_preds


def main():
    args = parse_args()
    set_seed(args.seed)

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    samples, label2id = collect_samples(data_root)
    id2label = {v: k for k, v in label2id.items()}

    train_samples, val_samples, test_samples, train_subjects, val_subjects, test_subjects = split_by_subject(
        samples, args.val_subject_ratio, args.test_subject_ratio, args.seed
    )

    print(f"Total samples: {len(samples)}")
    print(f"Train samples: {len(train_samples)} | subjects: {train_subjects}")
    print(f"Val samples  : {len(val_samples)} | subjects: {val_subjects}")
    print(f"Test samples : {len(test_samples)} | subjects: {test_subjects}")
    print("Label mapping:", label2id)
    print("Train label counts:", count_labels(train_samples, len(label2id)).tolist())
    print("Val label counts  :", count_labels(val_samples, len(label2id)).tolist())
    print("Test label counts :", count_labels(test_samples, len(label2id)).tolist())

    train_ds = MetadataWindowDataset(train_samples, args.input_channels, args.input_len)
    val_ds = MetadataWindowDataset(val_samples, args.input_channels, args.input_len)
    test_ds = MetadataWindowDataset(test_samples, args.input_channels, args.input_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = MetadataCNN(args.input_channels, len(label2id), args.dropout).to(device)

    if args.balanced_loss:
        counts = count_labels(train_samples, len(label2id)).astype(np.float32)
        weights = counts.sum() / np.maximum(counts, 1.0)
        weights = weights / weights.mean()
        class_weights = torch.tensor(weights, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("Using class weights:", weights.tolist())
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    best_val_f1 = -1.0
    best_epoch = -1
    bad_epochs = 0
    history = []
    best_ckpt_path = output_dir / "best_metadata_cnn.pt"

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss, train_acc, train_f1, _, _ = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc, val_f1, val_y, val_pred = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(val_f1)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_macro_f1": train_f1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | Macro F1: {train_f1:.4f}")
        print(f"Val   Loss: {val_loss:.4f} | Acc: {val_acc:.4f} | Macro F1: {val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "args": vars(args),
                "label2id": label2id,
                "id2label": id2label,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "train_subjects": train_subjects,
                "val_subjects": val_subjects,
                "test_subjects": test_subjects,
            }, best_ckpt_path)
            print(f"[SAVED] Best checkpoint: {best_ckpt_path}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping after {args.patience} non-improving epochs.")
                break

    # Save history
    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Test best model
    print("\nLoading best checkpoint for test evaluation...")
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    test_loss, test_acc, test_f1, test_y, test_pred = run_epoch(model, test_loader, criterion, optimizer, device, train=False)

    print("\n================ TEST RESULTS ================")
    print(f"Best Validation Epoch: {best_epoch}")
    print(f"Best Validation Macro F1: {best_val_f1:.4f}")
    print(f"Test Loss     : {test_loss:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Test Macro F1 : {test_f1:.4f}")

    target_names = [id2label[i] for i in range(len(id2label))]
    report = classification_report(test_y, test_pred, target_names=target_names, digits=4, zero_division=0)
    cm = confusion_matrix(test_y, test_pred, labels=list(range(len(id2label))))

    print("\nClassification Report:")
    print(report)
    print("\nConfusion Matrix:")
    print(cm)

    with open(output_dir / "test_classification_report.txt", "w") as f:
        f.write(report)

    np.save(output_dir / "test_confusion_matrix.npy", cm)

    results = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "test_macro_f1": test_f1,
        "label2id": label2id,
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
    }
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
