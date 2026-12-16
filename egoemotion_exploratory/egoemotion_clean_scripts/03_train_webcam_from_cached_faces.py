#!/usr/bin/env python3
"""
Train webcam-only emotion classifier from cached face windows created by 02.
Input npy shape must be (3,T,H,W), RGB uint8.

Outputs:
  OUT_DIR/best_model.pt
  OUT_DIR/label2idx.json
  OUT_DIR/split_subjects.json
  OUT_DIR/test_report.txt
  OUT_DIR/confusion_matrix.npy
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


EMOTIONS = ["Amused", "Angry", "Awe", "Content", "Disgust", "Excited", "Fear", "Neutral", "Sadness"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_root", required=True, type=Path, help="Output root from 02_cache_face_windows_all_subjects.py")
    p.add_argument("--out_dir", required=True, type=Path)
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
        samples.append({"path": npy, "meta": meta, "subject": subject, "emotion": emotion})
    if not samples:
        raise RuntimeError(f"No cached .npy files found under {cache_root}/subject_*/video_*/*.npy")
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


class FaceWindowDataset(Dataset):
    def __init__(self, samples, label2idx: Dict[str, int], clip_len=16, train=False):
        self.samples = samples
        self.label2idx = label2idx
        self.clip_len = clip_len
        self.train = train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = np.load(s["path"], mmap_mode="r")  # C,T,H,W uint8
        x = np.asarray(x)
        if x.ndim != 4 or x.shape[0] != 3:
            raise ValueError(f"Bad npy shape {x.shape}: {s['path']}")
        # temporal safety
        if x.shape[1] != self.clip_len:
            ids = np.linspace(0, x.shape[1] - 1, self.clip_len).round().astype(int)
            x = x[:, ids]
        x = torch.from_numpy(x.copy()).float() / 255.0
        # normalize ImageNet-ish after RGB scale
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)
        x = (x - mean) / std
        if self.train and random.random() < 0.5:
            x = torch.flip(x, dims=[3])  # horizontal flip width
        y = torch.tensor(self.label2idx[s["emotion"]], dtype=torch.long)
        return x, y


class SmallR3D(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),
        )
        self.layer1 = self.block(32, 64, stride=(1, 2, 2))
        self.layer2 = self.block(64, 128, stride=(2, 2, 2))
        self.layer3 = self.block(128, 256, stride=(2, 2, 2))
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.drop = nn.Dropout(0.35)
        self.fc = nn.Linear(256, num_classes)

    def block(self, in_ch, out_ch, stride):
        return nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(out_ch), nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch), nn.ReLU(inplace=True),
        )

    def forward_features(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        return x

    def forward(self, x):
        return self.fc(self.drop(self.forward_features(x)))


def class_weights(samples, label2idx):
    counts = np.zeros(len(label2idx), dtype=np.float32)
    for s in samples:
        counts[label2idx[s["emotion"]]] += 1
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(model, loader, optimizer, scaler, criterion, device, train, amp):
    model.train(train)
    losses, ys, ps = [], [], []
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        losses.append(loss.item() * y.size(0))
        ys.extend(y.detach().cpu().tolist())
        ps.extend(logits.argmax(1).detach().cpu().tolist())
    return {
        "loss": sum(losses) / max(1, len(loader.dataset)),
        "acc": accuracy_score(ys, ps),
        "macro_f1": f1_score(ys, ps, average="macro", zero_division=0),
        "y_true": ys,
        "y_pred": ps,
    }


def main():
    args = parse_args()
    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    samples = collect_samples(args.cache_root)
    label2idx = {e: i for i, e in enumerate(EMOTIONS)}
    idx2label = {i: e for e, i in label2idx.items()}
    train_subj, val_subj, test_subj = make_subject_split(samples, args)
    splits = {"train_subjects": train_subj, "val_subjects": val_subj, "test_subjects": test_subj}
    (args.out_dir / "split_subjects.json").write_text(json.dumps(splits, indent=2))
    (args.out_dir / "label2idx.json").write_text(json.dumps(label2idx, indent=2))

    train_samples = [s for s in samples if s["subject"] in train_subj]
    val_samples = [s for s in samples if s["subject"] in val_subj]
    test_samples = [s for s in samples if s["subject"] in test_subj]
    print(f"Samples: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")
    print(f"Subjects: train={len(train_subj)}, val={len(val_subj)}, test={len(test_subj)}")

    train_ds = FaceWindowDataset(train_samples, label2idx, args.clip_len, train=True)
    val_ds = FaceWindowDataset(val_samples, label2idx, args.clip_len, train=False)
    test_ds = FaceWindowDataset(test_samples, label2idx, args.clip_len, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = SmallR3D(num_classes=len(label2idx)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_samples, label2idx).to(device), label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_f1, bad = -1, 0
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, scaler, criterion, device, True, args.amp)
        va = run_epoch(model, val_loader, optimizer, scaler, criterion, device, False, args.amp)
        scheduler.step()
        print(f"Epoch {epoch:03d} | train loss {tr['loss']:.4f} f1 {tr['macro_f1']:.4f} | val loss {va['loss']:.4f} acc {va['acc']:.4f} f1 {va['macro_f1']:.4f}")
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
        f"Best Val Macro F1: {best_f1:.4f}\nTest Loss: {te['loss']:.4f}\nTest Accuracy: {te['acc']:.4f}\nTest Macro F1: {te['macro_f1']:.4f}\n\n{report}\n"
    )
    print("\n================ TEST RESULTS ================")
    print(f"Best Validation Macro F1: {best_f1:.4f}")
    print(f"Test Loss     : {te['loss']:.4f}")
    print(f"Test Accuracy : {te['acc']:.4f}")
    print(f"Test Macro F1 : {te['macro_f1']:.4f}")
    print(report)


if __name__ == "__main__":
    main()
