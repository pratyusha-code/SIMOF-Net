#!/usr/bin/env python3
"""
04_train_webcam_i3d.py

Subject-independent webcam-only emotion training from cached face windows.

Default backbone:
  pytorchvideo.models.hub.i3d_r50

Install once if needed:
  pip install pytorchvideo fvcore iopath

Input:
  CACHE_ROOT/subject_005/video_Amused/*.npy
  npy shape = (3,T,H,W), RGB uint8

Key safeguards:
  - split is at SUBJECT level, never random-window level
  - class weights computed from train split only
  - best checkpoint selected by validation Macro-F1
  - final test evaluation uses best validation checkpoint
"""

import argparse
import csv
import json
import os
import random
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

warnings.filterwarnings("ignore")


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
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--cache-root",
        type=Path,
        default=Path(
            "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
            "experiment1_codes/exp2_webcam_i3d/cached_face_windows"
        ),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "/path/to/work_dir/Research_Experiments_Codes-EgoEmotion/"
            "experiment1_codes/exp2_webcam_i3d/i3d_runs/webcam_i3d"
        ),
    )

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-frac", type=float, default=0.70)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--train-subjects", nargs="*", default=None)
    p.add_argument("--val-subjects", nargs="*", default=None)
    p.add_argument("--test-subjects", nargs="*", default=None)

    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)

    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.set_defaults(pretrained=True)

    p.add_argument("--freeze-backbone-epochs", type=int, default=0)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)

    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def norm_sid(s: str) -> str:
    s = str(s)
    if s.startswith("subject_"):
        s = s.split("subject_", 1)[1]
    return s.zfill(3)


def discover_subjects(cache_root: Path) -> List[str]:
    return sorted(
        p.name.split("subject_", 1)[1]
        for p in cache_root.glob("subject_*")
        if p.is_dir()
    )


def split_subjects(
    subjects: Sequence[str],
    seed: int,
    train_frac: float,
    val_frac: float,
) -> Tuple[List[str], List[str], List[str]]:
    subjects = list(sorted(subjects))
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    n_train = max(1, int(round(n * train_frac)))
    n_val = max(1, int(round(n * val_frac)))

    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train = sorted(subjects[:n_train])
    val = sorted(subjects[n_train:n_train + n_val])
    test = sorted(subjects[n_train + n_val:])

    if not test:
        raise RuntimeError("No test subjects after split.")
    return train, val, test


def build_manifest(cache_root: Path, subjects: Sequence[str]) -> List[Tuple[Path, int, str, str]]:
    rows = []
    for sid in subjects:
        subject_dir = cache_root / f"subject_{sid}"
        for emo_dir in sorted(subject_dir.glob("video_*")):
            if not emo_dir.is_dir():
                continue
            emotion = emo_dir.name.split("video_", 1)[1]
            if emotion not in EMOTION_TO_IDX:
                print(f"[WARN] Unknown emotion folder ignored: {emo_dir}")
                continue
            y = EMOTION_TO_IDX[emotion]
            for p in sorted(emo_dir.glob("*.npy")):
                rows.append((p, y, sid, emotion))
    return rows


class FaceWindowDataset(Dataset):
    def __init__(self, rows, train: bool):
        self.rows = rows
        self.train = train
        # Kinetics-style normalization commonly used for PyTorchVideo models.
        self.mean = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1, 1)
        self.std = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1, 1)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, y, sid, emotion = self.rows[idx]
        x = np.load(path)
        if x.ndim != 4 or x.shape[0] != 3:
            raise ValueError(f"Bad cached shape {x.shape}: {path}")

        x = torch.from_numpy(x.astype(np.float32) / 255.0)  # C,T,H,W

        if self.train:
            # Spatial horizontal flip, consistent across all frames.
            if random.random() < 0.5:
                x = torch.flip(x, dims=[3])

        x = (x - self.mean) / self.std
        return x, int(y)


def build_i3d(num_classes: int, pretrained: bool) -> nn.Module:
    try:
        from pytorchvideo.models.hub import i3d_r50
    except ImportError as e:
        raise ImportError(
            "\nPyTorchVideo is required for the requested I3D backbone.\n"
            "Install with:\n"
            "  pip install pytorchvideo fvcore iopath\n"
        ) from e

    model = i3d_r50(pretrained=pretrained)

    # PyTorchVideo I3D_R50 head is typically model.blocks[-1].proj
    if hasattr(model, "blocks") and hasattr(model.blocks[-1], "proj"):
        in_features = model.blocks[-1].proj.in_features
        model.blocks[-1].proj = nn.Linear(in_features, num_classes)
    else:
        raise RuntimeError(
            "Unexpected pytorchvideo I3D structure; could not replace classification head."
        )
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool):
    for p in model.parameters():
        p.requires_grad = trainable
    # Always keep classifier trainable.
    if hasattr(model, "blocks") and hasattr(model.blocks[-1], "proj"):
        for p in model.blocks[-1].proj.parameters():
            p.requires_grad = True


def class_weights(rows, n_classes: int) -> torch.Tensor:
    counts = Counter(y for _, y, _, _ in rows)
    total = sum(counts.values())
    weights = []
    for c in range(n_classes):
        n = counts.get(c, 0)
        weights.append(0.0 if n == 0 else total / (n_classes * n))
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    losses, ys, preds = [], [], []
    for x, y in tqdm(loader, desc="Eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        losses.append(loss.item())
        ys.extend(y.cpu().tolist())
        preds.extend(logits.argmax(1).cpu().tolist())

    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "accuracy": accuracy_score(ys, preds),
        "macro_f1": f1_score(ys, preds, average="macro", zero_division=0),
        "ys": ys,
        "preds": preds,
    }


def save_split(out_dir: Path, train_s, val_s, test_s):
    payload = {"train": train_s, "val": val_s, "test": test_s}
    (out_dir / "subject_split.json").write_text(json.dumps(payload, indent=2))


def main():
    args = parse_args()
    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    subjects = discover_subjects(args.cache_root)
    if len(subjects) < 3:
        raise RuntimeError(f"Need at least 3 cached subjects; found {subjects}")

    explicit = any(x is not None for x in [args.train_subjects, args.val_subjects, args.test_subjects])
    if explicit:
        if not all(x is not None for x in [args.train_subjects, args.val_subjects, args.test_subjects]):
            raise ValueError(
                "For explicit splits, provide --train-subjects, --val-subjects, and --test-subjects."
            )
        train_s = sorted(map(norm_sid, args.train_subjects))
        val_s = sorted(map(norm_sid, args.val_subjects))
        test_s = sorted(map(norm_sid, args.test_subjects))
    else:
        train_s, val_s, test_s = split_subjects(
            subjects, args.seed, args.train_frac, args.val_frac
        )

    # Leakage guard.
    assert not (set(train_s) & set(val_s))
    assert not (set(train_s) & set(test_s))
    assert not (set(val_s) & set(test_s))

    save_split(args.out_dir, train_s, val_s, test_s)

    train_rows = build_manifest(args.cache_root, train_s)
    val_rows = build_manifest(args.cache_root, val_s)
    test_rows = build_manifest(args.cache_root, test_s)

    if not train_rows or not val_rows or not test_rows:
        raise RuntimeError(
            f"Empty split: train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}"
        )

    print("\n================ SUBJECT-INDEPENDENT SPLIT ================")
    print(f"Train subjects ({len(train_s)}): {train_s}")
    print(f"Val subjects   ({len(val_s)}): {val_s}")
    print(f"Test subjects  ({len(test_s)}): {test_s}")
    print(f"Train windows: {len(train_rows)}")
    print(f"Val windows  : {len(val_rows)}")
    print(f"Test windows : {len(test_rows)}")
    print("===========================================================")

    train_ds = FaceWindowDataset(train_rows, train=True)
    val_ds = FaceWindowDataset(val_rows, train=False)
    test_ds = FaceWindowDataset(test_rows, train=False)

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **loader_kwargs)

    model = build_i3d(len(EMOTIONS), args.pretrained).to(device)

    if args.freeze_backbone_epochs > 0:
        set_backbone_trainable(model, False)

    weights = class_weights(train_rows, len(EMOTIONS)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )
    scaler = GradScaler(enabled=(args.amp and device.type == "cuda"))

    best_f1 = -1.0
    best_epoch = -1
    bad_epochs = 0
    history = []
    ckpt_path = args.out_dir / "best_i3d_webcam.pt"

    for epoch in range(1, args.epochs + 1):
        # Unfreeze backbone at requested epoch boundary and rebuild optimizer.
        if args.freeze_backbone_epochs > 0 and epoch == args.freeze_backbone_epochs + 1:
            print("Unfreezing full I3D backbone.")
            set_backbone_trainable(model, True)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=4
            )

        model.train()
        running = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs}")
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(args.amp and device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running.append(loss.item())
            pbar.set_postfix(train_loss=f"{np.mean(running):.4f}")

        val = evaluate(model, val_loader, criterion, device)
        scheduler.step(val["macro_f1"])

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(running)),
            "val_loss": val["loss"],
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={row['train_loss']:.4f} | "
            f"val_loss={val['loss']:.4f} | "
            f"val_acc={val['accuracy']:.4f} | "
            f"val_macro_f1={val['macro_f1']:.4f}"
        )

        with (args.out_dir / "history.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=history[0].keys())
            w.writeheader()
            w.writerows(history)

        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_macro_f1": best_f1,
                    "emotions": EMOTIONS,
                    "train_subjects": train_s,
                    "val_subjects": val_s,
                    "test_subjects": test_s,
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"  -> saved new best checkpoint: {ckpt_path}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping after {args.patience} non-improving epochs.")
                break

    print("\nLoading best checkpoint for test evaluation...")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    test = evaluate(model, test_loader, criterion, device)
    report = classification_report(
        test["ys"],
        test["preds"],
        labels=list(range(len(EMOTIONS))),
        target_names=EMOTIONS,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(
        test["ys"], test["preds"], labels=list(range(len(EMOTIONS)))
    )

    print("\n================ TEST RESULTS ================")
    print(f"Best Validation Epoch: {best_epoch}")
    print(f"Best Validation Macro F1: {best_f1:.4f}")
    print(f"Test Loss     : {test['loss']:.4f}")
    print(f"Test Accuracy : {test['accuracy']:.4f}")
    print(f"Test Macro F1 : {test['macro_f1']:.4f}")
    print("\nClassification Report:")
    print(report)

    (args.out_dir / "test_classification_report.txt").write_text(report)
    np.savetxt(args.out_dir / "test_confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    (args.out_dir / "test_metrics.json").write_text(
        json.dumps(
            {
                "best_val_epoch": best_epoch,
                "best_val_macro_f1": best_f1,
                "test_loss": test["loss"],
                "test_accuracy": test["accuracy"],
                "test_macro_f1": test["macro_f1"],
            },
            indent=2,
        )
    )

    print(f"\nOutputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()
