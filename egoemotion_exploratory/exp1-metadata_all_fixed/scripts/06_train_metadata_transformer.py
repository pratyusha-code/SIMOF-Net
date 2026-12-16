#!/usr/bin/env python3
import os
import json
import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")


# =========================================================
# ARGUMENTS
# =========================================================

parser = argparse.ArgumentParser()

parser.add_argument("--npz", type=str, required=True)
parser.add_argument("--out_dir", type=str, required=True)

parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--val_frac", type=float, default=0.15)
parser.add_argument("--test_frac", type=float, default=0.20)

parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--patience", type=int, default=15)

parser.add_argument("--d_model", type=int, default=128)
parser.add_argument("--nhead", type=int, default=4)
parser.add_argument("--num_layers", type=int, default=3)
parser.add_argument("--dim_feedforward", type=int, default=256)
parser.add_argument("--dropout", type=float, default=0.25)

parser.add_argument("--pool", type=str, default="cls", choices=["cls", "mean"])
parser.add_argument("--num_workers", type=int, default=2)

args = parser.parse_args()


# =========================================================
# UTILS
# =========================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def subject_wise_split(subjects, val_frac=0.15, test_frac=0.20, seed=42):
    unique_subjects = np.array(sorted(np.unique(subjects)))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_subjects)

    n_total = len(unique_subjects)
    n_test = max(1, int(round(n_total * test_frac)))
    n_val = max(1, int(round(n_total * val_frac)))

    test_subjects = unique_subjects[:n_test]
    val_subjects = unique_subjects[n_test:n_test + n_val]
    train_subjects = unique_subjects[n_test + n_val:]

    train_idx = np.where(np.isin(subjects, train_subjects))[0]
    val_idx = np.where(np.isin(subjects, val_subjects))[0]
    test_idx = np.where(np.isin(subjects, test_subjects))[0]

    return train_idx, val_idx, test_idx, train_subjects, val_subjects, test_subjects


def compute_train_normalization(X_train):
    """
    X shape: (N, C, T)
    Compute per-channel mean/std using train split only.
    """
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def save_confusion_matrix(cm, class_names, out_path, title):
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# =========================================================
# DATASET
# =========================================================

class MetadataSequenceDataset(Dataset):
    def __init__(self, X, y):
        """
        Input X: (N, C, T)
        Transformer input should be: (T, C)
        """
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]              # (C, T)
        x = np.transpose(x, (1, 0))  # (T, C)
        y = self.y[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# =========================================================
# MODEL
# =========================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-np.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)

        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (B, T, D)
        """
        t = x.size(1)
        x = x + self.pe[:, :t, :]
        return self.dropout(x)


class MetadataTransformer(nn.Module):
    def __init__(
        self,
        in_channels,
        num_classes,
        seq_len=128,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=256,
        dropout=0.25,
        pool="cls",
    ):
        super().__init__()

        self.pool = pool
        self.input_proj = nn.Linear(in_channels, d_model)

        self.use_cls = pool == "cls"
        if self.use_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            max_len = seq_len + 1
        else:
            max_len = seq_len

        self.pos_enc = PositionalEncoding(
            d_model=d_model,
            max_len=max_len,
            dropout=dropout,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x):
        """
        x: (B, T, C)
        """
        x = self.input_proj(x)  # (B, T, D)

        if self.use_cls:
            cls = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls, x], dim=1)

        x = self.pos_enc(x)
        x = self.encoder(x)
        x = self.norm(x)

        if self.pool == "cls":
            pooled = x[:, 0]
        else:
            pooled = x.mean(dim=1)

        logits = self.head(pooled)
        return logits


# =========================================================
# TRAIN / EVAL
# =========================================================

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_y = []
    all_pred = []

    for x, y in tqdm(loader, leave=False):
        x = x.to(device)
        y = y.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        total_loss += loss.item() * x.size(0)

        pred = torch.argmax(logits, dim=1)
        all_y.extend(y.detach().cpu().numpy().tolist())
        all_pred.extend(pred.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_y, all_pred)
    macro_f1 = f1_score(all_y, all_pred, average="macro")

    return avg_loss, acc, macro_f1


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_y = []
    all_pred = []
    all_prob = []

    for x, y in tqdm(loader, leave=False):
        x = x.to(device)
        logits = model(x)
        prob = torch.softmax(logits, dim=1)
        pred = torch.argmax(prob, dim=1)

        all_y.extend(y.numpy().tolist())
        all_pred.extend(pred.cpu().numpy().tolist())
        all_prob.append(prob.cpu().numpy())

    all_prob = np.concatenate(all_prob, axis=0)
    return np.array(all_y), np.array(all_pred), all_prob


def main():
    set_seed(args.seed)
    ensure_dir(args.out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    print("Loading:", args.npz)
    data = np.load(args.npz, allow_pickle=True)

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    subjects = data["subjects"]

    if "label_order" in data.files:
        class_names = [str(x) for x in data["label_order"]]
    else:
        class_names = [str(i) for i in sorted(np.unique(y))]

    if "channel_names" in data.files:
        channel_names = [str(x) for x in data["channel_names"]]
    else:
        channel_names = [f"ch_{i}" for i in range(X.shape[1])]

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    print("X:", X.shape)
    print("y:", y.shape)
    print("subjects:", subjects.shape)
    print("class_names:", class_names)
    print("channel_names:", channel_names)

    num_classes = len(class_names)
    in_channels = X.shape[1]
    seq_len = X.shape[2]

    train_idx, val_idx, test_idx, train_subjects, val_subjects, test_subjects = subject_wise_split(
        subjects,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )

    split_info = {
        "train_subjects": list(map(str, train_subjects)),
        "val_subjects": list(map(str, val_subjects)),
        "test_subjects": list(map(str, test_subjects)),
        "num_train_windows": int(len(train_idx)),
        "num_val_windows": int(len(val_idx)),
        "num_test_windows": int(len(test_idx)),
    }

    with open(os.path.join(args.out_dir, "split_info.json"), "w") as f:
        json.dump(split_info, f, indent=2)

    print("\nSplit:")
    print(json.dumps(split_info, indent=2))

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_val = X[val_idx]
    y_val = y[val_idx]

    X_test = X[test_idx]
    y_test = y[test_idx]

    # Train-only per-channel normalization
    mean, std = compute_train_normalization(X_train)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    np.savez_compressed(
        os.path.join(args.out_dir, "normalization_stats.npz"),
        mean=mean,
        std=std,
        channel_names=np.array(channel_names),
    )

    train_ds = MetadataSequenceDataset(X_train, y_train)
    val_ds = MetadataSequenceDataset(X_val, y_val)
    test_ds = MetadataSequenceDataset(X_test, y_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Class-weighted loss
    unique_classes = np.arange(num_classes)
    class_weights = np.ones(num_classes, dtype=np.float32)

    present_classes = np.unique(y_train)
    weights_present = len(y_train) / (len(present_classes) * np.bincount(y_train, minlength=num_classes)[present_classes])

    for cls, w in zip(present_classes, weights_present):
        class_weights[cls] = w

    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    model = MetadataTransformer(
        in_channels=in_channels,
        num_classes=num_classes,
        seq_len=seq_len,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        pool=args.pool,
    ).to(device)

    print(model)

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    best_val_f1 = -1.0
    best_epoch = -1
    no_improve = 0

    log_rows = []

    best_ckpt = os.path.join(args.out_dir, "best_metadata_transformer.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_f1 = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            train=True,
        )

        val_loss, val_acc, val_f1 = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer=None,
            device=device,
            train=False,
        )

        scheduler.step()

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

        log_rows.append(row)

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} f1 {train_f1:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} f1 {val_f1:.4f} acc {val_acc:.4f}"
        )

        pd.DataFrame(log_rows).to_csv(
            os.path.join(args.out_dir, "training_log.csv"),
            index=False,
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve = 0

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args": vars(args),
                    "class_names": class_names,
                    "channel_names": channel_names,
                    "mean": mean,
                    "std": std,
                    "best_val_f1": best_val_f1,
                    "best_epoch": best_epoch,
                },
                best_ckpt,
            )
        else:
            no_improve += 1

        if no_improve >= args.patience:
            print(f"Early stopping after {args.patience} non-improving epochs.")
            break

    print("\nLoading best checkpoint:", best_ckpt)
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    y_true, y_pred, y_prob = predict(model, test_loader, device)

    test_acc = accuracy_score(y_true, y_pred)
    test_macro_f1 = f1_score(y_true, y_pred, average="macro")
    test_weighted_f1 = f1_score(y_true, y_pred, average="weighted")

    report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(y_true, y_pred)

    print("\n================ TEST RESULTS ================")
    print(f"Best Validation Epoch: {best_epoch}")
    print(f"Best Validation Macro F1: {best_val_f1:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Test Macro F1 : {test_macro_f1:.4f}")
    print(f"Test Weighted F1 : {test_weighted_f1:.4f}")
    print("\nClassification Report:")
    print(report_text)

    metrics = {
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "test_accuracy": float(test_acc),
        "test_macro_f1": float(test_macro_f1),
        "test_weighted_f1": float(test_weighted_f1),
    }

    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(args.out_dir, "classification_report.txt"), "w") as f:
        f.write(report_text)

    pd.DataFrame(report_dict).transpose().to_csv(
        os.path.join(args.out_dir, "classification_report.csv")
    )

    pred_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "true_label": [class_names[i] for i in y_true],
        "pred_label": [class_names[i] for i in y_pred],
    })

    for i, cname in enumerate(class_names):
        pred_df[f"prob_{cname}"] = y_prob[:, i]

    pred_df.to_csv(os.path.join(args.out_dir, "test_predictions.csv"), index=False)

    save_confusion_matrix(
        cm,
        class_names,
        os.path.join(args.out_dir, "confusion_matrix.png"),
        title="Metadata Transformer Confusion Matrix",
    )

    print("\nSaved outputs to:", args.out_dir)


if __name__ == "__main__":
    main()