#!/usr/bin/env python3
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# =========================
# PATHS
# =========================
PREPROCESSED_ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
RESULTS_ROOT = Path("/path/to/work_dir/paper_features_torch_mlp_results")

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

FEATURE_FILES = {
    "ecg": "ecg_features_sessionA_all.npy",
    "eda": "eda_features_sessionA_all.npy",
    "rr": "rr_features_sessionA_all.npy",
    "ppg_nose": "ppg_nose_features_sessionA_all.npy",
    "imu_right": "imu_right_features_sessionA_all.npy",
    "pupils": "pupils_features_sessionA_all.npy",
    "intensity": "intensity_features_sessionA_all.npy",
    "gaze": "gaze_features_sessionA_all.npy",
    "lbptop": "lbptop_features_sessionA_all.npy",
}

EXPERIMENTS = {
    # single features
    "ecg": ["ecg"],
    "eda": ["eda"],
    "rr": ["rr"],
    "ppg_nose": ["ppg_nose"],
    "imu_right": ["imu_right"],

    "pupils": ["pupils"],
    "intensity": ["intensity"],
    "gaze": ["gaze"],
    "lbptop": ["lbptop"],

    # paper-style groups
    "phys_ecg_eda_rr": ["ecg", "eda", "rr"],
    "wearable_all_available": ["ecg", "eda", "rr", "ppg_nose", "imu_right"],
    "et_all_available": ["pupils", "intensity", "gaze", "lbptop"],
    "all_available": ["ecg", "eda", "rr", "ppg_nose", "imu_right", "pupils", "intensity", "gaze", "lbptop"],

    # compact groups
    "gaze_pupils": ["gaze", "pupils"],
    "gaze_pupils_eda_rr": ["gaze", "pupils", "eda", "rr"],
    "gaze_pupils_ecg_rr": ["gaze", "pupils", "ecg", "rr"],
    "gaze_pupils_ecg_eda": ["gaze", "pupils", "ecg", "eda"],
}

# =========================
# MODEL
# =========================
class SmallMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=32, num_classes=9, dropout=0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# =========================
# DATA
# =========================
def get_subject_dirs():
    return sorted([p for p in PREPROCESSED_ROOT.iterdir() if p.is_dir() and p.name.isdigit()])


def load_subject_feature(subject_dir, modalities):
    xs = []

    for m in modalities:
        fpath = subject_dir / FEATURE_FILES[m]
        if not fpath.exists():
            raise FileNotFoundError(f"Missing {fpath}")

        x = np.load(fpath, allow_pickle=True)

        if x.shape[0] != 9:
            raise ValueError(f"{fpath} expected 9 rows, got shape {x.shape}")

        if x.ndim != 2:
            x = x.reshape(9, -1)

        xs.append(x.astype(np.float64))

    return np.concatenate(xs, axis=1)


def build_dataset(modalities):
    X_all = []
    y_all = []
    groups = []
    used_subjects = []
    skipped = []

    for subject_dir in get_subject_dirs():
        sid = subject_dir.name

        try:
            X_sub = load_subject_feature(subject_dir, modalities)
        except Exception as e:
            skipped.append({"subject": sid, "reason": str(e)})
            continue

        X_all.append(X_sub)
        y_all.extend(list(range(9)))
        groups.extend([sid] * 9)
        used_subjects.append(sid)

    if not X_all:
        raise RuntimeError("No subjects loaded.")

    X = np.vstack(X_all)
    y = np.array(y_all, dtype=np.int64)
    groups = np.array(groups)

    return X, y, groups, used_subjects, skipped


def apply_feature_reduction(X_train, y_train, X_test, method, k):
    """
    method:
      none
      pca
      selectk
    """
    if method == "none":
        return X_train, X_test, None

    max_k = min(k, X_train.shape[1], X_train.shape[0] - 1)

    if max_k < 2:
        return X_train, X_test, None

    if method == "pca":
        reducer = PCA(n_components=max_k, random_state=42)
        X_train_r = reducer.fit_transform(X_train)
        X_test_r = reducer.transform(X_test)
        return X_train_r, X_test_r, reducer

    if method == "selectk":
        reducer = SelectKBest(score_func=f_classif, k=max_k)
        X_train_r = reducer.fit_transform(X_train, y_train)
        X_test_r = reducer.transform(X_test)
        return X_train_r, X_test_r, reducer

    raise ValueError(f"Unknown feature reduction method: {method}")


# =========================
# TRAINING
# =========================
def train_one_fold(
    X_train,
    y_train,
    X_test,
    seed,
    hidden_dim=32,
    epochs=300,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-3,
    dropout=0.20,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cpu")

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    train_ds = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    model = SmallMLP(
        in_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        num_classes=9,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(epochs):
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(X_test_t.to(device))
        pred = torch.argmax(logits, dim=1).cpu().numpy()

    return pred


def train_logo_torch_mlp(
    experiment_name,
    modalities,
    seed=42,
    reduction="none",
    k=64,
    hidden_dim=32,
    epochs=300,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-3,
    dropout=0.20,
):
    print("\n" + "=" * 80)
    print(f"Running: {experiment_name}")
    print(f"Modalities: {modalities}")
    print(f"Reduction: {reduction}, k={k}")
    print(f"Hidden dim: {hidden_dim}, epochs={epochs}, early stopping: OFF")
    print("=" * 80)

    X, y, groups, used_subjects, skipped = build_dataset(modalities)

    logo = LeaveOneGroupOut()

    y_true_all = []
    y_pred_all = []
    fold_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups), start=1):
        test_subject = groups[test_idx][0]

        X_train_raw, X_test_raw = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        X_train = imputer.fit_transform(X_train_raw)
        X_test = imputer.transform(X_test_raw)

        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        X_train, X_test, _ = apply_feature_reduction(
            X_train,
            y_train,
            X_test,
            method=reduction,
            k=k,
        )

        y_pred = train_one_fold(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            seed=seed + fold_idx,
            hidden_dim=hidden_dim,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            dropout=dropout,
        )

        acc = accuracy_score(y_test, y_pred)
        mf1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        bacc = balanced_accuracy_score(y_test, y_pred)

        fold_rows.append({
            "fold": fold_idx,
            "test_subject": test_subject,
            "accuracy": acc,
            "macro_f1": mf1,
            "balanced_accuracy": bacc,
            "n_features_after_reduction": X_train.shape[1],
        })

        y_true_all.extend(y_test.tolist())
        y_pred_all.extend(y_pred.tolist())

        print(
            f"[{experiment_name}][{reduction}] "
            f"fold {fold_idx:02d}/{len(used_subjects)} "
            f"subject={test_subject} "
            f"features={X_train.shape[1]} "
            f"acc={acc:.4f} mf1={mf1:.4f}"
        )

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)

    pooled_acc = accuracy_score(y_true_all, y_pred_all)
    pooled_mf1 = f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    pooled_bacc = balanced_accuracy_score(y_true_all, y_pred_all)

    fold_df = pd.DataFrame(fold_rows)

    run_name = f"{experiment_name}__{reduction}_k{k}_h{hidden_dim}"
    out_dir = RESULTS_ROOT / "session_A" / run_name / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_df.to_csv(out_dir / "fold_metrics.csv", index=False)

    report = classification_report(
        y_true_all,
        y_pred_all,
        target_names=EMOTIONS,
        zero_division=0,
    )

    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true_all, y_pred_all, labels=list(range(9)))
    pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).to_csv(out_dir / "confusion_matrix.csv")

    summary = {
        "session": "A",
        "experiment": experiment_name,
        "run_name": run_name,
        "modalities": modalities,
        "seed": seed,
        "reduction": reduction,
        "k": k,
        "hidden_dim": hidden_dim,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "early_stopping": False,
        "n_subjects": len(used_subjects),
        "n_samples": int(len(y)),
        "n_raw_features": int(X.shape[1]),
        "mean_features_after_reduction": float(fold_df["n_features_after_reduction"].mean()),
        "pooled_accuracy": float(pooled_acc),
        "pooled_macro_f1": float(pooled_mf1),
        "pooled_balanced_accuracy": float(pooled_bacc),
        "mean_fold_accuracy": float(fold_df["accuracy"].mean()),
        "std_fold_accuracy": float(fold_df["accuracy"].std()),
        "mean_fold_macro_f1": float(fold_df["macro_f1"].mean()),
        "std_fold_macro_f1": float(fold_df["macro_f1"].std()),
        "mean_fold_balanced_accuracy": float(fold_df["balanced_accuracy"].mean()),
        "std_fold_balanced_accuracy": float(fold_df["balanced_accuracy"].std()),
        "used_subjects": used_subjects,
        "skipped": skipped,
        "backend": "pytorch_small_mlp_paper_features",
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved: {out_dir}")
    print(f"Pooled Acc      : {pooled_acc:.4f}")
    print(f"Pooled Macro-F1 : {pooled_mf1:.4f}")

    return summary


def collect_all():
    rows = []

    for p in sorted((RESULTS_ROOT / "session_A").glob("*/*/summary.json")):
        d = json.loads(p.read_text())
        rows.append({
            "session": d["session"],
            "experiment": d["experiment"],
            "run_name": d["run_name"],
            "modalities": "+".join(d["modalities"]),
            "reduction": d["reduction"],
            "k": d["k"],
            "hidden_dim": d["hidden_dim"],
            "epochs": d["epochs"],
            "dropout": d["dropout"],
            "weight_decay": d["weight_decay"],
            "n_subjects": d["n_subjects"],
            "n_samples": d["n_samples"],
            "n_raw_features": d["n_raw_features"],
            "mean_features_after_reduction": d["mean_features_after_reduction"],
            "mean_fold_accuracy": d["mean_fold_accuracy"],
            "std_fold_accuracy": d["std_fold_accuracy"],
            "mean_fold_macro_f1": d["mean_fold_macro_f1"],
            "std_fold_macro_f1": d["std_fold_macro_f1"],
            "pooled_accuracy": d["pooled_accuracy"],
            "pooled_macro_f1": d["pooled_macro_f1"],
            "pooled_balanced_accuracy": d["pooled_balanced_accuracy"],
            "backend": d["backend"],
        })

    if not rows:
        print("No summaries found.")
        return

    df = pd.DataFrame(rows)
    df = df.sort_values(["experiment", "reduction", "k", "hidden_dim"])

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_ROOT / "SESSION_A_PAPER_FEATURES_TORCH_MLP_RESULTS.csv"
    txt_path = RESULTS_ROOT / "SESSION_A_PAPER_FEATURES_TORCH_MLP_RESULTS.txt"

    df.to_csv(csv_path, index=False)

    with open(txt_path, "w") as f:
        f.write("Session A Paper-Feature PyTorch MLP Results\n")
        f.write("=" * 90 + "\n")
        f.write(f"Preprocessed root: {PREPROCESSED_ROOT}\n")
        f.write("Protocol: LOGO subject-independent\n")
        f.write("Classifier: PyTorch Small MLP\n")
        f.write("Early stopping: OFF\n")
        f.write("Feature reduction variants: none / PCA / SelectKBest\n\n")

        for _, r in df.iterrows():
            f.write(f"Run        : {r['run_name']}\n")
            f.write(f"Experiment : {r['experiment']}\n")
            f.write(f"Modalities : {r['modalities']}\n")
            f.write(f"Reduction  : {r['reduction']} | k={r['k']}\n")
            f.write(f"Hidden dim : {r['hidden_dim']}\n")
            f.write(f"Epochs     : {r['epochs']}\n")
            f.write(f"N subjects : {r['n_subjects']}\n")
            f.write(f"N samples  : {r['n_samples']}\n")
            f.write(f"Raw feats  : {r['n_raw_features']}\n")
            f.write(f"Used feats : {r['mean_features_after_reduction']}\n")
            f.write(f"Mean Fold Accuracy : {r['mean_fold_accuracy']}\n")
            f.write(f"Mean Fold Macro-F1 : {r['mean_fold_macro_f1']}\n")
            f.write(f"Pooled Accuracy    : {r['pooled_accuracy']}\n")
            f.write(f"Pooled Macro-F1    : {r['pooled_macro_f1']}\n")
            f.write("-" * 90 + "\n")

    print(f"Saved CSV: {csv_path}")
    print(f"Saved TXT: {txt_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--top", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--reduction", type=str, default="none", choices=["none", "pca", "selectk"])
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.20)

    args = parser.parse_args()

    if args.collect:
        collect_all()
        return

    if args.top:
        exp_list = [
            "gaze",
            "imu_right",
            "et_all_available",
            "gaze_pupils",
            "gaze_pupils_eda_rr",
            "all_available",
            "wearable_all_available",
        ]
    elif args.all:
        exp_list = list(EXPERIMENTS.keys())
    elif args.experiment is not None:
        if args.experiment not in EXPERIMENTS:
            print("Available experiments:")
            for k in EXPERIMENTS:
                print(" ", k)
            raise ValueError(f"Unknown experiment: {args.experiment}")
        exp_list = [args.experiment]
    else:
        raise ValueError("Use --experiment EXP_NAME or --top or --all or --collect")

    for exp_name in exp_list:
        train_logo_torch_mlp(
            experiment_name=exp_name,
            modalities=EXPERIMENTS[exp_name],
            seed=args.seed,
            reduction=args.reduction,
            k=args.k,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
        )

    collect_all()


if __name__ == "__main__":
    main()