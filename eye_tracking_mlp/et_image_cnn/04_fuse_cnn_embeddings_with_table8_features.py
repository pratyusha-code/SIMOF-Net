#!/usr/bin/env python3
"""
Fuse learned ET image CNN embeddings with paper-style Table-8 features.

Default experiment:
  CNN_ET embedding + gaze + pupils + EDA + RR

Fixed subject-disjoint split, PyTorch MLP classifier.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

PREPROCESSED_ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
EMB_PATH = Path("/path/to/work_dir/et_image_cnn_embeddings/session_A/et_cnn_embeddings.npz")
RESULTS_ROOT = Path("/path/to/work_dir/et_image_cnn_fusion_results/session_A_fixed_split")

EMOTIONS = ["Amused", "Angry", "Awe", "Content", "Disgust", "Excited", "Fear", "Neutral", "Sadness"]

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
    "cnn_only": [],
    "cnn_gaze_pupils_eda_rr": ["gaze", "pupils", "eda", "rr"],
    "cnn_et_all": ["pupils", "intensity", "gaze", "lbptop"],
    "cnn_all_available": ["ecg", "eda", "rr", "ppg_nose", "imu_right", "pupils", "intensity", "gaze", "lbptop"],
}


class SmallMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=32, num_classes=9, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def fixed_subject_split(subject_ids, seed=42):
    rng = np.random.RandomState(seed)
    subject_ids = np.array(sorted(subject_ids))
    rng.shuffle(subject_ids)
    n_test, n_val = 6, 6
    n_train = len(subject_ids) - n_val - n_test
    return subject_ids[:n_train], subject_ids[n_train:n_train + n_val], subject_ids[n_train + n_val:]


def load_subject_table8_features(subject_id, modalities):
    sdir = PREPROCESSED_ROOT / subject_id
    if not modalities:
        return None
    xs = []
    for m in modalities:
        p = sdir / FEATURE_FILES[m]
        if not p.exists():
            raise FileNotFoundError(p)
        x = np.load(p, allow_pickle=True)
        if x.shape[0] != 9:
            raise ValueError(f"Expected 9 rows in {p}, got {x.shape}")
        xs.append(x.reshape(9, -1).astype(np.float64))
    return np.concatenate(xs, axis=1)


def build_dataset(experiment):
    emb = np.load(EMB_PATH, allow_pickle=True)
    X_cnn = emb["X"].astype(np.float64)
    y = emb["y"].astype(np.int64)
    groups = emb["groups"].astype(str)
    modalities = EXPERIMENTS[experiment]

    if not modalities:
        return X_cnn, y, groups, modalities

    # Build lookup for CNN row index
    rows = []
    ys = []
    gs = []
    for i, (sid, label) in enumerate(zip(groups, y)):
        table = load_subject_table8_features(str(sid), modalities)
        feat = table[int(label)]
        rows.append(np.concatenate([X_cnn[i], feat], axis=0))
        ys.append(label)
        gs.append(str(sid))

    return np.asarray(rows, dtype=np.float64), np.asarray(ys, dtype=np.int64), np.asarray(gs), modalities


def preprocess_reduce(X_train, y_train, X_val, X_test, reduction="selectk", k=64):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    if reduction == "none":
        return X_train, X_val, X_test

    max_k = min(k, X_train.shape[1], X_train.shape[0] - 1)
    if max_k < 2:
        return X_train, X_val, X_test

    if reduction == "pca":
        reducer = PCA(n_components=max_k, random_state=42)
    elif reduction == "selectk":
        reducer = SelectKBest(f_classif, k=max_k)
    else:
        raise ValueError(reduction)

    X_train = reducer.fit_transform(X_train, y_train) if reduction == "selectk" else reducer.fit_transform(X_train)
    X_val = reducer.transform(X_val)
    X_test = reducer.transform(X_test)
    return X_train, X_val, X_test


def train_mlp(X_train, y_train, X_val, y_val, X_test, seed=42, epochs=300, hidden_dim=32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")

    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])

    ds = TensorDataset(torch.tensor(X_train_full, dtype=torch.float32), torch.tensor(y_train_full, dtype=torch.long))
    loader = DataLoader(ds, batch_size=32, shuffle=True, num_workers=0)

    model = SmallMLP(X_train.shape[1], hidden_dim=hidden_dim, num_classes=9, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred = torch.argmax(model(torch.tensor(X_test, dtype=torch.float32)), dim=1).numpy()
    return pred


def run(experiment="cnn_gaze_pupils_eda_rr", reduction="pca", k=32, seed=42):
    X, y, groups, modalities = build_dataset(experiment)
    train_s, val_s, test_s = fixed_subject_split(sorted(set(groups)), seed=seed)

    train_mask = np.isin(groups, train_s)
    val_mask = np.isin(groups, val_s)
    test_mask = np.isin(groups, test_s)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    X_train, X_val, X_test = preprocess_reduce(X_train, y_train, X_val, X_test, reduction=reduction, k=k)
    y_pred = train_mlp(X_train, y_train, X_val, y_val, X_test, seed=seed, epochs=300, hidden_dim=32)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
    }

    out_dir = RESULTS_ROOT / f"{experiment}__{reduction}_k{k}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "experiment": experiment,
        "modalities_added_to_cnn": modalities,
        "reduction": reduction,
        "k": k,
        "seed": seed,
        "split": "fixed_subject_disjoint",
        "train_subjects": train_s.tolist(),
        "val_subjects": val_s.tolist(),
        "test_subjects": test_s.tolist(),
        "n_train_samples": int(len(y_train)),
        "n_val_samples": int(len(y_val)),
        "n_test_samples": int(len(y_test)),
        "n_used_features": int(X_train.shape[1]),
        **metrics,
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(classification_report(y_test, y_pred, target_names=EMOTIONS, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=list(range(9)))
    pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).to_csv(out_dir / "confusion_matrix.csv")
    pd.DataFrame([summary]).to_csv(out_dir / "summary.csv", index=False)

    print(summary)
    print("Saved:", out_dir)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="cnn_gaze_pupils_eda_rr", choices=list(EXPERIMENTS.keys()))
    parser.add_argument("--reduction", default="pca", choices=["none", "pca", "selectk"])
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.experiment, args.reduction, args.k, args.seed)


if __name__ == "__main__":
    main()
