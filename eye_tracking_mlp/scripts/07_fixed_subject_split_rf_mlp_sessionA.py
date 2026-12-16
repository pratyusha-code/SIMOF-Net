#!/usr/bin/env python3
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings("ignore")

# =========================================================
# PATHS
# =========================================================
PREPROCESSED_ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
RESULTS_ROOT = Path("/path/to/work_dir/fixed_subject_split_results_sessionA")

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
    # =========================================================
    # Individual modalities
    # =========================================================
    "gaze": ["gaze"],
    "imu_right": ["imu_right"],
    "pupils": ["pupils"],
    "intensity": ["intensity"],
    "lbptop": ["lbptop"],

    # =========================================================
    # Existing grouped baselines
    # =========================================================

    # Physiology / wearable
    "phys_ecg_eda_rr": ["ecg", "eda", "rr"],
    "wearable_all_available": [
        "ecg",
        "eda",
        "rr",
        "ppg_nose",
        "imu_right",
    ],

    # Eye-tracking
    "et_all_available": [
        "pupils",
        "intensity",
        "gaze",
        "lbptop",
    ],

    # Full early fusion
    "all_available": [
        "ecg",
        "eda",
        "rr",
        "ppg_nose",
        "imu_right",
        "pupils",
        "intensity",
        "gaze",
        "lbptop",
    ],

    # Existing compact fusion groups
    "gaze_pupils": [
        "gaze",
        "pupils",
    ],

    "gaze_pupils_eda_rr": [
        "gaze",
        "pupils",
        "eda",
        "rr",
    ],

    "gaze_pupils_ecg_rr": [
        "gaze",
        "pupils",
        "ecg",
        "rr",
    ],

    "gaze_pupils_ecg_eda": [
        "gaze",
        "pupils",
        "ecg",
        "eda",
    ],

    # =========================================================
    # Physiologically motivated groups
    # =========================================================

    # Cardiovascular subsystem
    "cardiac": [
        "ecg",
        "rr",
        "ppg_nose",
    ],

    # Autonomic nervous system
    "autonomic": [
        "eda",
    ],

    # Ocular + facial behavioural subsystem
    "ocular_facial": [
        "gaze",
        "pupils",
        "intensity",
        "lbptop",
    ],

    # Motion subsystem
    "motion": [
        "imu_right",
    ],
}



# =========================================================
# TORCH MODEL
# =========================================================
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


# =========================================================
# DATA LOADING
# =========================================================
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
            raise ValueError(f"{fpath} expected 9 rows, got {x.shape}")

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

    for sdir in get_subject_dirs():
        sid = sdir.name

        try:
            X_sub = load_subject_feature(sdir, modalities)
        except Exception as e:
            skipped.append({"subject": sid, "reason": str(e)})
            continue

        X_all.append(X_sub)
        y_all.extend(list(range(9)))
        groups.extend([sid] * 9)
        used_subjects.append(sid)

    X = np.vstack(X_all)
    y = np.asarray(y_all, dtype=np.int64)
    groups = np.asarray(groups)

    return X, y, groups, used_subjects, skipped


def fixed_subject_split(subjects, seed=42):
    """
    37 subjects -> 25 train, 6 val, 6 test.
    Subject-disjoint.
    """
    rng = np.random.RandomState(seed)
    subjects = np.array(sorted(subjects))
    rng.shuffle(subjects)

    n = len(subjects)
    n_test = 6
    n_val = 6
    n_train = n - n_val - n_test

    train_subjects = subjects[:n_train]
    val_subjects = subjects[n_train:n_train + n_val]
    test_subjects = subjects[n_train + n_val:]

    return train_subjects, val_subjects, test_subjects


def apply_preprocess_and_reduction(
    X_train,
    y_train,
    X_val,
    X_test,
    reduction="none",
    k=64,
):
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    reducer = None

    if reduction != "none":
        max_k = min(k, X_train.shape[1], X_train.shape[0] - 1)

        if max_k >= 2:
            if reduction == "pca":
                reducer = PCA(n_components=max_k, random_state=42)
                X_train = reducer.fit_transform(X_train)
                X_val = reducer.transform(X_val)
                X_test = reducer.transform(X_test)

            elif reduction == "selectk":
                reducer = SelectKBest(score_func=f_classif, k=max_k)
                X_train = reducer.fit_transform(X_train, y_train)
                X_val = reducer.transform(X_val)
                X_test = reducer.transform(X_test)

            else:
                raise ValueError(f"Unknown reduction: {reduction}")

    return X_train, X_val, X_test


# =========================================================
# RF
# =========================================================
def train_rf(X_train, y_train, X_test, seed=42):
    clf = RandomForestClassifier(
        n_estimators=500,
        criterion="gini",
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=2,
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return y_pred


# =========================================================
# MLP
# =========================================================
def train_torch_mlp(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    seed=42,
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

    X_train_full = np.vstack([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])

    X_train_t = torch.tensor(X_train_full, dtype=torch.float32)
    y_train_t = torch.tensor(y_train_full, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    ds = TensorDataset(X_train_t, y_train_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)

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
        for xb, yb in loader:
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
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()

    return y_pred


# =========================================================
# EVALUATION
# =========================================================
def evaluate(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def run_one(
    experiment,
    classifier,
    reduction="none",
    k=64,
    seed=42,
    hidden_dim=32,
    epochs=300,
):
    modalities = EXPERIMENTS[experiment]

    X, y, groups, used_subjects, skipped = build_dataset(modalities)

    train_subjects, val_subjects, test_subjects = fixed_subject_split(used_subjects, seed=seed)

    train_mask = np.isin(groups, train_subjects)
    val_mask = np.isin(groups, val_subjects)
    test_mask = np.isin(groups, test_subjects)

    X_train_raw, y_train = X[train_mask], y[train_mask]
    X_val_raw, y_val = X[val_mask], y[val_mask]
    X_test_raw, y_test = X[test_mask], y[test_mask]

    X_train, X_val, X_test = apply_preprocess_and_reduction(
        X_train_raw,
        y_train,
        X_val_raw,
        X_test_raw,
        reduction=reduction,
        k=k,
    )

    if classifier == "rf":
        # RF trains on train + val because no neural validation tuning is needed here.
        X_rf_train = np.vstack([X_train, X_val])
        y_rf_train = np.concatenate([y_train, y_val])
        y_pred = train_rf(X_rf_train, y_rf_train, X_test, seed=seed)

    elif classifier == "mlp":
        y_pred = train_torch_mlp(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            X_test=X_test,
            seed=seed,
            hidden_dim=hidden_dim,
            epochs=epochs,
        )

    else:
        raise ValueError("classifier must be rf or mlp")

    metrics = evaluate(y_test, y_pred)

    run_name = f"{experiment}__{classifier}__{reduction}_k{k}_h{hidden_dim}_seed{seed}"
    out_dir = RESULTS_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "y_true": y_test,
        "y_pred": y_pred,
        "true_emotion": [EMOTIONS[i] for i in y_test],
        "pred_emotion": [EMOTIONS[i] for i in y_pred],
    }).to_csv(out_dir / "predictions.csv", index=False)

    report = classification_report(
        y_test,
        y_pred,
        target_names=EMOTIONS,
        zero_division=0,
    )

    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(y_test, y_pred, labels=list(range(9)))
    pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).to_csv(out_dir / "confusion_matrix.csv")

    summary = {
        "session": "A",
        "protocol": "fixed_subject_disjoint_split",
        "experiment": experiment,
        "classifier": classifier,
        "modalities": modalities,
        "reduction": reduction,
        "k": k,
        "hidden_dim": hidden_dim,
        "epochs": epochs,
        "seed": seed,
        "n_total_subjects": len(used_subjects),
        "n_train_subjects": len(train_subjects),
        "n_val_subjects": len(val_subjects),
        "n_test_subjects": len(test_subjects),
        "train_subjects": train_subjects.tolist(),
        "val_subjects": val_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
        "n_train_samples": int(len(y_train)),
        "n_val_samples": int(len(y_val)),
        "n_test_samples": int(len(y_test)),
        "n_raw_features": int(X.shape[1]),
        "n_used_features": int(X_train.shape[1]),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "skipped": skipped,
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"{run_name} | "
        f"acc={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"test_subjects={','.join(test_subjects)}"
    )

    return summary


def collect_all():
    rows = []

    for p in sorted(RESULTS_ROOT.glob("*/summary.json")):
        d = json.loads(p.read_text())
        rows.append({
            "session": d["session"],
            "protocol": d["protocol"],
            "experiment": d["experiment"],
            "classifier": d["classifier"],
            "modalities": "+".join(d["modalities"]),
            "reduction": d["reduction"],
            "k": d["k"],
            "hidden_dim": d["hidden_dim"],
            "epochs": d["epochs"],
            "seed": d["seed"],
            "n_train_subjects": d["n_train_subjects"],
            "n_val_subjects": d["n_val_subjects"],
            "n_test_subjects": d["n_test_subjects"],
            "train_subjects": ",".join(d["train_subjects"]),
            "val_subjects": ",".join(d["val_subjects"]),
            "test_subjects": ",".join(d["test_subjects"]),
            "n_train_samples": d["n_train_samples"],
            "n_val_samples": d["n_val_samples"],
            "n_test_samples": d["n_test_samples"],
            "n_raw_features": d["n_raw_features"],
            "n_used_features": d["n_used_features"],
            "accuracy": d["accuracy"],
            "macro_f1": d["macro_f1"],
            "balanced_accuracy": d["balanced_accuracy"],
        })

    if not rows:
        print("No results found.")
        return

    df = pd.DataFrame(rows)
    df = df.sort_values(["experiment", "classifier", "reduction", "k", "seed"])

    csv_path = RESULTS_ROOT / "FIXED_SUBJECT_SPLIT_RF_MLP_SESSION_A_RESULTS.csv"
    txt_path = RESULTS_ROOT / "FIXED_SUBJECT_SPLIT_RF_MLP_SESSION_A_RESULTS.txt"

    df.to_csv(csv_path, index=False)

    with open(txt_path, "w") as f:
        f.write("Fixed Subject-Disjoint Split Results — Session A\n")
        f.write("=" * 90 + "\n\n")
        f.write(f"Preprocessed root: {PREPROCESSED_ROOT}\n")
        f.write("Split: fixed subject-disjoint, 25 train / 6 val / 6 test\n")
        f.write("Classifiers: Random Forest and PyTorch MLP\n\n")

        for _, r in df.iterrows():
            f.write(f"Experiment : {r['experiment']}\n")
            f.write(f"Classifier : {r['classifier']}\n")
            f.write(f"Modalities : {r['modalities']}\n")
            f.write(f"Reduction  : {r['reduction']} | k={r['k']}\n")
            f.write(f"Seed       : {r['seed']}\n")
            f.write(f"Train subj : {r['train_subjects']}\n")
            f.write(f"Val subj   : {r['val_subjects']}\n")
            f.write(f"Test subj  : {r['test_subjects']}\n")
            f.write(f"N features : raw={r['n_raw_features']}, used={r['n_used_features']}\n")
            f.write(f"Accuracy   : {r['accuracy']}\n")
            f.write(f"Macro-F1   : {r['macro_f1']}\n")
            f.write(f"Bal Acc    : {r['balanced_accuracy']}\n")
            f.write("-" * 90 + "\n")

    print(f"Saved CSV: {csv_path}")
    print(f"Saved TXT: {txt_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--classifier", type=str, default=None, choices=["rf", "mlp"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--top", action="store_true")
    parser.add_argument("--collect", action="store_true")

    parser.add_argument("--reduction", type=str, default="none", choices=["none", "pca", "selectk"])
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.collect:
        collect_all()
        return

    if args.top:
        exp_list = [
            "gaze",
            "imu_right",
            "et_all_available",
            "wearable_all_available",
            "all_available",
            "gaze_pupils",
            "gaze_pupils_eda_rr",
        ]
    elif args.all:
        exp_list = list(EXPERIMENTS.keys())
    elif args.experiment:
        if args.experiment not in EXPERIMENTS:
            print("Available experiments:")
            for e in EXPERIMENTS:
                print(" ", e)
            raise ValueError(f"Unknown experiment: {args.experiment}")
        exp_list = [args.experiment]
    else:
        raise ValueError("Use --experiment EXP_NAME or --top or --all or --collect")

    if args.classifier is None:
        raise ValueError("Use --classifier rf or --classifier mlp")

    for exp in exp_list:
        run_one(
            experiment=exp,
            classifier=args.classifier,
            reduction=args.reduction,
            k=args.k,
            seed=args.seed,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
        )

    collect_all()


if __name__ == "__main__":
    main()