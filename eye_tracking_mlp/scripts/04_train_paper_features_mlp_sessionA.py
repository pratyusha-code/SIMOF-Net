#!/usr/bin/env python3
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore", category=ConvergenceWarning)

PREPROCESSED_ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
RESULTS_ROOT = Path("/path/to/work_dir/paper_features_mlp_results")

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
    # single physiological / wearable
    "ecg": ["ecg"],
    "eda": ["eda"],
    "rr": ["rr"],
    "ppg_nose": ["ppg_nose"],
    "imu_right": ["imu_right"],

    # single eye-tracking / egocentric-glasses features
    "pupils": ["pupils"],
    "intensity": ["intensity"],
    "gaze": ["gaze"],
    "lbptop": ["lbptop"],

    # grouped paper-style fusions
    "phys_ecg_eda_rr": ["ecg", "eda", "rr"],
    "wearable_all_available": ["ecg", "eda", "rr", "ppg_nose", "imu_right"],
    "et_all_available": ["pupils", "intensity", "gaze", "lbptop"],
    "all_available": ["ecg", "eda", "rr", "ppg_nose", "imu_right", "pupils", "intensity", "gaze", "lbptop"],

    # your selected compact fusion ideas
    "gaze_pupils": ["gaze", "pupils"],
    "gaze_pupils_eda_rr": ["gaze", "pupils", "eda", "rr"],
    "gaze_pupils_ecg_rr": ["gaze", "pupils", "ecg", "rr"],
    "gaze_pupils_ecg_eda": ["gaze", "pupils", "ecg", "eda"],
}


def get_subject_dirs():
    subs = []
    for p in sorted(PREPROCESSED_ROOT.iterdir()):
        if p.is_dir() and p.name.isdigit():
            subs.append(p)
    return subs


def load_subject_feature(subject_dir, modalities):
    xs = []

    for m in modalities:
        fname = FEATURE_FILES[m]
        fpath = subject_dir / fname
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
    y = np.array(y_all, dtype=int)
    groups = np.array(groups)

    return X, y, groups, used_subjects, skipped


def train_logo_mlp(experiment_name, modalities, seed=42):
    print(f"\nRunning: {experiment_name}")
    print(f"Modalities: {modalities}")

    X, y, groups, used_subjects, skipped = build_dataset(modalities)

    logo = LeaveOneGroupOut()

    y_true_all = []
    y_pred_all = []
    fold_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups), start=1):
        test_subject = groups[test_idx][0]

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        clf = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=16,
            learning_rate_init=1e-3,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=seed + fold_idx,
        )

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        mf1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        bacc = balanced_accuracy_score(y_test, y_pred)

        fold_rows.append({
            "fold": fold_idx,
            "test_subject": test_subject,
            "accuracy": acc,
            "macro_f1": mf1,
            "balanced_accuracy": bacc,
        })

        y_true_all.extend(y_test.tolist())
        y_pred_all.extend(y_pred.tolist())

        print(f"[{experiment_name}] fold {fold_idx:02d}/{len(used_subjects)} subject={test_subject} acc={acc:.4f} mf1={mf1:.4f}")

    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)

    pooled_acc = accuracy_score(y_true_all, y_pred_all)
    pooled_mf1 = f1_score(y_true_all, y_pred_all, average="macro", zero_division=0)
    pooled_bacc = balanced_accuracy_score(y_true_all, y_pred_all)

    fold_df = pd.DataFrame(fold_rows)

    out_dir = RESULTS_ROOT / "session_A" / experiment_name / f"seed_{seed}"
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
        "modalities": modalities,
        "seed": seed,
        "n_subjects": len(used_subjects),
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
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
        "backend": "sklearn_mlp_paper_features",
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
            "modalities": "+".join(d["modalities"]),
            "n_subjects": d["n_subjects"],
            "n_samples": d["n_samples"],
            "n_features": d["n_features"],
            "mean_fold_accuracy": d["mean_fold_accuracy"],
            "std_fold_accuracy": d["std_fold_accuracy"],
            "mean_fold_macro_f1": d["mean_fold_macro_f1"],
            "std_fold_macro_f1": d["std_fold_macro_f1"],
            "pooled_accuracy": d["pooled_accuracy"],
            "pooled_macro_f1": d["pooled_macro_f1"],
            "pooled_balanced_accuracy": d["pooled_balanced_accuracy"],
        })

    if not rows:
        print("No result summaries found.")
        return

    rows = sorted(rows, key=lambda r: r["experiment"])
    df = pd.DataFrame(rows)

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS_ROOT / "SESSION_A_PAPER_FEATURES_MLP_RESULTS.csv"
    txt_path = RESULTS_ROOT / "SESSION_A_PAPER_FEATURES_MLP_RESULTS.txt"

    df.to_csv(csv_path, index=False)

    with open(txt_path, "w") as f:
        f.write("Session A Paper-Feature MLP Results\n")
        f.write("=" * 80 + "\n")
        f.write(f"Preprocessed root: {PREPROCESSED_ROOT}\n")
        f.write("Protocol: LOGO subject-independent\n")
        f.write("Classifier: sklearn MLPClassifier\n\n")

        for _, r in df.iterrows():
            f.write(f"Experiment: {r['experiment']}\n")
            f.write(f"Modalities : {r['modalities']}\n")
            f.write(f"N subjects : {r['n_subjects']}\n")
            f.write(f"N samples  : {r['n_samples']}\n")
            f.write(f"N features : {r['n_features']}\n")
            f.write(f"Mean Fold Accuracy : {r['mean_fold_accuracy']}\n")
            f.write(f"Mean Fold Macro-F1 : {r['mean_fold_macro_f1']}\n")
            f.write(f"Pooled Accuracy    : {r['pooled_accuracy']}\n")
            f.write(f"Pooled Macro-F1    : {r['pooled_macro_f1']}\n")
            f.write("-" * 80 + "\n")

    print(f"Saved CSV: {csv_path}")
    print(f"Saved TXT: {txt_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.collect:
        collect_all()
        return

    if args.all:
        for exp_name, modalities in EXPERIMENTS.items():
            train_logo_mlp(exp_name, modalities, seed=args.seed)
        collect_all()
        return

    if args.experiment is None:
        raise ValueError("Use --experiment EXP_NAME or --all or --collect")

    if args.experiment not in EXPERIMENTS:
        print("Available experiments:")
        for k in EXPERIMENTS:
            print(" ", k)
        raise ValueError(f"Unknown experiment: {args.experiment}")

    train_logo_mlp(args.experiment, EXPERIMENTS[args.experiment], seed=args.seed)
    collect_all()


if __name__ == "__main__":
    main()