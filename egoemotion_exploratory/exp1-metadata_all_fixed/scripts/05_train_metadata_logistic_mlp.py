#!/usr/bin/env python3
import os
import json
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight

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

parser.add_argument("--run_logistic", action="store_true")
parser.add_argument("--run_mlp", action="store_true")

parser.add_argument("--logistic_C", type=float, default=1.0)
parser.add_argument("--max_iter", type=int, default=2000)

parser.add_argument("--mlp_hidden", type=str, default="256,128")
parser.add_argument("--mlp_alpha", type=float, default=1e-4)
parser.add_argument("--mlp_lr", type=float, default=1e-3)
parser.add_argument("--mlp_max_iter", type=int, default=300)

args = parser.parse_args()


# =========================================================
# HELPERS
# =========================================================

def set_seed(seed):
    np.random.seed(seed)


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


def evaluate_model(model, X, y, class_names, out_dir, prefix):
    y_pred = model.predict(X)

    acc = accuracy_score(y, y_pred)
    macro_f1 = f1_score(y, y_pred, average="macro")
    weighted_f1 = f1_score(y, y_pred, average="weighted")

    report_text = classification_report(
        y,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    report_dict = classification_report(
        y,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    cm = confusion_matrix(y, y_pred)

    metrics = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }

    with open(os.path.join(out_dir, f"{prefix}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(out_dir, f"{prefix}_classification_report.txt"), "w") as f:
        f.write(report_text)

    pd.DataFrame(report_dict).transpose().to_csv(
        os.path.join(out_dir, f"{prefix}_classification_report.csv")
    )

    pd.DataFrame({
        "y_true": y,
        "y_pred": y_pred,
        "true_label": [class_names[i] for i in y],
        "pred_label": [class_names[i] for i in y_pred],
    }).to_csv(os.path.join(out_dir, f"{prefix}_predictions.csv"), index=False)

    save_confusion_matrix(
        cm,
        class_names,
        os.path.join(out_dir, f"{prefix}_confusion_matrix.png"),
        title=f"{prefix} confusion matrix",
    )

    print(f"\n================ {prefix.upper()} TEST RESULTS ================")
    print(f"Accuracy   : {acc:.4f}")
    print(f"Macro F1   : {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print("\nClassification Report:")
    print(report_text)

    return metrics


# =========================================================
# MAIN
# =========================================================

def main():
    set_seed(args.seed)
    ensure_dir(args.out_dir)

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

    print("X:", X.shape)
    print("y:", y.shape)
    print("subjects:", subjects.shape)
    print("class_names:", class_names)
    print("channel_names:", channel_names)

    # Replace NaN/inf safely
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # Flatten metadata windows: 16 x 128 = 2048
    X_flat = X.reshape(X.shape[0], -1)
    print("X_flat:", X_flat.shape)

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

    X_train_raw = X_flat[train_idx]
    y_train = y[train_idx]

    X_val_raw = X_flat[val_idx]
    y_val = y[val_idx]

    X_test_raw = X_flat[test_idx]
    y_test = y[test_idx]

    # Fit scaler on train only
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)
    X_test = scaler.transform(X_test_raw)

    # Save basic class distribution
    dist_rows = []
    for split_name, yy in [
        ("train", y_train),
        ("val", y_val),
        ("test", y_test),
    ]:
        unique, counts = np.unique(yy, return_counts=True)
        for u, c in zip(unique, counts):
            dist_rows.append({
                "split": split_name,
                "class_id": int(u),
                "class_name": class_names[int(u)],
                "count": int(c),
            })

    pd.DataFrame(dist_rows).to_csv(
        os.path.join(args.out_dir, "class_distribution.csv"),
        index=False,
    )

    # If neither is given, run both
    if not args.run_logistic and not args.run_mlp:
        args.run_logistic = True
        args.run_mlp = True

    all_metrics = {}

    # =====================================================
    # LOGISTIC REGRESSION
    # =====================================================
    if args.run_logistic:
        print("\nTraining Logistic Regression...")

        logreg = LogisticRegression(
            C=args.logistic_C,
            penalty="l2",
            solver="saga",
            max_iter=args.max_iter,
            class_weight="balanced",
            n_jobs=-1,
            random_state=args.seed,
            verbose=1,
        )

        logreg.fit(X_train, y_train)

        val_pred = logreg.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        val_acc = accuracy_score(y_val, val_pred)

        print(f"Logistic Val Acc: {val_acc:.4f}")
        print(f"Logistic Val Macro F1: {val_f1:.4f}")

        metrics = evaluate_model(
            logreg,
            X_test,
            y_test,
            class_names,
            args.out_dir,
            prefix="logistic",
        )
        metrics["val_accuracy"] = float(val_acc)
        metrics["val_macro_f1"] = float(val_f1)
        all_metrics["logistic"] = metrics

    # =====================================================
    # MLP CLASSIFIER
    # =====================================================
    if args.run_mlp:
        print("\nTraining sklearn MLP...")

        hidden = tuple(int(x.strip()) for x in args.mlp_hidden.split(",") if x.strip())

        mlp = MLPClassifier(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            alpha=args.mlp_alpha,
            batch_size=128,
            learning_rate_init=args.mlp_lr,
            max_iter=args.mlp_max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=args.seed,
            verbose=True,
        )

        mlp.fit(X_train, y_train)

        val_pred = mlp.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        val_acc = accuracy_score(y_val, val_pred)

        print(f"MLP Val Acc: {val_acc:.4f}")
        print(f"MLP Val Macro F1: {val_f1:.4f}")

        metrics = evaluate_model(
            mlp,
            X_test,
            y_test,
            class_names,
            args.out_dir,
            prefix="mlp",
        )
        metrics["val_accuracy"] = float(val_acc)
        metrics["val_macro_f1"] = float(val_f1)
        metrics["hidden_layers"] = args.mlp_hidden
        metrics["alpha"] = float(args.mlp_alpha)
        metrics["lr"] = float(args.mlp_lr)
        all_metrics["mlp"] = metrics

    with open(os.path.join(args.out_dir, "all_baseline_metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("\nSaved outputs to:", args.out_dir)


if __name__ == "__main__":
    main()