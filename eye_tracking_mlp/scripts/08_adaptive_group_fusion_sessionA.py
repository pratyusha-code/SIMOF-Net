#!/usr/bin/env python3
"""
Experiments 6-8 for EgoEmotion Session A using the same fixed subject-disjoint split.

Exp 6: sample-wise adaptive group fusion
Exp 7: emotion-aware (class-specific) adaptive fusion
Exp 8: hierarchical fusion + optional ablations / missing-group robustness

Groups:
  cardiac       = ecg + rr + ppg_nose
  autonomic     = eda
  ocular_facial = gaze + pupils + intensity + lbptop
  motion        = imu_right
"""

import argparse
import json
import random
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# =========================================================
# PATHS / CONSTANTS
# =========================================================
PREPROCESSED_ROOT = Path(
    "/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION"
)
RESULTS_ROOT = Path(
    "/path/to/work_dir/adaptive_group_fusion_results_sessionA"
)

EMOTIONS = [
    "Amused", "Angry", "Awe", "Content", "Disgust",
    "Excited", "Fear", "Neutral", "Sadness",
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

GROUPS = {
    "cardiac": ["ecg", "rr", "ppg_nose"],
    "autonomic": ["eda"],
    "ocular_facial": ["gaze", "pupils", "intensity", "lbptop"],
    "motion": ["imu_right"],
}

HIERARCHICAL_GROUPS = {
    "cardiac": ["ecg", "rr", "ppg_nose"],
    "autonomic": ["eda"],
    "ocular": ["gaze", "pupils"],
    "facial": ["intensity", "lbptop"],
    "motion": ["imu_right"],
}


# =========================================================
# REPRODUCIBILITY
# =========================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# DATA
# =========================================================
def get_subject_dirs():
    return sorted(
        p for p in PREPROCESSED_ROOT.iterdir()
        if p.is_dir() and p.name.isdigit()
    )


def load_subject_modality(subject_dir: Path, modality: str) -> np.ndarray:
    fpath = subject_dir / FEATURE_FILES[modality]
    if not fpath.exists():
        raise FileNotFoundError(f"Missing {fpath}")

    x = np.load(fpath, allow_pickle=True)
    if x.shape[0] != 9:
        raise ValueError(f"{fpath} expected 9 rows, got {x.shape}")
    if x.ndim != 2:
        x = x.reshape(9, -1)
    return x.astype(np.float64)


def build_group_dataset(group_map):
    x_by_group = {g: [] for g in group_map}
    y_all, subjects_all, used_subjects, skipped = [], [], [], []

    for sdir in get_subject_dirs():
        sid = sdir.name
        try:
            subject_groups = {}
            for group_name, modalities in group_map.items():
                parts = [load_subject_modality(sdir, m) for m in modalities]
                subject_groups[group_name] = np.concatenate(parts, axis=1)
        except Exception as exc:
            skipped.append({"subject": sid, "reason": str(exc)})
            continue

        for group_name in group_map:
            x_by_group[group_name].append(subject_groups[group_name])

        y_all.extend(range(9))
        subjects_all.extend([sid] * 9)
        used_subjects.append(sid)

    if not used_subjects:
        raise RuntimeError("No usable subjects were found.")

    x_by_group = {
        g: np.vstack(parts).astype(np.float64)
        for g, parts in x_by_group.items()
    }

    return (
        x_by_group,
        np.asarray(y_all, dtype=np.int64),
        np.asarray(subjects_all),
        used_subjects,
        skipped,
    )


def fixed_subject_split(subjects, seed=42):
    rng = np.random.RandomState(seed)
    subjects = np.array(sorted(subjects))
    rng.shuffle(subjects)

    n_test, n_val = 6, 6
    n_train = len(subjects) - n_val - n_test

    return (
        subjects[:n_train],
        subjects[n_train:n_train + n_val],
        subjects[n_train + n_val:],
    )


class GroupPreprocessor:
    def __init__(self):
        self.imputers = {}
        self.scalers = {}

    def fit_transform(self, x_by_group, mask):
        out = {}
        for group_name, x in x_by_group.items():
            imp = SimpleImputer(strategy="median")
            scaler = StandardScaler()

            x_train = imp.fit_transform(x[mask])
            x_train = scaler.fit_transform(x_train)

            self.imputers[group_name] = imp
            self.scalers[group_name] = scaler
            out[group_name] = x_train.astype(np.float32)
        return out

    def transform(self, x_by_group, mask):
        out = {}
        for group_name, x in x_by_group.items():
            z = self.imputers[group_name].transform(x[mask])
            z = self.scalers[group_name].transform(z)
            out[group_name] = z.astype(np.float32)
        return out


def make_loader(x_by_group, y, group_order, batch_size, shuffle):
    tensors = [
        torch.tensor(x_by_group[g], dtype=torch.float32)
        for g in group_order
    ]
    tensors.append(torch.tensor(y, dtype=torch.long))
    ds = TensorDataset(*tensors)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# =========================================================
# MODELS
# =========================================================
class Encoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, embedding_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class AdaptiveGroupFusion(nn.Module):
    """Experiment 6: one sample-wise weight per modality group."""

    def __init__(self, input_dims, hidden_dim=64, embedding_dim=32,
                 dropout=0.25, num_classes=9):
        super().__init__()
        self.group_order = list(input_dims)
        self.encoders = nn.ModuleDict({
            g: Encoder(input_dims[g], hidden_dim, embedding_dim, dropout)
            for g in self.group_order
        })
        gate_in = embedding_dim * len(self.group_order)
        self.gate = nn.Sequential(
            nn.Linear(gate_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(self.group_order)),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, xs, forced_drop=None):
        embeddings = [self.encoders[g](x) for g, x in zip(self.group_order, xs)]
        gate_logits = self.gate(torch.cat(embeddings, dim=1))

        if forced_drop is not None:
            gate_logits[:, forced_drop] = -1e9

        weights = torch.softmax(gate_logits, dim=1)
        fused = sum(
            weights[:, i:i + 1] * embeddings[i]
            for i in range(len(embeddings))
        )
        logits = self.classifier(fused)
        return logits, weights


class EmotionAwareFusion(nn.Module):
    """Experiment 7: class-specific group weights and group-wise class logits."""

    def __init__(self, input_dims, hidden_dim=64, embedding_dim=32,
                 dropout=0.25, num_classes=9):
        super().__init__()
        self.group_order = list(input_dims)
        self.num_classes = num_classes
        self.encoders = nn.ModuleDict({
            g: Encoder(input_dims[g], hidden_dim, embedding_dim, dropout)
            for g in self.group_order
        })
        self.group_heads = nn.ModuleDict({
            g: nn.Linear(embedding_dim, num_classes)
            for g in self.group_order
        })

        gate_in = embedding_dim * len(self.group_order)
        self.class_gate = nn.Sequential(
            nn.Linear(gate_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes * len(self.group_order)),
        )

    def forward(self, xs, forced_drop=None):
        embeddings = [self.encoders[g](x) for g, x in zip(self.group_order, xs)]
        group_logits = torch.stack(
            [self.group_heads[g](z) for g, z in zip(self.group_order, embeddings)],
            dim=2,
        )  # [B, C, G]

        gate_logits = self.class_gate(torch.cat(embeddings, dim=1))
        gate_logits = gate_logits.view(
            gate_logits.size(0), self.num_classes, len(self.group_order)
        )

        if forced_drop is not None:
            gate_logits[:, :, forced_drop] = -1e9

        weights = torch.softmax(gate_logits, dim=2)
        logits = torch.sum(weights * group_logits, dim=2)
        return logits, weights


class HierarchicalFusion(nn.Module):
    """
    Experiment 8:
      lower level: adaptive fusion inside cardiac and ocular/facial super-groups
      upper level: fusion of cardiac, autonomic, ocular-facial, and motion
    """

    def __init__(self, input_dims, hidden_dim=64, embedding_dim=32,
                 dropout=0.25, num_classes=9):
        super().__init__()
        self.group_order = list(input_dims)
        self.encoders = nn.ModuleDict({
            g: Encoder(input_dims[g], hidden_dim, embedding_dim, dropout)
            for g in self.group_order
        })

        self.cardio_members = ["cardiac", "autonomic"]
        self.visual_members = ["ocular", "facial"]

        self.cardio_gate = nn.Linear(embedding_dim * 2, 2)
        self.visual_gate = nn.Linear(embedding_dim * 2, 2)

        self.top_names = ["cardio_autonomic", "ocular_facial", "motion"]
        self.top_gate = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    @staticmethod
    def weighted_pair(z1, z2, gate_layer):
        w = torch.softmax(gate_layer(torch.cat([z1, z2], dim=1)), dim=1)
        fused = w[:, 0:1] * z1 + w[:, 1:2] * z2
        return fused, w

    def forward(self, xs, forced_drop=None):
        z = {
            g: self.encoders[g](x)
            for g, x in zip(self.group_order, xs)
        }

        cardio, cardio_w = self.weighted_pair(
            z["cardiac"], z["autonomic"], self.cardio_gate
        )
        visual, visual_w = self.weighted_pair(
            z["ocular"], z["facial"], self.visual_gate
        )
        motion = z["motion"]

        top_embeddings = [cardio, visual, motion]
        top_logits = self.top_gate(torch.cat(top_embeddings, dim=1))

        # Exp 8 robustness uses top-level indices:
        # 0=cardio_autonomic, 1=ocular_facial, 2=motion
        if forced_drop is not None:
            top_logits[:, forced_drop] = -1e9

        top_w = torch.softmax(top_logits, dim=1)
        fused = sum(
            top_w[:, i:i + 1] * top_embeddings[i]
            for i in range(3)
        )
        logits = self.classifier(fused)

        weights = {
            "cardio_lower": cardio_w,
            "visual_lower": visual_w,
            "top": top_w,
        }
        return logits, weights


# =========================================================
# TRAINING / EVALUATION
# =========================================================
def entropy_regularizer(weights):
    if isinstance(weights, dict):
        values = list(weights.values())
    else:
        values = [weights]

    entropies = []
    for w in values:
        entropy = -(w.clamp_min(1e-8) * w.clamp_min(1e-8).log()).sum(dim=-1).mean()
        entropies.append(entropy)
    return torch.stack(entropies).mean()


def train_epoch(model, loader, optimizer, criterion, device,
                entropy_weight=0.0, modality_dropout=0.0):
    model.train()
    running = 0.0

    for batch in loader:
        *xs, y = batch
        xs = [x.to(device) for x in xs]
        y = y.to(device)

        # Randomly zero complete input groups during training.
        if modality_dropout > 0:
            dropped_xs = []
            for x in xs:
                keep = (
                    torch.rand(x.size(0), 1, device=device) >= modality_dropout
                ).float()
                dropped_xs.append(x * keep)
            xs = dropped_xs

        optimizer.zero_grad()
        logits, weights = model(xs)
        loss = criterion(logits, y)

        # Negative entropy discourages immediate gate collapse.
        if entropy_weight > 0:
            loss = loss - entropy_weight * entropy_regularizer(weights)

        loss.backward()
        optimizer.step()
        running += loss.item() * y.size(0)

    return running / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device, forced_drop=None):
    model.eval()
    y_true, y_pred = [], []
    weight_store = []

    for batch in loader:
        *xs, y = batch
        xs = [x.to(device) for x in xs]
        logits, weights = model(xs, forced_drop=forced_drop)

        y_true.extend(y.numpy().tolist())
        y_pred.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())

        if isinstance(weights, dict):
            weight_store.append({
                k: v.cpu().numpy() for k, v in weights.items()
            })
        else:
            weight_store.append(weights.cpu().numpy())

    return np.asarray(y_true), np.asarray(y_pred), weight_store


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
    }


def save_gate_summary(weight_store, out_dir, model_kind, group_order):
    if not weight_store:
        return

    if model_kind == "hierarchical":
        merged = {}
        for key in weight_store[0]:
            merged[key] = np.concatenate([w[key] for w in weight_store], axis=0)

        rows = []
        for key, arr in merged.items():
            mean = arr.mean(axis=0)
            for i, value in enumerate(mean):
                rows.append({
                    "gate": key,
                    "index": i,
                    "mean_weight": float(value),
                })
        pd.DataFrame(rows).to_csv(out_dir / "mean_gate_weights.csv", index=False)
        return

    arr = np.concatenate(weight_store, axis=0)

    if model_kind == "emotion":
        # [N, C, G]
        mean = arr.mean(axis=0)
        rows = []
        for c, emotion in enumerate(EMOTIONS):
            for g_idx, group_name in enumerate(group_order):
                rows.append({
                    "emotion": emotion,
                    "group": group_name,
                    "mean_weight": float(mean[c, g_idx]),
                })
        pd.DataFrame(rows).to_csv(
            out_dir / "emotion_specific_gate_weights.csv", index=False
        )
    else:
        mean = arr.mean(axis=0)
        pd.DataFrame({
            "group": group_order,
            "mean_weight": mean,
        }).to_csv(out_dir / "mean_gate_weights.csv", index=False)


def build_model(model_kind, input_dims, args):
    common = dict(
        input_dims=input_dims,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        dropout=args.dropout,
        num_classes=9,
    )
    if model_kind == "adaptive":
        return AdaptiveGroupFusion(**common)
    if model_kind == "emotion":
        return EmotionAwareFusion(**common)
    if model_kind == "hierarchical":
        return HierarchicalFusion(**common)
    raise ValueError(model_kind)


def run(args):
    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )

    group_map = HIERARCHICAL_GROUPS if args.model == "hierarchical" else GROUPS
    group_order = list(group_map)

    x_all, y, subject_ids, used_subjects, skipped = build_group_dataset(group_map)
    train_subjects, val_subjects, test_subjects = fixed_subject_split(
        used_subjects, seed=args.seed
    )

    train_mask = np.isin(subject_ids, train_subjects)
    val_mask = np.isin(subject_ids, val_subjects)
    test_mask = np.isin(subject_ids, test_subjects)

    preprocessor = GroupPreprocessor()
    x_train = preprocessor.fit_transform(x_all, train_mask)
    x_val = preprocessor.transform(x_all, val_mask)
    x_test = preprocessor.transform(x_all, test_mask)

    y_train, y_val, y_test = y[train_mask], y[val_mask], y[test_mask]

    train_loader = make_loader(
        x_train, y_train, group_order, args.batch_size, True
    )
    val_loader = make_loader(
        x_val, y_val, group_order, args.batch_size, False
    )
    test_loader = make_loader(
        x_test, y_test, group_order, args.batch_size, False
    )

    input_dims = {g: x_train[g].shape[1] for g in group_order}
    model = build_model(args.model, input_dims, args).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    best_state = None
    best_val_f1 = -1.0
    best_epoch = -1
    stale = 0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            entropy_weight=args.entropy_weight,
            modality_dropout=args.modality_dropout,
        )

        val_true, val_pred, _ = predict(model, val_loader, device)
        val_f1 = f1_score(
            val_true, val_pred, average="macro", zero_division=0
        )

        if val_f1 > best_val_f1 + 1e-6:
            best_val_f1 = float(val_f1)
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch:03d} train_loss={train_loss:.4f} "
                f"val_macro_f1={val_f1:.4f} best={best_val_f1:.4f}"
            )

        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training failed to produce a checkpoint.")

    model.load_state_dict(best_state)

    y_true, y_pred, weight_store = predict(model, test_loader, device)
    test_metrics = metrics(y_true, y_pred)

    run_name = (
        f"exp{args.exp}_{args.model}"
        f"__hd{args.hidden_dim}_ed{args.embedding_dim}"
        f"__drop{args.dropout}_mdrop{args.modality_dropout}"
        f"__seed{args.seed}"
    )
    out_dir = RESULTS_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model_state": model.state_dict(),
        "input_dims": input_dims,
        "group_order": group_order,
        "args": vars(args),
    }, out_dir / "best_model.pt")

    pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "true_emotion": [EMOTIONS[i] for i in y_true],
        "pred_emotion": [EMOTIONS[i] for i in y_pred],
    }).to_csv(out_dir / "predictions.csv", index=False)

    with open(out_dir / "classification_report.txt", "w") as f:
        f.write(classification_report(
            y_true, y_pred, target_names=EMOTIONS, zero_division=0
        ))

    cm = confusion_matrix(y_true, y_pred, labels=range(9))
    pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).to_csv(
        out_dir / "confusion_matrix.csv"
    )

    save_gate_summary(weight_store, out_dir, args.model, group_order)

    summary = {
        "session": "A",
        "experiment_number": args.exp,
        "model": args.model,
        "protocol": "fixed_subject_disjoint_split",
        "groups": group_map,
        "group_order": group_order,
        "input_dims": input_dims,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "train_subjects": train_subjects.tolist(),
        "val_subjects": val_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
        "n_train_samples": int(len(y_train)),
        "n_val_samples": int(len(y_val)),
        "n_test_samples": int(len(y_test)),
        **test_metrics,
        "skipped": skipped,
        "hyperparameters": {
            "hidden_dim": args.hidden_dim,
            "embedding_dim": args.embedding_dim,
            "dropout": args.dropout,
            "modality_dropout": args.modality_dropout,
            "entropy_weight": args.entropy_weight,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
        },
    }

    # Experiment 8: group-removal robustness.
    if args.run_ablations:
        ablation_rows = []
        if args.model == "hierarchical":
            names = model.top_names
        else:
            names = group_order

        for idx, name in enumerate(names):
            yt, yp, _ = predict(model, test_loader, device, forced_drop=idx)
            m = metrics(yt, yp)
            ablation_rows.append({
                "dropped_group": name,
                **m,
                "macro_f1_drop": test_metrics["macro_f1"] - m["macro_f1"],
            })

        pd.DataFrame(ablation_rows).to_csv(
            out_dir / "group_drop_ablation.csv", index=False
        )
        summary["group_drop_ablation"] = ablation_rows

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ TEST RESULTS ================")
    print(f"Run directory : {out_dir}")
    print(f"Best epoch   : {best_epoch}")
    print(f"Val Macro-F1 : {best_val_f1:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test Bal Acc : {test_metrics['balanced_accuracy']:.4f}")


def collect_results():
    rows = []
    for path in sorted(RESULTS_ROOT.glob("*/summary.json")):
        d = json.loads(path.read_text())
        rows.append({
            "experiment_number": d["experiment_number"],
            "model": d["model"],
            "seed": d["seed"],
            "best_epoch": d["best_epoch"],
            "best_val_macro_f1": d["best_val_macro_f1"],
            "accuracy": d["accuracy"],
            "macro_f1": d["macro_f1"],
            "balanced_accuracy": d["balanced_accuracy"],
            "run_dir": str(path.parent),
        })

    if not rows:
        print("No adaptive-fusion results found.")
        return

    df = pd.DataFrame(rows).sort_values(
        ["experiment_number", "model", "seed"]
    )
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_ROOT / "EXP6_8_ADAPTIVE_FUSION_SESSION_A_RESULTS.csv"
    txt_path = RESULTS_ROOT / "EXP6_8_ADAPTIVE_FUSION_SESSION_A_RESULTS.txt"

    df.to_csv(csv_path, index=False)
    txt_path.write_text(df.to_string(index=False) + "\n")

    print(f"Saved CSV: {csv_path}")
    print(f"Saved TXT: {txt_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=int, choices=[6, 7, 8])
    p.add_argument(
        "--model",
        choices=["adaptive", "emotion", "hierarchical"],
    )
    p.add_argument("--collect", action="store_true")
    p.add_argument("--run-ablations", action="store_true")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--embedding-dim", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--modality-dropout", type=float, default=0.15)
    p.add_argument("--entropy-weight", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.collect:
        collect_results()
        return

    expected = {6: "adaptive", 7: "emotion", 8: "hierarchical"}
    if args.exp is None or args.model is None:
        raise ValueError(
            "Use --exp 6 --model adaptive, "
            "--exp 7 --model emotion, or "
            "--exp 8 --model hierarchical."
        )
    if expected[args.exp] != args.model:
        raise ValueError(
            f"Experiment {args.exp} must use --model {expected[args.exp]}"
        )

    run(args)


if __name__ == "__main__":
    main()
