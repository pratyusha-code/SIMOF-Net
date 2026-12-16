#!/usr/bin/env python3
"""Leakage-safe grouped-CV study of ML-informed semantic ocular-token networks."""
import argparse
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


DATA = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
OUT = Path("/path/to/work_dir/hybrid_simof_results/session_A_grouped_cv")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-simof-net-icvgip"
MODALITIES = {
    "gaze": "gaze_features_sessionA_all.npy",
    "pupils": "pupils_features_sessionA_all.npy",
    "intensity": "intensity_features_sessionA_all.npy",
    "lbptop": "lbptop_features_sessionA_all.npy",
}
VARIANTS = [
    "descriptor_mlp", "descriptor_pca_mlp", "ml_augmented_mlp", "semantic_tokens",
    "gated_kd", "gated_kd_adv",
]
CLASSES = 9


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data():
    blocks = {name: [] for name in MODALITIES}
    labels, groups = [], []
    for subject in sorted(DATA.iterdir()):
        if not subject.is_dir() or not all((subject / file).exists() for file in MODALITIES.values()):
            continue
        loaded = {}
        for name, file in MODALITIES.items():
            x = np.load(subject / file).reshape(9, -1).astype(np.float32)
            loaded[name] = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if any(len(x) != 9 for x in loaded.values()):
            continue
        for name in MODALITIES:
            blocks[name].append(loaded[name])
        labels.extend(range(9))
        groups.extend([subject.name] * 9)
    return (
        {name: np.concatenate(parts) for name, parts in blocks.items()},
        np.asarray(labels, dtype=np.int64),
        np.asarray(groups),
    )


def scale_blocks(blocks, train_indices):
    result, scalers = {}, {}
    for name, x in blocks.items():
        scaler = StandardScaler().fit(x[train_indices])
        result[name] = scaler.transform(x).astype(np.float32)
        scalers[name] = scaler
    return result, scalers


def concatenate(blocks):
    return np.concatenate([blocks[name] for name in MODALITIES], axis=1)


def teacher_targets(x, y, groups, train_indices, seed):
    """Return strictly OOF probabilities for every outer-training sample."""
    probabilities = np.zeros((len(train_indices), CLASSES), dtype=np.float32)
    local_groups = groups[train_indices]
    inner = GroupKFold(n_splits=5)
    for fit_local, predict_local in inner.split(train_indices, y[train_indices], local_groups):
        model = ExtraTreesClassifier(
            n_estimators=600, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=seed,
        )
        model.fit(x[train_indices[fit_local]], y[train_indices[fit_local]])
        fold_probability = model.predict_proba(x[train_indices[predict_local]])
        probabilities[predict_local[:, None], model.classes_[None, :]] = fold_probability
    return probabilities


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coefficient):
        ctx.coefficient = coefficient
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


class HybridSIMOF(nn.Module):
    def __init__(self, input_dims, variant, subjects, dim=48, dropout=0.25):
        super().__init__()
        self.variant = variant
        self.names = list(MODALITIES)
        total = sum(input_dims.values()) + (CLASSES if variant == "ml_augmented_mlp" else 0)
        self.flat = nn.Sequential(
            nn.LayerNorm(total), nn.Linear(total, 128), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(128, dim), nn.GELU(),
        )
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(
                nn.LayerNorm(input_dims[name]), nn.Linear(input_dims[name], 64),
                nn.GELU(), nn.Dropout(dropout), nn.Linear(64, dim),
            )
            for name in self.names
        })
        self.modality = nn.Parameter(torch.randn(1, len(self.names), dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        self.reliability = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, CLASSES))
        self.subject_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, subjects))

    def forward(self, inputs, grl=0.0, modality_dropout=0.0):
        if self.variant in {"descriptor_mlp", "descriptor_pca_mlp", "ml_augmented_mlp"}:
            representation = self.flat(torch.cat(inputs, dim=1))
            return self.head(representation), representation, None
        tokens = torch.stack(
            [self.encoders[name](x) for name, x in zip(self.names, inputs)], dim=1
        ) + self.modality
        if self.training and modality_dropout:
            mask = torch.rand(tokens.shape[:2], device=tokens.device) < modality_dropout
            all_masked = mask.all(dim=1)
            mask[all_masked, 0] = False
            tokens = tokens.masked_fill(mask.unsqueeze(-1), 0)
        tokens = self.transformer(tokens)
        if self.variant in {"gated_kd", "gated_kd_adv"}:
            weights = torch.softmax(self.reliability(tokens).squeeze(-1), dim=1)
            representation = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        else:
            weights = torch.full(
                tokens.shape[:2], 1.0 / tokens.size(1), device=tokens.device
            )
            representation = tokens.mean(dim=1)
        subject_logits = (
            self.subject_head(Reverse.apply(representation, grl))
            if self.variant == "gated_kd_adv" and grl > 0 else None
        )
        return self.head(representation), representation, (weights, subject_logits)


def make_loader(blocks, y, subject_target, teacher, indices, batch, shuffle):
    tensors = [torch.from_numpy(blocks[name][indices]) for name in MODALITIES]
    tensors.extend([
        torch.from_numpy(y[indices]),
        torch.from_numpy(subject_target[indices]),
        torch.from_numpy(teacher[indices]),
    ])
    return DataLoader(TensorDataset(*tensors), batch_size=batch, shuffle=shuffle)


def train_epochs(model, loader, epochs, device, variant, lr=7e-4):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    for _ in range(epochs):
        model.train()
        for batch in loader:
            inputs = [x.to(device) for x in batch[:4]]
            y, subjects, teacher = [x.to(device) for x in batch[4:]]
            if variant == "ml_augmented_mlp":
                inputs.append(teacher)
            optimizer.zero_grad(set_to_none=True)
            logits, _, auxiliary = model(
                inputs, grl=0.08, modality_dropout=0.15 if "gated" in variant else 0.0
            )
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            if variant in {"gated_kd", "gated_kd_adv"}:
                temperature = 2.0
                distill = F.kl_div(
                    F.log_softmax(logits / temperature, dim=1),
                    teacher.clamp_min(1e-7), reduction="batchmean",
                ) * temperature * temperature
                loss = 0.65 * loss + 0.35 * distill
            if variant == "gated_kd_adv":
                loss = loss + 0.08 * F.cross_entropy(auxiliary[1], subjects)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()


@torch.no_grad()
def predict(model, blocks, indices, device, teacher=None):
    model.eval()
    tensors = [torch.from_numpy(blocks[name][indices]) for name in MODALITIES]
    if model.variant == "ml_augmented_mlp":
        if teacher is None:
            raise ValueError("ml_augmented_mlp requires leakage-safe teacher probabilities")
        tensors.append(torch.from_numpy(teacher[indices]))
    loader = DataLoader(TensorDataset(*tensors), batch_size=128)
    probabilities, reliabilities = [], []
    for batch in loader:
        logits, _, auxiliary = model([x.to(device) for x in batch])
        probabilities.append(torch.softmax(logits, 1).cpu().numpy())
        if auxiliary is not None:
            reliabilities.append(auxiliary[0].cpu().numpy())
    return np.concatenate(probabilities), (
        np.concatenate(reliabilities) if reliabilities else None
    )


def score(y, probability):
    prediction = probability.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
    }


def run(args):
    seed_all(args.seed)
    blocks, y, groups = load_data()
    unique_subjects = np.unique(groups)
    outer = GroupKFold(n_splits=5)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    all_rows, fold_summaries = [], []

    run_name = f"hybrid_{args.variant}__groupcv5__seed{args.seed}"
    out_dir = OUT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = wandb.init(
        entity=ENTITY, project=PROJECT, name=run_name, id=run_name, resume="allow",
        job_type="hybrid-dl-grouped-cv", tags=["ICVGIP", "hybrid-SIMOF", args.variant],
        config=vars(args),
    )

    for fold, (outer_train, outer_val) in enumerate(outer.split(y, y, groups), 1):
        scaled, _ = scale_blocks(blocks, outer_train)
        flat = concatenate(scaled)
        if args.variant == "descriptor_pca_mlp":
            pca = PCA(n_components=32, random_state=args.seed + fold).fit(flat[outer_train])
            projected = pca.transform(flat).astype(np.float32)
            scaled = {
                "gaze": projected,
                "pupils": np.zeros((len(y), 1), dtype=np.float32),
                "intensity": np.zeros((len(y), 1), dtype=np.float32),
                "lbptop": np.zeros((len(y), 1), dtype=np.float32),
            }
        teacher_local = teacher_targets(flat, y, groups, outer_train, args.seed + fold)
        teacher = np.full((len(y), CLASSES), 1 / CLASSES, dtype=np.float32)
        teacher[outer_train] = teacher_local
        outer_teacher = ExtraTreesClassifier(
            n_estimators=600, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=args.seed + fold,
        )
        outer_teacher.fit(flat[outer_train], y[outer_train])
        outer_probability = outer_teacher.predict_proba(flat[outer_val])
        teacher[np.ix_(outer_val, outer_teacher.classes_)] = outer_probability

        outer_subjects = np.unique(groups[outer_train])
        subject_map = {subject: i for i, subject in enumerate(outer_subjects)}
        subject_target = np.asarray([subject_map.get(subject, 0) for subject in groups])

        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed + fold)
        fit_local, stop_local = next(
            splitter.split(outer_train, y[outer_train], groups[outer_train])
        )
        fit_indices, stop_indices = outer_train[fit_local], outer_train[stop_local]
        model_args = dict(
            input_dims={name: x.shape[1] for name, x in scaled.items()},
            variant=args.variant, subjects=len(outer_subjects), dim=args.dim,
            dropout=args.dropout,
        )
        model = HybridSIMOF(**model_args).to(device)
        best_state, best_epoch, best_f1, stale = None, 0, -1.0, 0
        for epoch in range(1, args.max_epochs + 1):
            loader = make_loader(
                scaled, y, subject_target, teacher, fit_indices,
                args.batch_size, True,
            )
            train_epochs(model, loader, 1, device, args.variant, args.lr)
            stop_probability, _ = predict(model, scaled, stop_indices, device, teacher)
            stop_f1 = score(y[stop_indices], stop_probability)["macro_f1"]
            if stop_f1 > best_f1 + 1e-5:
                best_f1, best_epoch = stop_f1, epoch
                best_state = deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                stale = 0
            else:
                stale += 1
            if stale >= args.patience:
                break

        # Retrain from scratch on every outer-training subject for the selected epoch count.
        seed_all(args.seed + 100 * fold)
        model = HybridSIMOF(**model_args).to(device)
        full_loader = make_loader(
            scaled, y, subject_target, teacher, outer_train, args.batch_size, True
        )
        train_epochs(model, full_loader, best_epoch, device, args.variant, args.lr)
        probability, reliability = predict(model, scaled, outer_val, device, teacher)
        result = score(y[outer_val], probability)
        result.update({"fold": fold, "selected_epochs": best_epoch})
        fold_summaries.append(result)
        wb.log({f"outer/{key}": value for key, value in result.items()})

        for position, index in enumerate(outer_val):
            row = {
                "fold": fold, "subject": groups[index], "y_true": int(y[index]),
                "y_pred": int(probability[position].argmax()),
            }
            row.update({f"prob_{i}": float(probability[position, i]) for i in range(CLASSES)})
            if reliability is not None:
                row.update({
                    f"weight_{name}": float(reliability[position, i])
                    for i, name in enumerate(MODALITIES)
                })
            all_rows.append(row)
        torch.save(
            {"model_state": model.state_dict(), "model_args": model_args,
             "outer_train_subjects": outer_subjects.tolist(), "fold": fold},
            out_dir / f"fold_{fold}_model.pt",
        )
        print(fold, result, flush=True)

    predictions = pd.DataFrame(all_rows).sort_values(["subject", "y_true"])
    predictions.to_csv(out_dir / "grouped_oof_predictions.csv", index=False)
    pooled = score(predictions.y_true.to_numpy(), predictions[[f"prob_{i}" for i in range(CLASSES)]].to_numpy())
    summary = {
        "variant": args.variant, "seed": args.seed, "protocol": "5-fold outer subject-grouped CV",
        "epoch_selection": "inner subject-grouped holdout; outer fold untouched",
        "teacher": "ExtraTrees probabilities generated OOF inside each outer-training fold",
        "subjects": unique_subjects.tolist(), "folds": fold_summaries, "pooled": pooled,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for key, value in pooled.items():
        wb.summary[f"pooled/{key}"] = value
    artifact = wandb.Artifact(run_name, type="grouped-cv-evaluation", metadata=summary)
    artifact.add_file(str(out_dir / "summary.json"))
    artifact.add_file(str(out_dir / "grouped_oof_predictions.csv"))
    wb.log_artifact(artifact)
    wb.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--dim", type=int, default=48)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--max-epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=25)
    run(parser.parse_args())
