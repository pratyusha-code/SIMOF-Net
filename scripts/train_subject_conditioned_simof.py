#!/usr/bin/env python3
"""Subject-conditioned Session-B recognition using unlabeled Session-A prototypes."""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


CACHE_ROOT = Path("/path/to/work_dir/table4_aligned_cache")
OUT_ROOT = Path("/path/to/work_dir/hybrid_simof_results/table4_subject_conditioned")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-simof-net-icvgip"
CONFIGS = {
    "wearable": ["ecg", "eda", "rr"],
    "egocentric": ["pupils", "intensity", "gaze", "lbptop", "ppg_nose", "imu_right"],
    "all": [
        "ecg", "eda", "rr", "pupils", "intensity", "gaze", "lbptop",
        "ppg_nose", "imu_right",
    ],
}
SHARED = [0, 1, 3, 4, 5, 6, 8]
LABEL_MAP = {label: index for index, label in enumerate(SHARED)}


def load(session, cache, modalities):
    data = np.load(cache / f"session_{session}" / "aligned_samples.npz")
    mask = np.isin(data["y"], SHARED)
    x = np.concatenate([data[f"X__{name}"][mask] for name in modalities], 1)
    y = np.asarray([LABEL_MAP[int(value)] for value in data["y"][mask]], dtype=np.int64)
    return x.astype(np.float32), y, data["subjects"][mask].astype(str)


def prototypes(x, subjects):
    return {subject: x[subjects == subject].mean(0) for subject in np.unique(subjects)}


def conditioned(x, subjects, subject_prototypes):
    p = np.stack([subject_prototypes[subject] for subject in subjects])
    return np.concatenate([x, p, x - p], 1).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(dimension), nn.Linear(dimension, 128), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(128, 48), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(48, 7),
        )

    def forward(self, x):
        return self.network(x)


@torch.no_grad()
def probabilities(model, x, device):
    model.eval()
    values = []
    for (batch,) in DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=128):
        values.append(torch.softmax(model(batch.to(device)), 1).cpu().numpy())
    return np.concatenate(values)


def metrics(y, probability):
    prediction = probability.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
    }, prediction


def train_with_inner_selection(x, y, groups, outer_train, seed, device):
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    fit_local, stop_local = next(split.split(outer_train, y[outer_train], groups[outer_train]))
    fit_indices, stop_indices = outer_train[fit_local], outer_train[stop_local]

    def initialize(value):
        random.seed(value)
        np.random.seed(value)
        torch.manual_seed(value)
        return MLP(x.shape[1]).to(device)

    model = initialize(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-3)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x[fit_indices]), torch.from_numpy(y[fit_indices])),
        batch_size=32, shuffle=True,
    )
    best_epoch, best_f1, stale = 1, -1.0, 0
    for epoch in range(1, 141):
        model.train()
        for batch, target in loader:
            batch, target = batch.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), target, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
        value = metrics(y[stop_indices], probabilities(model, x[stop_indices], device))[0]["macro_f1"]
        if value > best_f1 + 1e-5:
            best_f1, best_epoch, stale = value, epoch, 0
        else:
            stale += 1
        if stale >= 20:
            break

    model = initialize(seed + 1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-3)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x[outer_train]), torch.from_numpy(y[outer_train])),
        batch_size=32, shuffle=True,
    )
    for _ in range(best_epoch):
        model.train()
        for batch, target in loader:
            batch, target = batch.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), target, label_smoothing=0.05)
            loss.backward()
            optimizer.step()
    return model, best_epoch


def main(seed=42, config="egocentric", gpu=0):
    cache = CACHE_ROOT / config
    modalities = CONFIGS[config]
    out_root = OUT_ROOT / config
    a_x, _, a_groups = load("A", cache, modalities)
    b_x, b_y, b_groups = load("B", cache, modalities)
    subjects = np.unique(b_groups)
    outer = GroupKFold(n_splits=5)
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    rows, folds = [], []
    run_name = f"subject_conditioned_simof__{config}__sessionB_groupcv5__seed{seed}"
    out_dir = out_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = wandb.init(
        entity=ENTITY, project=PROJECT, id=run_name, name=run_name, resume="allow",
        job_type="subject-conditioned-cross-session",
        tags=["ICVGIP", "subject-conditioning", "Session-B", config],
        config={
            "seed": seed, "shared_classes": SHARED, "table4_configuration": config,
            "modalities": modalities,
        },
    )

    dummy = np.arange(len(subjects))
    for fold, (train_positions, test_positions) in enumerate(outer.split(dummy, groups=subjects), 1):
        train_subjects, test_subjects = subjects[train_positions], subjects[test_positions]
        train = np.flatnonzero(np.isin(b_groups, train_subjects))
        test = np.flatnonzero(np.isin(b_groups, test_subjects))
        scaler = StandardScaler().fit(b_x[train])
        b_scaled = scaler.transform(b_x).astype(np.float32)
        a_scaled = scaler.transform(a_x).astype(np.float32)
        subject_prototypes = prototypes(a_scaled, a_groups)
        b_conditioned = conditioned(b_scaled, b_groups, subject_prototypes)

        baseline, baseline_epochs = train_with_inner_selection(
            b_scaled, b_y, b_groups, train, seed + fold, device
        )
        proposed, proposed_epochs = train_with_inner_selection(
            b_conditioned, b_y, b_groups, train, seed + 100 + fold, device
        )
        base_probability = probabilities(baseline, b_scaled[test], device)
        proposed_probability = probabilities(proposed, b_conditioned[test], device)
        base_metrics, base_prediction = metrics(b_y[test], base_probability)
        proposed_metrics, proposed_prediction = metrics(b_y[test], proposed_probability)
        folds.append({
            "fold": fold, "test_subjects": test_subjects.tolist(),
            "baseline_epochs": baseline_epochs, "proposed_epochs": proposed_epochs,
            "baseline": base_metrics, "subject_conditioned": proposed_metrics,
        })
        wb.log({
            "fold": fold,
            **{f"baseline/{key}": value for key, value in base_metrics.items()},
            **{f"conditioned/{key}": value for key, value in proposed_metrics.items()},
        })
        for position, index in enumerate(test):
            row = {
                "fold": fold, "subject": b_groups[index], "y_true": int(b_y[index]),
                "baseline_pred": int(base_prediction[position]),
                "conditioned_pred": int(proposed_prediction[position]),
            }
            row.update({f"baseline_prob_{i}": float(base_probability[position, i]) for i in range(7)})
            row.update({f"conditioned_prob_{i}": float(proposed_probability[position, i]) for i in range(7)})
            rows.append(row)
        torch.save(proposed.state_dict(), out_dir / f"fold_{fold}_conditioned_model.pt")
        print(fold, base_metrics, proposed_metrics, flush=True)

    frame = pd.DataFrame(rows).sort_values(["subject", "y_true"])
    frame.to_csv(out_dir / "predictions.csv", index=False)
    baseline_result = metrics(
        frame.y_true, frame[[f"baseline_prob_{i}" for i in range(7)]].to_numpy()
    )[0]
    conditioned_result = metrics(
        frame.y_true, frame[[f"conditioned_prob_{i}" for i in range(7)]].to_numpy()
    )[0]
    summary = {
        "table4_configuration": config,
        "modalities": modalities,
        "protocol": "Session-B 5-fold held-out-subject evaluation",
        "calibration": "unlabeled per-subject Session-A mean descriptor prototype",
        "baseline": baseline_result, "subject_conditioned": conditioned_result,
        "improvement_points": {
            key: 100 * (conditioned_result[key] - baseline_result[key])
            for key in baseline_result
        },
        "folds": folds,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    for group in ["baseline", "subject_conditioned", "improvement_points"]:
        for key, value in summary[group].items():
            wb.summary[f"{group}/{key}"] = value
    artifact = wandb.Artifact(run_name, type="subject-conditioned-evaluation", metadata=summary)
    artifact.add_file(str(summary_path))
    artifact.add_file(str(out_dir / "predictions.csv"))
    wb.log_artifact(artifact)
    wb.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", choices=CONFIGS, default="egocentric")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    main(args.seed, args.config, args.gpu)
