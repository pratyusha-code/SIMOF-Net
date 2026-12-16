#!/usr/bin/env python3
"""Session-A to Session-B transfer with held-out subjects in every outer fold."""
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


CACHE = Path("/path/to/work_dir/cvip_eye_tracking_mlp_cache")
OUT = Path("/path/to/work_dir/hybrid_simof_results/cross_session_A_to_B")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-simof-net-icvgip"
MODALITIES = ["gaze", "pupils", "intensity", "lbptop"]
SHARED_ORIGINAL = [0, 1, 3, 4, 5, 6, 8]
LABEL_MAP = {label: index for index, label in enumerate(SHARED_ORIGINAL)}


def load(session):
    data = np.load(CACHE / f"session_{session}" / "aligned_samples.npz")
    mask = np.isin(data["y"], SHARED_ORIGINAL)
    blocks = {name: data[f"X__{name}"][mask].astype(np.float32) for name in MODALITIES}
    labels = np.asarray([LABEL_MAP[int(label)] for label in data["y"][mask]], dtype=np.int64)
    return blocks, labels, data["subjects"][mask].astype(str)


class CrossSessionMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 48),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(48, 7),
        )

    def forward(self, x):
        return self.network(x)


def score(y, probability):
    prediction = probability.argmax(1)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
    }, prediction


@torch.no_grad()
def infer(model, x, device):
    model.eval()
    output = []
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=128)
    for (batch,) in loader:
        output.append(torch.softmax(model(batch.to(device)), 1).cpu().numpy())
    return np.concatenate(output)


def fit_model(x, y, epochs, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = CrossSessionMLP(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-3)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=32, shuffle=True,
    )
    for _ in range(epochs):
        model.train()
        for batch, target in loader:
            batch, target = batch.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch), target, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
    return model


def main(seed=42):
    a_blocks, a_y, a_groups = load("A")
    b_blocks, b_y, b_groups = load("B")
    a_flat = np.concatenate([a_blocks[name] for name in MODALITIES], 1)
    b_flat = np.concatenate([b_blocks[name] for name in MODALITIES], 1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    outer = GroupKFold(n_splits=5)
    rows, fold_results = [], []

    run_name = f"cross_session_A_to_B__heldout_subjects__seed{seed}"
    out_dir = OUT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = wandb.init(
        entity=ENTITY, project=PROJECT, id=run_name, name=run_name, resume="allow",
        job_type="cross-session-evaluation",
        tags=["ICVGIP", "cross-session", "held-out-subjects"],
        config={"seed": seed, "shared_classes": SHARED_ORIGINAL, "modalities": MODALITIES},
    )

    subjects = np.unique(a_groups)
    dummy = np.arange(len(subjects))
    for fold, (train_subject_positions, test_subject_positions) in enumerate(
        outer.split(dummy, groups=subjects), 1
    ):
        train_subjects = subjects[train_subject_positions]
        test_subjects = subjects[test_subject_positions]
        a_train = np.flatnonzero(np.isin(a_groups, train_subjects))
        b_test = np.flatnonzero(np.isin(b_groups, test_subjects))

        scaler = StandardScaler().fit(a_flat[a_train])
        xa = scaler.transform(a_flat).astype(np.float32)
        xb = scaler.transform(b_flat).astype(np.float32)

        inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + fold)
        fit_local, stop_local = next(
            inner.split(a_train, a_y[a_train], a_groups[a_train])
        )
        fit_indices, stop_indices = a_train[fit_local], a_train[stop_local]
        best_epoch, best_f1, best_state, stale = 1, -1.0, None, 0
        model = CrossSessionMLP(xa.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2e-3)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(xa[fit_indices]), torch.from_numpy(a_y[fit_indices])),
            batch_size=32, shuffle=True,
        )
        for epoch in range(1, 141):
            model.train()
            for batch, target in loader:
                batch, target = batch.to(device), target.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(batch), target, label_smoothing=0.05)
                loss.backward()
                optimizer.step()
            validation = infer(model, xa[stop_indices], device)
            value = score(a_y[stop_indices], validation)[0]["macro_f1"]
            if value > best_f1 + 1e-5:
                best_epoch, best_f1 = epoch, value
                best_state = deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
                stale = 0
            else:
                stale += 1
            if stale >= 20:
                break

        model = fit_model(xa[a_train], a_y[a_train], best_epoch, seed + 100 * fold, device)
        dl_probability = infer(model, xb[b_test], device)
        dl_result, dl_prediction = score(b_y[b_test], dl_probability)

        ml = ExtraTreesClassifier(
            n_estimators=800, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=seed + fold,
        )
        ml.fit(xa[a_train], a_y[a_train])
        ml_probability = np.zeros((len(b_test), 7), dtype=np.float32)
        ml_probability[:, ml.classes_] = ml.predict_proba(xb[b_test])
        ml_result, ml_prediction = score(b_y[b_test], ml_probability)
        fold_row = {
            "fold": fold, "selected_epochs": best_epoch,
            "train_subjects": train_subjects.tolist(), "test_subjects": test_subjects.tolist(),
            "dl": dl_result, "extratrees": ml_result,
        }
        fold_results.append(fold_row)
        wb.log({
            "fold": fold, "selected_epochs": best_epoch,
            **{f"dl/{key}": value for key, value in dl_result.items()},
            **{f"extratrees/{key}": value for key, value in ml_result.items()},
        })
        for position, index in enumerate(b_test):
            row = {
                "fold": fold, "subject": b_groups[index], "y_true": int(b_y[index]),
                "dl_pred": int(dl_prediction[position]), "extratrees_pred": int(ml_prediction[position]),
            }
            row.update({f"dl_prob_{i}": float(dl_probability[position, i]) for i in range(7)})
            row.update({f"ml_prob_{i}": float(ml_probability[position, i]) for i in range(7)})
            rows.append(row)
        torch.save(model.state_dict(), out_dir / f"fold_{fold}_model.pt")
        print(fold, dl_result, ml_result, flush=True)

    frame = pd.DataFrame(rows).sort_values(["subject", "y_true"])
    frame.to_csv(out_dir / "cross_session_predictions.csv", index=False)
    dl_probability = frame[[f"dl_prob_{i}" for i in range(7)]].to_numpy()
    ml_probability = frame[[f"ml_prob_{i}" for i in range(7)]].to_numpy()
    dl_pooled = score(frame.y_true.to_numpy(), dl_probability)[0]
    ml_pooled = score(frame.y_true.to_numpy(), ml_probability)[0]
    summary = {
        "protocol": "train Session A / test Session B on held-out subjects in 5 outer folds",
        "shared_classes_original_indices": SHARED_ORIGINAL,
        "n_session_A_training_pool": int(len(a_y)),
        "n_session_B_evaluation": int(len(b_y)),
        "folds": fold_results, "dl_pooled": dl_pooled, "extratrees_pooled": ml_pooled,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    for method in ["dl_pooled", "extratrees_pooled"]:
        for key, value in summary[method].items():
            wb.summary[f"{method}/{key}"] = value
    artifact = wandb.Artifact(run_name, type="cross-session-evaluation", metadata=summary)
    artifact.add_file(str(summary_path))
    artifact.add_file(str(out_dir / "cross_session_predictions.csv"))
    wb.log_artifact(artifact)
    wb.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
