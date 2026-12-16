#!/usr/bin/env python3
"""Inference-only missing-modality evaluation for saved SIMOF-Net checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from simof_model import SimofNet


def load_cache(path: Path, task: str):
    archive = np.load(path, allow_pickle=False)
    metadata = json.loads(str(archive["metadata_json"]))
    modalities = {
        name: archive[f"modality_{name}"] for name in metadata["modalities"]
    }
    return modalities, archive[f"label_{task}"].astype(np.int64), archive["subjects"].astype(str)


def normalize(modalities, scalers):
    output = {}
    for name, values in modalities.items():
        mean, scale = scalers[name]
        normalized = (values - mean) / scale
        output[name] = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return output


@torch.no_grad()
def predict(model, modalities, indices, dropped, device, batch_size):
    model.eval()
    predictions = []
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        inputs = {
            name: torch.from_numpy(values[batch_indices]).float().to(device)
            for name, values in modalities.items()
        }
        clean = {name: model.encoders[name](inputs[name]) for name in model.modalities}
        stacked = torch.stack([clean[name] for name in model.modalities], dim=1)
        masked = torch.zeros(stacked.shape[:2], dtype=torch.bool, device=device)
        for name in dropped:
            masked[:, model.modalities.index(name)] = True
        tokens = torch.where(masked.unsqueeze(-1), model.mask_tokens, stacked)
        fused = model.fusion(tokens + model.modality_embeddings).mean(dim=1)
        predictions.append(model.emotion_head(fused).argmax(dim=-1).cpu().numpy())
    return np.concatenate(predictions)


def metrics(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--task", default="quadrant4")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 21, 42, 84, 123])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    raw_modalities, labels, subjects = load_cache(args.cache, args.task)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    pooled = defaultdict(lambda: defaultdict(lambda: {"labels": [], "predictions": []}))
    fold_rows = []

    for seed in args.seeds:
        seed_dir = args.root / args.task / f"simof__seed{seed}"
        for fold_dir in sorted(seed_dir.glob("fold_*")):
            checkpoint = torch.load(fold_dir / "best_model.pt", map_location=device)
            summary = json.loads((fold_dir / "summary.json").read_text())
            test_indices = np.flatnonzero(np.isin(subjects, summary["test_subjects"]))
            normalized = normalize(raw_modalities, checkpoint["scalers"])
            model = SimofNet(
                modality_dims=checkpoint["modality_dims"],
                num_classes=checkpoint["num_classes"],
                num_subjects=len(checkpoint["subject_map"]),
                **checkpoint["model_config"],
            ).to(device)
            model.load_state_dict(checkpoint["model_state"])
            conditions = {"all": ()}
            conditions.update({f"without_{name}": (name,) for name in model.modalities})
            for condition, dropped in conditions.items():
                y_pred = predict(model, normalized, test_indices, dropped, device, args.batch_size)
                y_true = labels[test_indices]
                result = metrics(y_true, y_pred)
                fold_rows.append({
                    "seed": seed,
                    "fold": int(fold_dir.name.split("_")[-1]),
                    "condition": condition,
                    "dropped_modalities": "+".join(dropped) or "none",
                    **result,
                })
                pooled[condition][seed]["labels"].append(y_true)
                pooled[condition][seed]["predictions"].append(y_pred)

    seed_rows = []
    for condition in pooled:
        for seed in args.seeds:
            rows = [
                row for row in fold_rows
                if row["condition"] == condition and row["seed"] == seed
            ]
            seed_rows.append({
                "condition": condition,
                "seed": seed,
                "accuracy": float(np.mean([row["accuracy"] for row in rows])),
                "macro_f1": float(np.mean([row["macro_f1"] for row in rows])),
            })

    aggregate = []
    for condition in pooled:
        rows = [row for row in seed_rows if row["condition"] == condition]
        aggregate.append({
            "condition": condition,
            "accuracy_mean": float(np.mean([row["accuracy"] for row in rows])),
            "accuracy_std": float(np.std([row["accuracy"] for row in rows], ddof=1)),
            "macro_f1_mean": float(np.mean([row["macro_f1"] for row in rows])),
            "macro_f1_std": float(np.std([row["macro_f1"] for row in rows], ddof=1)),
        })

    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("fold_metrics.csv", fold_rows), ("seed_metrics.csv", seed_rows), ("aggregate.csv", aggregate)):
        with (args.output / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    (args.output / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
