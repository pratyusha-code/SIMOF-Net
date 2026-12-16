#!/usr/bin/env python3
"""Aggregate matched five-seed/five-fold model comparisons."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import precision_score, recall_score

ROOT = Path("/path/to/work_dir/SIMOF-Net_Reproducible_Experiments/outputs")
RESULTS = Path("/path/to/work_dir/SIMOF-Net_Reproducible_Experiments/results")
KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall"]


def missing_metrics(fold: Path):
    rows = list(csv.DictReader((fold / "predictions.csv").open()))
    y = np.asarray([int(row["label"]) for row in rows])
    p = np.asarray([int(row["prediction"]) for row in rows])
    return {
        "macro_precision": float(precision_score(y, p, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, p, average="macro", zero_division=0)),
    }


records = []
for dataset in ("eseed", "ceap"):
    for task_dir in sorted((ROOT / dataset).iterdir()):
        if not task_dir.is_dir():
            continue
        grouped = {}
        for run in task_dir.iterdir():
            if not run.is_dir() or "__seed" not in run.name:
                continue
            model, seed_text = run.name.split("__seed")
            folds, parameters = [], None
            for summary_path in sorted(run.glob("fold_*/summary.json")):
                summary = json.loads(summary_path.read_text())
                metrics = dict(summary["test"])
                if "macro_precision" not in metrics:
                    metrics.update(missing_metrics(summary_path.parent))
                parameters = parameters or summary.get("parameter_count")
                folds.append(metrics)
            if len(folds) == 5:
                if parameters is None:
                    checkpoint = torch.load(
                        run / "fold_1/best_model.pt", map_location="cpu"
                    )
                    parameters = sum(
                        tensor.numel() for tensor in checkpoint["model_state"].values()
                    )
                grouped.setdefault(model, []).append({
                    "seed": int(seed_text),
                    **{key: float(np.mean([fold[key] for fold in folds])) for key in KEYS},
                    "parameters": parameters,
                })
        for model, seeds in grouped.items():
            if len(seeds) != 5:
                continue
            row = {"dataset": dataset, "task": task_dir.name, "model": model,
                   "seeds": len(seeds), "parameters": seeds[0]["parameters"]}
            for key in KEYS:
                values = np.asarray([seed[key] for seed in seeds])
                row[f"{key}_mean"] = float(values.mean())
                row[f"{key}_std"] = float(values.std(ddof=1))
            records.append(row)

RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / "matched_comparison.json").write_text(json.dumps(records, indent=2) + "\n")
with (RESULTS / "matched_comparison.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
for row in records:
    print(json.dumps(row, sort_keys=True))
