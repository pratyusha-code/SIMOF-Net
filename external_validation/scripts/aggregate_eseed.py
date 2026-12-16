#!/usr/bin/env python3
"""Aggregate eSEE-d run summaries across fixed random seeds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


TASKS = ("arousal3", "valence3", "state4")
SEEDS = (7, 21, 42, 84, 123)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path, required=True)
    args = parser.parse_args()

    aggregate = {
        "dataset": "eSEE-d Version 2",
        "protocol": "five-fold subject-disjoint with inner subject holdout",
        "seeds": list(SEEDS),
        "tasks": {},
    }
    rows = []
    for task in TASKS:
        summaries = []
        for seed in SEEDS:
            path = args.output_root / task / f"simof__seed{seed}" / "summary.json"
            if not path.exists():
                raise FileNotFoundError(path)
            summary = json.loads(path.read_text())
            if len(summary["folds"]) != 5:
                raise ValueError(f"{path} has {len(summary['folds'])} folds, expected 5")
            summaries.append(summary)
        task_result = {"seed_results": {}}
        for summary in summaries:
            seed = str(summary["seed"])
            task_result["seed_results"][seed] = {
                metric: summary[f"test_{metric}_mean"] for metric in METRICS
            }
        for metric in METRICS:
            values = np.asarray(
                [summary[f"test_{metric}_mean"] for summary in summaries],
                dtype=float,
            )
            mean = float(values.mean())
            sample_std = float(values.std(ddof=1))
            ci_half_width = float(2.776 * sample_std / np.sqrt(len(values)))
            task_result[metric] = {
                "mean": mean,
                "sample_std_across_seeds": sample_std,
                "ci95_low": mean - ci_half_width,
                "ci95_high": mean + ci_half_width,
            }
            rows.append(
                {
                    "task": task,
                    "metric": metric,
                    "mean": mean,
                    "sample_std_across_seeds": sample_std,
                    "ci95_low": mean - ci_half_width,
                    "ci95_high": mean + ci_half_width,
                }
            )
        aggregate["tasks"][task] = task_result

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(aggregate, indent=2) + "\n")
    args.csv_output.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
