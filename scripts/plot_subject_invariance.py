#!/usr/bin/env python3
"""Aggregate genuine SIMOF-Net subject-adversary diagnostics and draw curves."""

from pathlib import Path
import csv
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("experiment_results/subject_invariance_validation")
OUT = Path("icvgip2026_paper/images/experiment_visuals")
OUT.mkdir(parents=True, exist_ok=True)


def histories(dataset, setting="full"):
    runs = []
    for path in sorted((ROOT / dataset / setting).rglob("history.csv")):
        with path.open() as handle:
            rows = [{key: float(value) for key, value in row.items()}
                    for row in csv.DictReader(handle)]
        runs.append(rows)
    return runs


def binned_curve(runs, bins=10):
    points = [[] for _ in range(bins)]
    for run in runs:
        for index, row in enumerate(run):
            progress = index / max(1, len(run) - 1)
            bucket = min(bins - 1, int(progress * bins))
            points[bucket].append((
                row["train_subject_discriminator_balanced_accuracy"] * 100,
                row["validation_accuracy"] * 100,
                row["validation_macro_f1"] * 100,
            ))
    return [np.asarray(bucket) for bucket in points if bucket]


fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.35), constrained_layout=True)
specification = {
    "ego": ("egoEMOTION", 100 / 23),
    "ceap": ("CEAP-360VR", 100 / 20),
}
for axis, (dataset, (title, chance)) in zip(axes, specification.items()):
    curve = binned_curve(histories(dataset))
    means = np.asarray([values.mean(axis=0) for values in curve])
    stds = np.asarray([values.std(axis=0, ddof=1) for values in curve])
    axis.plot(means[:, 0], means[:, 1], marker="o", linewidth=1.8,
              color="#2864a5", label="Emotion accuracy")
    axis.plot(means[:, 0], means[:, 2], marker="s", linewidth=1.8,
              color="#d05a3a", label="Emotion Macro-F1")
    axis.fill_between(means[:, 0], means[:, 1] - stds[:, 1],
                      means[:, 1] + stds[:, 1], color="#2864a5", alpha=0.12)
    axis.fill_between(means[:, 0], means[:, 2] - stds[:, 2],
                      means[:, 2] + stds[:, 2], color="#d05a3a", alpha=0.12)
    axis.axvline(chance, color="#555555", linestyle="--", linewidth=1.2,
                 label=f"Subject chance ({chance:.1f}%)")
    axis.set_title(title)
    axis.set_xlabel("Subject-discriminator balanced accuracy (%)")
    axis.grid(alpha=0.22)
axes[0].set_ylabel("Validation performance (%)")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.08),
           ncol=3, frameon=False)
fig.savefig(OUT / "subject_discriminator_tradeoff.png", dpi=300,
            bbox_inches="tight")
fig.savefig(OUT / "subject_discriminator_tradeoff.pdf", bbox_inches="tight")


def aggregate_test(dataset, setting):
    values = []
    for path in (ROOT / dataset / setting).rglob("summary.json"):
        if not path.parent.name.startswith("fold_"):
            continue
        data = json.loads(path.read_text())
        values.append((data["test"]["accuracy"], data["test"]["macro_f1"]))
    array = np.asarray(values).reshape(5, 5, 2).mean(axis=1)
    return array.mean(axis=0) * 100, array.std(axis=0, ddof=1) * 100


summary = {}
for dataset in specification:
    summary[dataset] = {}
    for setting in ("no_adversary", "full"):
        mean, std = aggregate_test(dataset, setting)
        summary[dataset][setting] = {
            "accuracy_mean": mean[0], "accuracy_seed_std": std[0],
            "macro_f1_mean": mean[1], "macro_f1_seed_std": std[1],
        }
    diagnostics = []
    for run in histories(dataset):
        best = max(run, key=lambda row: row["validation_macro_f1"])
        diagnostics.append(best["train_subject_discriminator_balanced_accuracy"])
    values = np.asarray(diagnostics) * 100
    summary[dataset]["full"]["subject_balanced_accuracy_mean"] = values.mean()
    summary[dataset]["full"]["subject_balanced_accuracy_fold_std"] = values.std(ddof=1)
(OUT / "subject_invariance_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
