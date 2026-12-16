#!/usr/bin/env python3
"""Plot saved five-seed CEAP-360VR test-time missing-modality results."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

source = Path("experiment_results/missing_modality_ceap_quadrant4_simof/aggregate.csv")
output = Path("icvgip2026_paper/images/experiment_visuals")
output.mkdir(parents=True, exist_ok=True)

with source.open() as handle:
    rows = list(csv.DictReader(handle))

labels = {
    "all": "All inputs",
    "without_physiology": "Without\nphysiology",
    "without_ocular": "Without\nocular",
    "without_head": "Without\nhead motion",
}
x = np.arange(len(rows))
width = 0.35
accuracy = np.array([float(row["accuracy_mean"]) for row in rows]) * 100
accuracy_std = np.array([float(row["accuracy_std"]) for row in rows]) * 100
macro_f1 = np.array([float(row["macro_f1_mean"]) for row in rows]) * 100
macro_f1_std = np.array([float(row["macro_f1_std"]) for row in rows]) * 100

fig, axis = plt.subplots(figsize=(7.4, 3.8), constrained_layout=True)
accuracy_bars = axis.bar(x - width / 2, accuracy, width, yerr=accuracy_std,
                         capsize=4, color="#3478b8", label="Accuracy")
f1_bars = axis.bar(x + width / 2, macro_f1, width, yerr=macro_f1_std,
                   capsize=4, color="#d05a3a", label="Macro-F1")
axis.set_xticks(x, [labels[row["condition"]] for row in rows])
axis.set_ylabel("Performance (%)")
axis.set_title("CEAP-360VR: Test-Time Missing-Modality Evaluation")
axis.set_ylim(0, max(accuracy + accuracy_std) + 8)
axis.grid(axis="y", alpha=0.22)
axis.legend(frameon=False, ncol=2, loc="upper right")
for bars in (accuracy_bars, f1_bars):
    axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)

fig.savefig(output / "ceap_modality_masking_robustness.png", dpi=300,
            bbox_inches="tight")
fig.savefig(output / "ceap_modality_masking_robustness.pdf",
            bbox_inches="tight")
