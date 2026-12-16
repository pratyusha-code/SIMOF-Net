#!/usr/bin/env python3
from pathlib import Path
import json
import csv

RESULTS_ROOT = Path("/path/to/work_dir/cvip_eye_tracking_mlp_results_sklearn")

OUT_TXT = RESULTS_ROOT / "ALL_SESSION_A_B_MLP_LOGO_RESULTS.txt"
OUT_CSV = RESULTS_ROOT / "ALL_SESSION_A_B_MLP_LOGO_RESULTS.csv"

rows = []

for p in sorted(RESULTS_ROOT.glob("session_*/*/seed_*/summary.json")):
    d = json.loads(p.read_text())

    rows.append({
        "session": d.get("session", ""),
        "experiment": d.get("experiment", ""),
        "modalities": "+".join(d.get("modalities", [])),
        "n_subjects": d.get("n_subjects", ""),
        "n_samples": d.get("n_samples", ""),
        "mean_fold_accuracy": d.get("mean_fold_accuracy", ""),
        "std_fold_accuracy": d.get("std_fold_accuracy", ""),
        "mean_fold_macro_f1": d.get("mean_fold_macro_f1", ""),
        "std_fold_macro_f1": d.get("std_fold_macro_f1", ""),
        "pooled_accuracy": d.get("pooled_accuracy", ""),
        "pooled_macro_f1": d.get("pooled_macro_f1", ""),
        "pooled_balanced_accuracy": d.get("pooled_balanced_accuracy", ""),
        "backend": d.get("backend", ""),
    })

rows.sort(key=lambda r: (r["session"], r["experiment"]))

RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

with OUT_CSV.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
        "session", "experiment", "modalities", "n_subjects", "n_samples",
        "mean_fold_accuracy", "std_fold_accuracy",
        "mean_fold_macro_f1", "std_fold_macro_f1",
        "pooled_accuracy", "pooled_macro_f1", "pooled_balanced_accuracy", "backend"
    ])
    writer.writeheader()
    writer.writerows(rows)

with OUT_TXT.open("w") as f:
    f.write("CVIP / ICVGIP Eye-Tracking + Grouped Physiology MLP Results\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"Results root: {RESULTS_ROOT}\n")
    f.write("Protocol: LOGO subject-independent evaluation\n")
    f.write("Model: sklearn MLPClassifier\n\n")

    if not rows:
        f.write("No summary.json files found yet.\n")
    else:
        for session in ["A", "B"]:
            session_rows = [r for r in rows if r["session"] == session]
            f.write("\n")
            f.write("=" * 80 + "\n")
            f.write(f"SESSION {session}\n")
            f.write("=" * 80 + "\n\n")

            if not session_rows:
                f.write("No results yet.\n")
                continue

            for r in session_rows:
                f.write(f"Experiment: {r['experiment']}\n")
                f.write(f"Modalities : {r['modalities']}\n")
                f.write(f"N subjects : {r['n_subjects']}\n")
                f.write(f"N samples  : {r['n_samples']}\n")
                f.write(f"Mean Fold Accuracy  : {r['mean_fold_accuracy']}\n")
                f.write(f"Std Fold Accuracy   : {r['std_fold_accuracy']}\n")
                f.write(f"Mean Fold Macro-F1  : {r['mean_fold_macro_f1']}\n")
                f.write(f"Std Fold Macro-F1   : {r['std_fold_macro_f1']}\n")
                f.write(f"Pooled Accuracy     : {r['pooled_accuracy']}\n")
                f.write(f"Pooled Macro-F1     : {r['pooled_macro_f1']}\n")
                f.write(f"Pooled Balanced Acc : {r['pooled_balanced_accuracy']}\n")
                f.write(f"Backend             : {r['backend']}\n")
                f.write("-" * 80 + "\n")

print(f"Saved TXT: {OUT_TXT}")
print(f"Saved CSV: {OUT_CSV}")