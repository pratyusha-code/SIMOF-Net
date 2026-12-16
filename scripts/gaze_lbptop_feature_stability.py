#!/usr/bin/env python3
"""Leakage-safe feature-count ablation for gaze + LBP-TOP early fusion."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
OUT = Path("/path/to/work_dir/icvgip_gaze_lbptop_feature_stability_sessionA")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-icvgip-improvements-sessionA"
RUN = "gaze_lbptop_feature_stability_v1"
SEED = 42


def model(k):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if k != "all":
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.append(("model", ExtraTreesClassifier(
        n_estimators=1000, max_depth=8, min_samples_leaf=1,
        max_features=0.5, class_weight="balanced",
        random_state=SEED, n_jobs=16,
    )))
    return Pipeline(steps)


def score(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def run():
    xs, y, groups, subjects = [], [], [], []
    for subject in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.isdigit()):
        gaze = np.load(subject / "gaze_features_sessionA_all.npy").reshape(9, -1)
        lbptop = np.load(subject / "lbptop_features_sessionA_all.npy").reshape(9, -1)
        xs.append(np.concatenate([gaze, lbptop], axis=1))
        y.extend(range(9))
        groups.extend([subject.name] * 9)
        subjects.append(subject.name)
    x, y, groups = np.vstack(xs), np.asarray(y), np.asarray(groups)

    rng = np.random.RandomState(SEED)
    shuffled = np.asarray(sorted(subjects))
    rng.shuffle(shuffled)
    dev_subjects = np.concatenate([shuffled[:-12], shuffled[-12:-6]])
    test_subjects = shuffled[-6:]
    dev = np.flatnonzero(np.isin(groups, dev_subjects))
    test = np.flatnonzero(np.isin(groups, test_subjects))

    rows, fold_rows = [], []
    cv = GroupKFold(n_splits=5)
    for k in [16, 24, 32, 40, 48, "all"]:
        oof = np.full(len(dev), -1, dtype=int)
        for fold, (train_pos, valid_pos) in enumerate(
            cv.split(dev, y[dev], groups[dev]), start=1
        ):
            train_idx, valid_idx = dev[train_pos], dev[valid_pos]
            fitted = model(k).fit(x[train_idx], y[train_idx])
            pred = fitted.predict(x[valid_idx])
            oof[valid_pos] = pred
            fold_rows.append({"k": str(k), "fold": fold, **score(y[valid_idx], pred)})
        rows.append({"k": str(k), **score(y[dev], oof)})

    cv_results = pd.DataFrame(rows).sort_values(["macro_f1", "accuracy"], ascending=False)
    selected_text = str(cv_results.iloc[0]["k"])
    selected_k = "all" if selected_text == "all" else int(selected_text)
    fitted = model(selected_k).fit(x[dev], y[dev])
    test_pred = fitted.predict(x[test])
    test_metrics = score(y[test], test_pred)

    OUT.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(OUT / "cv_feature_count.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "fold_metrics.csv", index=False)
    pd.DataFrame({"subject": groups[test], "y_true": y[test], "y_pred": test_pred}).to_csv(
        OUT / "test_predictions.csv", index=False
    )
    summary = {
        "hypothesis": "removing unstable gaze/LBP-TOP descriptors improves cross-subject early fusion",
        "selection_metric": "pooled grouped-development OOF macro_f1",
        "selected_k": selected_text,
        "development": {
            metric: float(cv_results.iloc[0][metric])
            for metric in ["accuracy", "macro_f1", "balanced_accuracy"]
        },
        "test": test_metrics,
        "development_subjects": dev_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    wb = wandb.init(
        entity=ENTITY, project=PROJECT, id=RUN, name=RUN,
        job_type="visual-feature-ablation",
        tags=["ICVGIP", "gaze", "LBP-TOP", "feature-selection", "grouped-CV"],
        config=summary, resume="allow",
    )
    wb.log({"feature_count_cv": wandb.Table(dataframe=cv_results)})
    wb.log({f"cv/selected/{k}": v for k, v in summary["development"].items()})
    wb.log({f"test/selected/{k}": v for k, v in test_metrics.items()})
    artifact = wandb.Artifact(f"{RUN}-results", type="evaluation", metadata=summary)
    for path in OUT.iterdir():
        artifact.add_file(str(path), name=path.name)
    wb.log_artifact(artifact)
    wb.finish()
    print(cv_results.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
