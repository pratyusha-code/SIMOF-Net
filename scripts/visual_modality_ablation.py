#!/usr/bin/env python3
"""Subject-grouped ocular modality ablation, with one CV-selected test evaluation."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
OUT = Path("/path/to/work_dir/icvgip_visual_modality_ablation_sessionA")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-icvgip-improvements-sessionA"
RUN = "visual_modality_ablation_v1"
SEED = 42
FILES = {
    "gaze": "gaze_features_sessionA_all.npy",
    "pupils": "pupils_features_sessionA_all.npy",
    "intensity": "intensity_features_sessionA_all.npy",
    "lbptop": "lbptop_features_sessionA_all.npy",
}


def load():
    blocks = {k: [] for k in FILES}
    y, groups, subjects = [], [], []
    for subject in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.isdigit()):
        for name, filename in FILES.items():
            blocks[name].append(np.load(subject / filename).reshape(9, -1))
        y.extend(range(9))
        groups.extend([subject.name] * 9)
        subjects.append(subject.name)
    return {k: np.vstack(v) for k, v in blocks.items()}, np.asarray(y), np.asarray(groups), subjects


def split(subjects):
    rng = np.random.RandomState(SEED)
    s = np.asarray(sorted(subjects))
    rng.shuffle(s)
    return np.concatenate([s[:-12], s[-12:-6]]), s[-6:]


def model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesClassifier(
            n_estimators=1000,
            max_depth=8,
            min_samples_leaf=1,
            max_features=0.5,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=16,
        )),
    ])


def scores(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def run():
    blocks, y, groups, subjects = load()
    dev_subjects, test_subjects = split(subjects)
    dev = np.flatnonzero(np.isin(groups, dev_subjects))
    test = np.flatnonzero(np.isin(groups, test_subjects))

    # Gaze is the established visual anchor; ablate which additional ocular cues help it.
    candidates = [("gaze",)]
    extras = ["pupils", "intensity", "lbptop"]
    for size in range(1, len(extras) + 1):
        candidates.extend(tuple(["gaze", *subset]) for subset in combinations(extras, size))

    cv = GroupKFold(n_splits=5)
    summary_rows, fold_rows = [], []
    for modalities in candidates:
        name = "+".join(modalities)
        x = np.concatenate([blocks[m] for m in modalities], axis=1)
        oof = np.full(len(dev), -1, dtype=int)
        for fold, (train_pos, valid_pos) in enumerate(
            cv.split(dev, y[dev], groups[dev]), start=1
        ):
            train_idx, valid_idx = dev[train_pos], dev[valid_pos]
            estimator = model()
            estimator.fit(x[train_idx], y[train_idx])
            pred = estimator.predict(x[valid_idx])
            oof[valid_pos] = pred
            fold_rows.append({"modalities": name, "fold": fold, **scores(y[valid_idx], pred)})
        summary_rows.append({"modalities": name, "n_features": x.shape[1], **scores(y[dev], oof)})

    cv_results = pd.DataFrame(summary_rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    )
    # Macro-F1 is predeclared as the selection metric for the balanced nine-class task.
    selected = cv_results.iloc[0]["modalities"]
    selected_modalities = selected.split("+")
    selected_x = np.concatenate([blocks[m] for m in selected_modalities], axis=1)
    final_model = model()
    final_model.fit(selected_x[dev], y[dev])
    test_pred = final_model.predict(selected_x[test])
    test_scores = scores(y[test], test_pred)

    OUT.mkdir(parents=True, exist_ok=True)
    cv_results.to_csv(OUT / "cv_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "fold_metrics.csv", index=False)
    pd.DataFrame({
        "subject": groups[test],
        "y_true": y[test],
        "y_pred": test_pred,
    }).to_csv(OUT / "selected_test_predictions.csv", index=False)
    summary = {
        "hypothesis": "some ocular modalities complement gaze while others add cross-subject noise",
        "selection_metric": "pooled development OOF macro_f1",
        "selected_modalities": selected_modalities,
        "selected_cv": {
            "modalities": str(cv_results.iloc[0]["modalities"]),
            "n_features": int(cv_results.iloc[0]["n_features"]),
            "accuracy": float(cv_results.iloc[0]["accuracy"]),
            "macro_f1": float(cv_results.iloc[0]["macro_f1"]),
            "balanced_accuracy": float(cv_results.iloc[0]["balanced_accuracy"]),
        },
        "test": test_scores,
        "development_subjects": dev_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    wb = wandb.init(
        entity=ENTITY, project=PROJECT, id=RUN, name=RUN,
        job_type="visual-ablation",
        tags=["ICVGIP", "visual", "ablation", "grouped-CV"],
        config=summary,
        resume="allow",
    )
    table = wandb.Table(dataframe=cv_results)
    wb.log({"visual_modality_cv": table})
    wb.log({f"test/selected/{k}": v for k, v in test_scores.items()})
    artifact = wandb.Artifact(f"{RUN}-results", type="evaluation", metadata=summary)
    for path in OUT.iterdir():
        artifact.add_file(str(path), name=path.name)
    wb.log_artifact(artifact)
    wb.finish()
    print(cv_results.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
