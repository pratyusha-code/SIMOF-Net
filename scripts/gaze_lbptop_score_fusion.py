#!/usr/bin/env python3
"""OOF-selected score fusion of gaze and LBP-TOP visual representations."""
import json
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
OUT = Path("/path/to/work_dir/icvgip_gaze_lbptop_score_fusion_sessionA")
FILES = {"gaze": "gaze_features_sessionA_all.npy", "lbptop": "lbptop_features_sessionA_all.npy"}
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-icvgip-improvements-sessionA"
RUN = "gaze_lbptop_score_fusion_v1"
SEED = 42


def estimator():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesClassifier(
            n_estimators=1000, max_depth=8, min_samples_leaf=1,
            max_features=0.5, class_weight="balanced",
            random_state=SEED, n_jobs=16,
        )),
    ])


def ordered_proba(model, x):
    p = model.predict_proba(x)
    out = np.zeros((len(x), 9))
    out[:, model.classes_.astype(int)] = p
    return out


def score(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }


def run():
    x = {name: [] for name in FILES}
    y, groups, subjects = [], [], []
    for subject in sorted(p for p in ROOT.iterdir() if p.is_dir() and p.name.isdigit()):
        for name, filename in FILES.items():
            x[name].append(np.load(subject / filename).reshape(9, -1))
        y.extend(range(9))
        groups.extend([subject.name] * 9)
        subjects.append(subject.name)
    x = {name: np.vstack(parts) for name, parts in x.items()}
    y, groups = np.asarray(y), np.asarray(groups)

    rng = np.random.RandomState(SEED)
    shuffled = np.asarray(sorted(subjects))
    rng.shuffle(shuffled)
    dev_subjects = np.concatenate([shuffled[:-12], shuffled[-12:-6]])
    test_subjects = shuffled[-6:]
    dev = np.flatnonzero(np.isin(groups, dev_subjects))
    test = np.flatnonzero(np.isin(groups, test_subjects))

    oof = {name: np.zeros((len(dev), 9)) for name in FILES}
    cv = GroupKFold(n_splits=5)
    for train_pos, valid_pos in cv.split(dev, y[dev], groups[dev]):
        train_idx, valid_idx = dev[train_pos], dev[valid_pos]
        for name in FILES:
            model = estimator().fit(x[name][train_idx], y[train_idx])
            oof[name][valid_pos] = ordered_proba(model, x[name][valid_idx])

    rows = []
    for alpha in np.linspace(0, 1, 11):
        probability = alpha * oof["gaze"] + (1 - alpha) * oof["lbptop"]
        rows.append({"gaze_weight": float(alpha), **score(y[dev], probability.argmax(axis=1))})
    weight_results = pd.DataFrame(rows).sort_values(["macro_f1", "accuracy"], ascending=False)
    selected_weight = float(weight_results.iloc[0]["gaze_weight"])

    test_p = {}
    for name in FILES:
        model = estimator().fit(x[name][dev], y[dev])
        test_p[name] = ordered_proba(model, x[name][test])
    fused = selected_weight * test_p["gaze"] + (1 - selected_weight) * test_p["lbptop"]
    test_pred = fused.argmax(axis=1)
    test_metrics = score(y[test], test_pred)

    OUT.mkdir(parents=True, exist_ok=True)
    weight_results.to_csv(OUT / "development_weight_selection.csv", index=False)
    pd.DataFrame({"subject": groups[test], "y_true": y[test], "y_pred": test_pred}).to_csv(
        OUT / "test_predictions.csv", index=False
    )
    summary = {
        "hypothesis": "score fusion stabilizes complementary gaze and dynamic eye-texture evidence",
        "selection": "gaze weight selected on pooled subject-grouped OOF macro_f1",
        "selected_gaze_weight": selected_weight,
        "selected_lbptop_weight": 1 - selected_weight,
        "development": {
            k: float(weight_results.iloc[0][k])
            for k in ["accuracy", "macro_f1", "balanced_accuracy"]
        },
        "test": test_metrics,
        "development_subjects": dev_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    wb = wandb.init(
        entity=ENTITY, project=PROJECT, id=RUN, name=RUN,
        job_type="visual-score-fusion",
        tags=["ICVGIP", "gaze", "LBP-TOP", "grouped-CV"],
        config=summary, resume="allow",
    )
    wb.log({"weight_selection": wandb.Table(dataframe=weight_results)})
    wb.log({f"cv/selected/{k}": v for k, v in summary["development"].items()})
    wb.log({f"test/selected/{k}": v for k, v in test_metrics.items()})
    artifact = wandb.Artifact(f"{RUN}-results", type="evaluation", metadata=summary)
    for path in OUT.iterdir():
        artifact.add_file(str(path), name=path.name)
    wb.log_artifact(artifact)
    wb.finish()
    print(weight_results.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
