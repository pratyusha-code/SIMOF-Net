#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import wandb
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DATA_ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
OUTPUT_ROOT = Path("/path/to/work_dir/icvgip_incremental_results_sessionA")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-icvgip-improvements-sessionA"
SEED = 42
N_JOBS = 16

EMOTIONS = ["Amused", "Angry", "Awe", "Content", "Disgust", "Excited", "Fear", "Neutral", "Sadness"]
FEATURE_FILES = {
    "ecg": "ecg_features_sessionA_all.npy",
    "eda": "eda_features_sessionA_all.npy",
    "rr": "rr_features_sessionA_all.npy",
    "ppg_nose": "ppg_nose_features_sessionA_all.npy",
    "imu_right": "imu_right_features_sessionA_all.npy",
    "pupils": "pupils_features_sessionA_all.npy",
    "intensity": "intensity_features_sessionA_all.npy",
    "gaze": "gaze_features_sessionA_all.npy",
    "lbptop": "lbptop_features_sessionA_all.npy",
}
MODALITY_GROUPS = {
    "gaze": ["gaze"],
    "ocular_facial": ["gaze", "pupils", "intensity", "lbptop"],
    "gaze_pupils_eda_rr": ["gaze", "pupils", "eda", "rr"],
}


def load_data(modalities):
    xs, ys, groups = [], [], []
    subjects = sorted(p for p in DATA_ROOT.iterdir() if p.is_dir() and p.name.isdigit())
    for subject in subjects:
        parts = []
        for modality in modalities:
            x = np.asarray(np.load(subject / FEATURE_FILES[modality], allow_pickle=True), dtype=np.float64)
            if x.ndim != 2:
                x = x.reshape(9, -1)
            parts.append(x)
        xs.append(np.concatenate(parts, axis=1))
        ys.extend(range(9))
        groups.extend([subject.name] * 9)
    return np.vstack(xs), np.asarray(ys), np.asarray(groups), [p.name for p in subjects]


def fixed_split(subjects):
    rng = np.random.RandomState(SEED)
    subjects = np.asarray(sorted(subjects))
    rng.shuffle(subjects)
    return subjects[:-12], subjects[-12:-6], subjects[-6:]


def make_experiment(name):
    common = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if name == "gaze_rf_tuned":
        estimator = Pipeline(common + [(
            "model",
            RandomForestClassifier(
                n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=1
            ),
        )])
        grid = {
            "model__max_depth": [5, 8, None],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.5],
        }
        return "gaze", estimator, grid
    if name == "gaze_extratrees_tuned":
        estimator = Pipeline(common + [(
            "model",
            ExtraTreesClassifier(
                n_estimators=500, class_weight="balanced", random_state=SEED, n_jobs=1
            ),
        )])
        grid = {
            "model__max_depth": [5, 8, None],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.5],
        }
        return "gaze", estimator, grid
    if name.startswith("rbf_svm_"):
        feature_group = name[len("rbf_svm_"):]
        estimator = Pipeline(common + [(
            "model", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)
        )])
        grid = {
            "model__C": [0.1, 1, 10, 100],
            "model__gamma": ["scale", 0.01, 0.1],
        }
        return feature_group, estimator, grid
    if name.startswith("selectk_svm_"):
        feature_group = name[len("selectk_svm_"):]
        estimator = Pipeline(common + [
            ("select", SelectKBest(score_func=f_classif)),
            ("model", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED)),
        ])
        grid = {
            "select__k": [16, 24, 32, 48, 64],
            "model__C": [0.1, 1, 10, 100],
            "model__gamma": ["scale", 0.01, 0.1],
        }
        return feature_group, estimator, grid
    raise ValueError(f"Unknown experiment: {name}")


def run(name):
    feature_group, estimator, grid = make_experiment(name)
    modalities = MODALITY_GROUPS[feature_group]
    X, y, groups, subjects = load_data(modalities)
    train_subjects, val_subjects, test_subjects = fixed_split(subjects)
    development_subjects = np.concatenate([train_subjects, val_subjects])
    development_mask = np.isin(groups, development_subjects)
    test_mask = np.isin(groups, test_subjects)
    X_dev, y_dev, groups_dev = X[development_mask], y[development_mask], groups[development_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    search = GridSearchCV(
        estimator,
        grid,
        scoring="f1_macro",
        cv=GroupKFold(n_splits=5),
        n_jobs=N_JOBS,
        refit=True,
        return_train_score=True,
        verbose=2,
    )
    search.fit(X_dev, y_dev, groups=groups_dev)
    y_pred = search.predict(X_test)
    metrics = {
        "test/accuracy": float(accuracy_score(y_test, y_pred)),
        "test/macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "test/balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "cv/best_macro_f1": float(search.best_score_),
    }

    out_dir = OUTPUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search.cv_results_).to_csv(out_dir / "cv_results.csv", index=False)
    predictions = pd.DataFrame({
        "subject": groups[test_mask],
        "y_true": y_test,
        "y_pred": y_pred,
        "true_emotion": [EMOTIONS[i] for i in y_test],
        "pred_emotion": [EMOTIONS[i] for i in y_pred],
    })
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    cm = confusion_matrix(y_test, y_pred, labels=range(9))
    pd.DataFrame(cm, index=EMOTIONS, columns=EMOTIONS).to_csv(out_dir / "confusion_matrix.csv")
    (out_dir / "classification_report.txt").write_text(
        classification_report(y_test, y_pred, target_names=EMOTIONS, zero_division=0)
    )
    joblib.dump(search.best_estimator_, out_dir / "model.joblib")

    summary = {
        "experiment": name,
        "feature_group": feature_group,
        "modalities": modalities,
        "protocol": "fixed_test_grouped_cv_model_selection",
        "cv": "GroupKFold(5)",
        "seed": SEED,
        "n_jobs": N_JOBS,
        "n_development_subjects": len(development_subjects),
        "n_test_subjects": len(test_subjects),
        "development_subjects": development_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
        "n_development_samples": len(y_dev),
        "n_test_samples": len(y_test),
        "n_raw_features": X.shape[1],
        "best_params": search.best_params_,
        **metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    wb_run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        id=name,
        name=name,
        job_type="incremental-experiment",
        tags=["ICVGIP", "session-A", "subject-disjoint", feature_group],
        config=summary,
        resume="allow",
    )
    wb_run.log(metrics)
    wb_run.summary["best_params"] = search.best_params_
    artifact = wandb.Artifact(f"{name}-results", type="evaluation", metadata=summary)
    for path in out_dir.iterdir():
        artifact.add_file(str(path), name=path.name)
    wb_run.log_artifact(artifact)
    wb_run.finish()

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        choices=[
            "gaze_rf_tuned",
            "gaze_extratrees_tuned",
            "rbf_svm_gaze",
            "rbf_svm_ocular_facial",
            "rbf_svm_gaze_pupils_eda_rr",
            "selectk_svm_ocular_facial",
            "selectk_svm_gaze_pupils_eda_rr",
        ],
    )
    run(parser.parse_args().experiment)
