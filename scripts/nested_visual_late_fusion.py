#!/usr/bin/env python3
"""Leakage-safe visual late fusion for EgoEmotion Session A."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import wandb
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


DATA_ROOT = Path("/path/to/work_dir/egoemotion_table8_9/preprocessed/egoEMOTION")
OUT_ROOT = Path("/path/to/work_dir/icvgip_nested_visual_fusion_sessionA")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-icvgip-improvements-sessionA"
RUN_NAME = "nested_visual_late_fusion_v1"
SEED = 42
N_JOBS = 16
EMOTIONS = ["Amused", "Angry", "Awe", "Content", "Disgust", "Excited", "Fear", "Neutral", "Sadness"]
FILES = {
    "gaze": "gaze_features_sessionA_all.npy",
    "pupils": "pupils_features_sessionA_all.npy",
    "intensity": "intensity_features_sessionA_all.npy",
    "lbptop": "lbptop_features_sessionA_all.npy",
}


def load_data():
    blocks = {name: [] for name in FILES}
    y, groups, subjects = [], [], []
    subject_dirs = sorted(p for p in DATA_ROOT.iterdir() if p.is_dir() and p.name.isdigit())
    for subject in subject_dirs:
        for name, filename in FILES.items():
            x = np.asarray(np.load(subject / filename, allow_pickle=True), dtype=np.float64)
            blocks[name].append(x.reshape(9, -1))
        y.extend(range(9))
        groups.extend([subject.name] * 9)
        subjects.append(subject.name)
    return (
        {name: np.vstack(parts) for name, parts in blocks.items()},
        np.asarray(y, dtype=np.int64),
        np.asarray(groups),
        subjects,
    )


def fixed_subject_split(subjects):
    rng = np.random.RandomState(SEED)
    subjects = np.asarray(sorted(subjects))
    rng.shuffle(subjects)
    return subjects[:-12], subjects[-12:-6], subjects[-6:]


def base_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", ExtraTreesClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=1,
            max_features=0.5,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=N_JOBS,
        )),
    ])


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def ordered_proba(model, x):
    p = model.predict_proba(x)
    out = np.zeros((len(x), 9), dtype=np.float64)
    out[:, model.classes_.astype(int)] = p
    return out


def fit_stacking(blocks, y, groups, train_idx, valid_idx):
    names = list(blocks)
    train_groups = groups[train_idx]
    unique_train_groups = np.unique(train_groups)
    inner = GroupKFold(n_splits=min(4, len(unique_train_groups)))
    oof = {name: np.zeros((len(train_idx), 9), dtype=np.float64) for name in names}

    for inner_train_pos, inner_valid_pos in inner.split(train_idx, y[train_idx], train_groups):
        actual_train = train_idx[inner_train_pos]
        actual_valid = train_idx[inner_valid_pos]
        for name in names:
            model = base_model()
            model.fit(blocks[name][actual_train], y[actual_train])
            oof[name][inner_valid_pos] = ordered_proba(model, blocks[name][actual_valid])

    meta_x = np.concatenate([oof[name] for name in names], axis=1)
    meta = LogisticRegression(
        C=0.1,
        penalty="l2",
        solver="lbfgs",
        multi_class="multinomial",
        class_weight="balanced",
        max_iter=2000,
        random_state=SEED,
    )
    meta.fit(meta_x, y[train_idx])

    fitted, valid_probabilities = {}, []
    for name in names:
        model = base_model()
        model.fit(blocks[name][train_idx], y[train_idx])
        fitted[name] = model
        valid_probabilities.append(ordered_proba(model, blocks[name][valid_idx]))

    stacked_proba = meta.predict_proba(np.concatenate(valid_probabilities, axis=1))
    equal_proba = np.mean(valid_probabilities, axis=0)
    return meta, fitted, stacked_proba, equal_proba


def run():
    blocks, y, groups, subjects = load_data()
    train_subjects, val_subjects, test_subjects = fixed_subject_split(subjects)
    development_subjects = np.concatenate([train_subjects, val_subjects])
    development_idx = np.flatnonzero(np.isin(groups, development_subjects))
    test_idx = np.flatnonzero(np.isin(groups, test_subjects))
    visual_all = np.concatenate([blocks[name] for name in blocks], axis=1)

    outer = GroupKFold(n_splits=5)
    oof_rows, fold_rows = [], []
    for fold, (outer_train_pos, outer_valid_pos) in enumerate(
        outer.split(development_idx, y[development_idx], groups[development_idx]), start=1
    ):
        outer_train = development_idx[outer_train_pos]
        outer_valid = development_idx[outer_valid_pos]

        gaze = base_model()
        gaze.fit(blocks["gaze"][outer_train], y[outer_train])
        gaze_pred = gaze.predict(blocks["gaze"][outer_valid])

        early = base_model()
        early.fit(visual_all[outer_train], y[outer_train])
        early_pred = early.predict(visual_all[outer_valid])

        _, _, stacked_p, equal_p = fit_stacking(blocks, y, groups, outer_train, outer_valid)
        predictions = {
            "gaze": gaze_pred,
            "early": early_pred,
            "equal_late": np.argmax(equal_p, axis=1),
            "stacked_late": np.argmax(stacked_p, axis=1),
        }
        for method, pred in predictions.items():
            m = metrics(y[outer_valid], pred)
            fold_rows.append({"fold": fold, "method": method, **m})
            for idx, prediction in zip(outer_valid, pred):
                oof_rows.append({
                    "fold": fold,
                    "method": method,
                    "subject": groups[idx],
                    "y_true": int(y[idx]),
                    "y_pred": int(prediction),
                })

    oof = pd.DataFrame(oof_rows)
    cv_summary = {}
    for method, frame in oof.groupby("method"):
        cv_summary[method] = metrics(frame["y_true"], frame["y_pred"])

    # The proposed model is fixed from the development protocol before this test evaluation.
    meta, fitted, stacked_test_p, equal_test_p = fit_stacking(
        blocks, y, groups, development_idx, test_idx
    )
    gaze_final = base_model().fit(blocks["gaze"][development_idx], y[development_idx])
    early_final = base_model().fit(visual_all[development_idx], y[development_idx])
    test_predictions = {
        "gaze": gaze_final.predict(blocks["gaze"][test_idx]),
        "early": early_final.predict(visual_all[test_idx]),
        "equal_late": np.argmax(equal_test_p, axis=1),
        "stacked_late": np.argmax(stacked_test_p, axis=1),
    }
    test_summary = {name: metrics(y[test_idx], pred) for name, pred in test_predictions.items()}

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fold_rows).to_csv(OUT_ROOT / "fold_metrics.csv", index=False)
    oof.to_csv(OUT_ROOT / "development_oof_predictions.csv", index=False)
    test_rows = []
    for method, pred in test_predictions.items():
        for idx, prediction in zip(test_idx, pred):
            test_rows.append({
                "method": method,
                "subject": groups[idx],
                "y_true": int(y[idx]),
                "y_pred": int(prediction),
                "true_emotion": EMOTIONS[y[idx]],
                "pred_emotion": EMOTIONS[prediction],
            })
    pd.DataFrame(test_rows).to_csv(OUT_ROOT / "test_predictions.csv", index=False)
    joblib.dump({"meta": meta, "base_models": fitted}, OUT_ROOT / "stacked_model.joblib")

    summary = {
        "run": RUN_NAME,
        "hypothesis": "modality-specific OOF stacking improves cross-subject visual generalization",
        "protocol": "fixed_test; model comparison by 5-fold subject-grouped CV on 31 development subjects",
        "modalities": list(blocks),
        "development_subjects": development_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
        "cv_summary": cv_summary,
        "test_summary": test_summary,
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2))

    run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        id=RUN_NAME,
        name=RUN_NAME,
        job_type="hypothesis-driven-fusion",
        tags=["ICVGIP", "visual-fusion", "nested-CV", "session-A"],
        config={k: v for k, v in summary.items() if k not in ("cv_summary", "test_summary")},
        resume="allow",
    )
    for method, values in cv_summary.items():
        run.log({f"cv/{method}/{metric}": value for metric, value in values.items()})
    for method, values in test_summary.items():
        run.log({f"test/{method}/{metric}": value for metric, value in values.items()})
    artifact = wandb.Artifact(f"{RUN_NAME}-results", type="evaluation", metadata=summary)
    for path in OUT_ROOT.iterdir():
        artifact.add_file(str(path), name=path.name)
    run.log_artifact(artifact)
    run.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
