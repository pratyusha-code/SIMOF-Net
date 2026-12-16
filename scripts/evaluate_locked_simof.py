#!/usr/bin/env python3
"""Evaluate the validation-locked SIMOF-Net checkpoints exactly once on test subjects."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wandb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from train_simof_net import (
    ENTITY,
    PROJECT,
    RESULTS_ROOT,
    SIMOFNet,
    fixed_subject_split,
    load_all,
    make_loader,
    normalize_signals,
)


SEEDS = [7, 21, 42, 84, 123]
VARIANT = "fusion_mask_adv"


@torch.no_grad()
def trial_probabilities(model, loader, device):
    model.eval()
    records = {}
    for batch in loader:
        image, gaze, pupils, intensity, lbptop, labels, subject_ids = batch
        inputs = [x.to(device, non_blocking=True) for x in [image, gaze, pupils, intensity, lbptop]]
        logits, *_ = model(*inputs)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        for probability, label, subject_id in zip(probabilities, labels.numpy(), subject_ids.numpy()):
            key = (int(subject_id), int(label))
            records.setdefault(key, []).append(probability)
    rows = []
    for (subject_id, label), probabilities in sorted(records.items()):
        mean_probability = np.mean(probabilities, axis=0)
        row = {
            "subject_index": subject_id,
            "y_true": label,
            "clips": len(probabilities),
            "y_pred": int(mean_probability.argmax()),
        }
        row.update({f"prob_{i}": float(p) for i, p in enumerate(mean_probability)})
        rows.append(row)
    return pd.DataFrame(rows)


def metrics(frame):
    return {
        "accuracy": float(accuracy_score(frame.y_true, frame.y_pred)),
        "macro_f1": float(f1_score(frame.y_true, frame.y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(frame.y_true, frame.y_pred)),
    }


def main():
    arrays, labels, subject_ids, subjects = load_all()
    train_subjects, _, test_subjects = fixed_subject_split(subjects, seed=42)
    subject_lookup = {sid: i for i, sid in enumerate(subjects)}
    train_mask = np.isin(subject_ids, [subject_lookup[s] for s in train_subjects])
    test_mask = np.isin(subject_ids, [subject_lookup[s] for s in test_subjects])
    arrays, _ = normalize_signals(arrays, train_mask)
    test_loader = make_loader(arrays, labels, subject_ids, test_mask, batch_size=128, shuffle=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    frames = []
    seed_metrics = {}
    for seed in SEEDS:
        run_name = f"{VARIANT}__seed{seed}"
        out_dir = RESULTS_ROOT / run_name
        checkpoint = torch.load(out_dir / "best_model.pt", map_location="cpu")
        args = checkpoint["args"]
        model = SIMOFNet(
            variant=checkpoint["variant"],
            dim=args["dim"],
            dropout=args["dropout"],
            n_train_subjects=len(checkpoint["train_subjects"]),
        )
        model.load_state_dict(checkpoint["model_state"])
        model.to(device)
        frame = trial_probabilities(model, test_loader, device)
        frame.insert(0, "seed", seed)
        frame.to_csv(out_dir / "test_trial_predictions.csv", index=False)
        result = metrics(frame)
        seed_metrics[str(seed)] = result

        summary_path = out_dir / "summary.json"
        summary = json.loads(summary_path.read_text())
        summary["test"] = result
        summary["test_access_policy"] = "architecture locked on validation before one-time test evaluation"
        summary_path.write_text(json.dumps(summary, indent=2))

        wb = wandb.init(
            entity=ENTITY, project=PROJECT, id=run_name, name=run_name,
            resume="allow", reinit="finish_previous",
        )
        for key, value in result.items():
            wb.summary[f"test/{key}"] = value
        artifact = wandb.Artifact(
            f"{run_name}-locked-test",
            type="locked-test-evaluation",
            metadata={"seed": seed, **result},
        )
        artifact.add_file(str(out_dir / "test_trial_predictions.csv"))
        artifact.add_file(str(summary_path))
        wb.log_artifact(artifact)
        wb.finish()
        frames.append(frame)
        print(seed, result, flush=True)

    probability_columns = [f"prob_{i}" for i in range(9)]
    stacked = pd.concat(frames, ignore_index=True)
    ensemble = (
        stacked.groupby(["subject_index", "y_true"], as_index=False)[probability_columns]
        .mean()
    )
    ensemble["y_pred"] = ensemble[probability_columns].to_numpy().argmax(axis=1)
    ensemble_result = metrics(ensemble)

    aggregate_dir = RESULTS_ROOT / f"{VARIANT}__5seed_locked"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    ensemble.to_csv(aggregate_dir / "test_ensemble_trial_predictions.csv", index=False)
    aggregate = {
        "variant": VARIANT,
        "seeds": SEEDS,
        "selection": "variant selected using validation only; all five seeds retained",
        "test_access_policy": "one-time evaluation after architecture lock",
        "per_seed_test": seed_metrics,
        "mean_test": {
            key: float(np.mean([value[key] for value in seed_metrics.values()]))
            for key in next(iter(seed_metrics.values()))
        },
        "std_test": {
            key: float(np.std([value[key] for value in seed_metrics.values()]))
            for key in next(iter(seed_metrics.values()))
        },
        "ensemble_test": ensemble_result,
        "evaluation_unit": "subject-emotion trial; mean clip probability",
    }
    aggregate_path = aggregate_dir / "summary.json"
    aggregate_path.write_text(json.dumps(aggregate, indent=2))

    wb = wandb.init(
        entity=ENTITY, project=PROJECT, name=f"{VARIANT}__5seed_locked",
        job_type="locked-test-summary", tags=["ICVGIP", "SIMOF-Net", "locked-test"],
        config={"variant": VARIANT, "seeds": SEEDS},
    )
    for group in ["mean_test", "std_test", "ensemble_test"]:
        for key, value in aggregate[group].items():
            wb.summary[f"{group}/{key}"] = value
    artifact = wandb.Artifact(
        f"{VARIANT}-5seed-locked-test",
        type="locked-test-evaluation",
        metadata=aggregate,
    )
    artifact.add_file(str(aggregate_path))
    artifact.add_file(str(aggregate_dir / "test_ensemble_trial_predictions.csv"))
    wb.log_artifact(artifact)
    wb.finish()
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
