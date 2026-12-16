#!/usr/bin/env python3
"""Train subject-disjoint eSEE-d SIMOF-Net experiments from a prepared cache."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, KFold
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from simof_model import (
    SimofNet,
    masked_reconstruction_loss,
    supervised_contrastive_loss,
)


class SequenceDataset(Dataset):
    def __init__(
        self,
        modalities: Dict[str, np.ndarray],
        labels: np.ndarray,
        subject_targets: np.ndarray,
        sample_indices: np.ndarray,
    ) -> None:
        self.modalities = modalities
        self.labels = labels
        self.subject_targets = subject_targets
        self.sample_indices = sample_indices

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return (
            {name: torch.from_numpy(values[index]).float() for name, values in self.modalities.items()},
            torch.tensor(self.labels[index], dtype=torch.long),
            torch.tensor(self.subject_targets[index], dtype=torch.long),
            torch.tensor(self.sample_indices[index], dtype=torch.long),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit_scalers(
    modalities: Dict[str, np.ndarray], train_indices: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    scalers = {}
    for name, values in modalities.items():
        train = values[train_indices]
        mean = np.nanmean(train, axis=(0, 1), keepdims=True)
        scale = np.nanstd(train, axis=(0, 1), keepdims=True)
        scale = np.where(scale < 1e-6, 1.0, scale)
        scalers[name] = (mean.astype(np.float32), scale.astype(np.float32))
    return scalers


def apply_scalers(
    modalities: Dict[str, np.ndarray],
    scalers: dict[str, tuple[np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    output = {}
    for name, values in modalities.items():
        mean, scale = scalers[name]
        normalized = (values - mean) / scale
        output[name] = np.nan_to_num(
            normalized, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)
    return output


def compute_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "macro_precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    labels, predictions, probabilities, indices = [], [], [], []
    for inputs, target, _, sample_index in loader:
        inputs = {name: value.to(device) for name, value in inputs.items()}
        output = model(inputs, apply_masking=False, adversary_strength=0.0)
        probability = torch.softmax(output.logits, dim=-1)
        labels.append(target.numpy())
        predictions.append(probability.argmax(dim=-1).cpu().numpy())
        probabilities.append(probability.cpu().numpy())
        indices.append(sample_index.numpy())
    y_true = np.concatenate(labels)
    y_pred = np.concatenate(predictions)
    return (
        compute_metrics(y_true, y_pred),
        y_true,
        y_pred,
        np.concatenate(probabilities),
        np.concatenate(indices),
    )


@torch.no_grad()
def evaluate_subject_discriminator(model, loader, device):
    model.eval()
    labels, predictions = [], []
    for inputs, _, subject_target, _ in loader:
        inputs = {name: value.to(device) for name, value in inputs.items()}
        subject_target = subject_target.to(device)
        output = model(inputs, apply_masking=False, adversary_strength=0.0)
        labels.append(subject_target.cpu().numpy())
        predictions.append(output.subject_logits.argmax(dim=-1).cpu().numpy())
    y_true = np.concatenate(labels)
    y_pred = np.concatenate(predictions)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def load_cache(path: Path, task: str):
    archive = np.load(path, allow_pickle=False)
    metadata = json.loads(str(archive["metadata_json"]))
    modality_names = metadata["modalities"]
    modalities = {name: archive[f"modality_{name}"] for name in modality_names}
    label_key = f"label_{task}"
    if label_key not in archive:
        raise KeyError(f"{label_key} is absent; available keys: {archive.files}")
    labels = archive[label_key].astype(np.int64)
    subjects = archive["subjects"].astype(str)
    recordings = archive["recordings"].astype(str)
    if any(len(values) != len(labels) for values in modalities.values()):
        raise ValueError("Modality and label sample counts differ")
    return modalities, labels, subjects, recordings, metadata


def make_loader(
    modalities: Dict[str, np.ndarray],
    labels: np.ndarray,
    subjects: np.ndarray,
    indices: np.ndarray,
    subject_map: dict[str, int],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    subject_targets = np.array(
        [subject_map.get(subjects[index], 0) for index in indices], dtype=np.int64
    )
    dataset = SequenceDataset(
        {name: values[indices] for name, values in modalities.items()},
        labels[indices],
        subject_targets,
        indices,
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


def train_fold(
    args,
    configuration: dict,
    modalities: Dict[str, np.ndarray],
    labels: np.ndarray,
    subjects: np.ndarray,
    recordings: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    test_indices: np.ndarray,
    fold: int,
    output_dir: Path,
    device: torch.device,
):
    training = configuration["training"]
    model_config = configuration["model"]
    scalers = fit_scalers(modalities, train_indices)
    normalized = apply_scalers(modalities, scalers)
    training_subjects = sorted(set(subjects[train_indices]))
    subject_map = {subject: index for index, subject in enumerate(training_subjects)}
    modality_dims = {name: values.shape[-1] for name, values in normalized.items()}
    num_classes = int(labels.max()) + 1
    model = SimofNet(
        modality_dims=modality_dims,
        num_classes=num_classes,
        num_subjects=len(subject_map),
        **model_config,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training["learning_rate"],
        weight_decay=training["weight_decay"],
    )
    train_loader = make_loader(
        normalized,
        labels,
        subjects,
        train_indices,
        subject_map,
        training["batch_size"],
        True,
        args.seed + fold,
    )
    validation_loader = make_loader(
        normalized,
        labels,
        subjects,
        validation_indices,
        subject_map,
        training["batch_size"],
        False,
        args.seed,
    )
    test_loader = make_loader(
        normalized,
        labels,
        subjects,
        test_indices,
        subject_map,
        training["batch_size"],
        False,
        args.seed,
    )
    counts = np.bincount(labels[train_indices], minlength=num_classes)
    class_weights = len(train_indices) / np.maximum(counts, 1) / num_classes
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)

    wandb_run = None
    if not args.disable_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=configuration["wandb_project"],
                entity=os.environ.get("WANDB_ENTITY") or None,
                name=f"eseed__{args.task}__simof__seed{args.seed}__fold{fold}",
                config={
                    "dataset": "eSEE-d",
                    "task": args.task,
                    "seed": args.seed,
                    "fold": fold,
                    "protocol": "subject-disjoint-5fold",
                    **model_config,
                    **training,
                },
                reinit=True,
            )
        except Exception as error:
            print(f"W&B disabled for this fold: {error}", file=sys.stderr)

    best_score = -math.inf
    best_epoch = -1
    best_state = None
    patience_left = training["patience"]
    history = []
    for epoch in range(1, training["maximum_epochs"] + 1):
        model.train()
        epoch_losses = []
        progress = min(1.0, epoch / max(1, training["maximum_epochs"] // 2))
        adversary_strength = float(2.0 / (1.0 + math.exp(-10 * progress)) - 1.0)
        for inputs, target, subject_target, _ in train_loader:
            inputs = {name: value.to(device) for name, value in inputs.items()}
            target = target.to(device)
            subject_target = subject_target.to(device)
            output = model(inputs, adversary_strength=adversary_strength)
            emotion_loss = F.cross_entropy(
                output.logits,
                target,
                weight=class_weights,
                label_smoothing=training["label_smoothing"],
            )
            reconstruction_loss = masked_reconstruction_loss(output)
            contrastive_loss = supervised_contrastive_loss(
                output.representation, target
            )
            adversarial_loss = F.cross_entropy(output.subject_logits, subject_target)
            loss = (
                emotion_loss
                + training["lambda_mask"] * reconstruction_loss
                + training["lambda_contrastive"] * contrastive_loss
                + training["lambda_adversarial"] * adversarial_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))

        validation_metrics, *_ = evaluate(model, validation_loader, device)
        subject_diagnostic = evaluate_subject_discriminator(model, train_loader, device)
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)),
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
            "train_subject_discriminator_accuracy": subject_diagnostic["accuracy"],
            "train_subject_discriminator_balanced_accuracy": subject_diagnostic["balanced_accuracy"],
        }
        history.append(record)
        if wandb_run is not None:
            wandb_run.log(record)
        if validation_metrics["macro_f1"] > best_score + 1e-6:
            best_score = validation_metrics["macro_f1"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            patience_left = training["patience"]
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    validation_metrics, *_ = evaluate(model, validation_loader, device)
    test_metrics, y_true, y_pred, probabilities, sample_indices = evaluate(
        model, test_loader, device
    )

    fold_dir = output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model_config,
            "modality_dims": modality_dims,
            "num_classes": num_classes,
            "subject_map": subject_map,
            "scalers": scalers,
            "task": args.task,
            "seed": args.seed,
            "fold": fold,
            "best_epoch": best_epoch,
        },
        fold_dir / "best_model.pt",
    )
    with (fold_dir / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    probability_fields = [f"probability_{index}" for index in range(num_classes)]
    with (fold_dir / "predictions.csv").open("w", newline="") as handle:
        fieldnames = [
            "sample_index",
            "subject",
            "recording",
            "label",
            "prediction",
            *probability_fields,
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, truth, prediction, probability in zip(
            sample_indices, y_true, y_pred, probabilities
        ):
            row = {
                "sample_index": int(index),
                "subject": subjects[index],
                "recording": recordings[index],
                "label": int(truth),
                "prediction": int(prediction),
            }
            row.update(
                {
                    field: float(value)
                    for field, value in zip(probability_fields, probability)
                }
            )
            writer.writerow(row)
    summary = {
        "fold": fold,
        "best_epoch": best_epoch,
        "train_subjects": sorted(set(subjects[train_indices])),
        "validation_subjects": sorted(set(subjects[validation_indices])),
        "test_subjects": sorted(set(subjects[test_indices])),
        "validation": validation_metrics,
        "test": test_metrics,
    }
    (fold_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if wandb_run is not None:
        wandb_run.log({f"test_{key}": value for key, value in test_metrics.items()})
        wandb_run.finish()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/eseed.json"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--task", default="state4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    configuration = json.loads(args.config.read_text())
    if args.smoke:
        configuration["training"]["maximum_epochs"] = 2
        configuration["training"]["patience"] = 2
    set_seed(args.seed)
    modalities, labels, subjects, recordings, metadata = load_cache(
        args.cache, args.task
    )
    unique_subjects = np.array(sorted(set(subjects)))
    if len(unique_subjects) < configuration["outer_folds"]:
        raise ValueError("Fewer subjects than outer folds")
    fold_splitter = KFold(
        n_splits=configuration["outer_folds"],
        shuffle=True,
        random_state=20260730,
    )
    output_root = Path(configuration["output_root"])
    run_dir = output_root / args.task / f"simof__seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    )

    fold_summaries = []
    for fold, (outer_train_subject_idx, test_subject_idx) in enumerate(
        fold_splitter.split(unique_subjects)
    ):
        outer_train_subjects = unique_subjects[outer_train_subject_idx]
        test_subjects = unique_subjects[test_subject_idx]
        outer_train_indices = np.flatnonzero(np.isin(subjects, outer_train_subjects))
        test_indices = np.flatnonzero(np.isin(subjects, test_subjects))
        inner = GroupShuffleSplit(
            n_splits=1, test_size=0.2, random_state=20260730 + fold
        )
        inner_train, inner_validation = next(
            inner.split(
                outer_train_indices,
                labels[outer_train_indices],
                groups=subjects[outer_train_indices],
            )
        )
        train_indices = outer_train_indices[inner_train]
        validation_indices = outer_train_indices[inner_validation]
        assert not (
            set(subjects[train_indices])
            & set(subjects[validation_indices])
            | set(subjects[train_indices])
            & set(subjects[test_indices])
            | set(subjects[validation_indices])
            & set(subjects[test_indices])
        )
        fold_summaries.append(
            train_fold(
                args,
                configuration,
                modalities,
                labels,
                subjects,
                recordings,
                train_indices,
                validation_indices,
                test_indices,
                fold,
                run_dir,
                device,
            )
        )
        if args.smoke:
            break

    aggregate = {
        "dataset": "eSEE-d",
        "task": args.task,
        "protocol": "five-fold subject-disjoint with inner subject holdout",
        "seed": args.seed,
        "cache_metadata": metadata,
        "folds": fold_summaries,
    }
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
        values = [fold["test"][metric] for fold in fold_summaries]
        aggregate[f"test_{metric}_mean"] = float(np.mean(values))
        aggregate[f"test_{metric}_sample_std"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else None
        )
    (run_dir / "summary.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
