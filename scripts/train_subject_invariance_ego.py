#!/usr/bin/env python3
"""Nine-class egoEMOTION SIMOF-Net evaluation for wearable/egocentric/all inputs."""

from __future__ import annotations

import argparse
import csv
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, KFold
from torch.utils.data import DataLoader, TensorDataset


MODALITIES = {
    "wearable": ["ecg", "eda", "rr"],
    "egocentric": ["pupils", "intensity", "gaze", "lbptop", "ppg_nose", "imu_right"],
    "all": ["ecg", "eda", "rr", "pupils", "intensity", "gaze", "lbptop", "ppg_nose", "imu_right"],
}


class ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight):
        ctx.weight = weight
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.weight * gradient, None


def contrastive_loss(features, targets, temperature=0.1):
    features = F.normalize(features, dim=1)
    logits = features @ features.T / temperature
    eye = torch.eye(len(targets), dtype=torch.bool, device=targets.device)
    positives = targets[:, None].eq(targets[None, :]) & ~eye
    logits = logits.masked_fill(eye, -1e4)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    valid = positives.sum(dim=1) > 0
    if not valid.any():
        return logits.sum() * 0.0
    return -(log_prob * positives).sum(dim=1)[valid].div(positives.sum(dim=1)[valid]).mean()


class DescriptorSIMOF(nn.Module):
    def __init__(self, dimensions, n_train_subjects, dim=64, dropout=0.35):
        super().__init__()
        self.names = list(dimensions)
        self.encoders = nn.ModuleDict({
            name: nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(dim, dim))
            for name, width in dimensions.items()
        })
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.modality_embedding = nn.Parameter(torch.randn(1, len(self.names) + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, 2)
        self.emotion_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 9))
        self.reconstructors = nn.ModuleList([nn.Linear(dim, dim) for _ in self.names])
        self.subject_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_train_subjects))

    def forward(self, inputs, mask_probability=0.25, grl=0.1):
        tokens = torch.stack([self.encoders[name](inputs[name]) for name in self.names], dim=1)
        originals = tokens
        mask = torch.rand(tokens.shape[:2], device=tokens.device) < mask_probability
        masked = tokens.masked_fill(mask.unsqueeze(-1), 0.0)
        cls = self.cls.expand(len(tokens), -1, -1)
        encoded = self.fusion(torch.cat([cls, masked], dim=1) + self.modality_embedding)
        representation = encoded[:, 0]
        recon = torch.stack([head(encoded[:, index + 1])
                             for index, head in enumerate(self.reconstructors)], dim=1)
        subject_logits = self.subject_head(ReverseGradient.apply(representation, grl))
        return self.emotion_head(representation), representation, recon, originals, mask, subject_logits


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def load_configuration(cache_root, configuration):
    data = np.load(cache_root / configuration / "session_A" / "aligned_samples.npz")
    arrays = {name: data[f"X__{name}"].astype(np.float32) for name in MODALITIES[configuration]}
    labels = data["y"].astype(np.int64)
    subject_names = data["subjects"].astype(str)
    subjects = sorted(np.unique(subject_names).tolist())
    subject_ids = np.asarray([subjects.index(value) for value in subject_names], dtype=np.int64)
    if sorted(np.unique(labels).tolist()) != list(range(9)):
        raise ValueError("Expected exactly nine classes")
    return arrays, labels, subject_ids, subjects


def normalize(arrays, train_mask):
    result = {}
    stats = {}
    for name, values in arrays.items():
        mean = values[train_mask].mean(axis=0)
        std = values[train_mask].std(axis=0)
        std[std < 1e-6] = 1.0
        result[name] = ((values - mean) / std).astype(np.float32)
        stats[name] = {"mean": mean.tolist(), "std": std.tolist()}
    return result, stats


def loader(arrays, labels, subject_ids, mask, batch_size, shuffle):
    tensors = [torch.from_numpy(arrays[name][mask]) for name in arrays]
    tensors += [torch.from_numpy(labels[mask]), torch.from_numpy(subject_ids[mask])]
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate(model, data_loader, names, device):
    model.eval(); truth, predicted, rows = [], [], []
    for batch in data_loader:
        inputs = {name: batch[index].to(device) for index, name in enumerate(names)}
        labels = batch[-2].to(device); subject_ids = batch[-1]
        logits, *_ = model(inputs, mask_probability=0.0, grl=0.0)
        predictions = logits.argmax(dim=1)
        truth.extend(labels.cpu().tolist()); predicted.extend(predictions.cpu().tolist())
        rows.extend({"subject_index": int(s), "target": int(y), "prediction": int(p)}
                    for s, y, p in zip(subject_ids, labels.cpu(), predictions.cpu()))
    return {"accuracy": accuracy_score(truth, predicted),
            "macro_f1": f1_score(truth, predicted, labels=list(range(9)), average="macro",
                                 zero_division=0)}, rows


@torch.no_grad()
def evaluate_subject_discriminator(model, data_loader, names, subject_target, device):
    model.eval(); truth, predicted = [], []
    for batch in data_loader:
        inputs = {name: batch[index].to(device) for index, name in enumerate(names)}
        global_subject = batch[-1].to(device)
        *_, subject_logits = model(inputs, mask_probability=0.0, grl=0.0)
        local_subject = subject_target[global_subject]
        truth.extend(local_subject.cpu().tolist())
        predicted.extend(subject_logits.argmax(dim=1).cpu().tolist())
    return {"accuracy": accuracy_score(truth, predicted),
            "balanced_accuracy": balanced_accuracy_score(truth, predicted)}


def train_fold(arrays, labels, subject_ids, subjects, train_ids, val_ids, test_ids,
               seed, fold, args, device, output):
    train_mask = np.isin(subject_ids, train_ids); val_mask = np.isin(subject_ids, val_ids)
    test_mask = np.isin(subject_ids, test_ids)
    arrays, statistics = normalize(arrays, train_mask)
    names = list(arrays)
    loaders = [loader(arrays, labels, subject_ids, mask, args.batch_size, shuffle)
               for mask, shuffle in [(train_mask, True), (val_mask, False), (test_mask, False)]]
    subject_target = torch.full((len(subjects),), -1, dtype=torch.long, device=device)
    for local, global_id in enumerate(train_ids): subject_target[int(global_id)] = local
    seed_all(seed * 100 + fold)
    model = DescriptorSIMOF({name: arrays[name].shape[1] for name in names}, len(train_ids)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    best_state, best_epoch, best_score, stale, history = None, -1, -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for batch in loaders[0]:
            inputs = {name: batch[index].to(device) for index, name in enumerate(names)}
            target = batch[-2].to(device); global_subject = batch[-1].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, representation, recon, originals, mask, subject_logits = model(inputs)
                reconstruction = (recon - originals.detach()).pow(2).mean(dim=2)
                mask_loss = reconstruction[mask].mean() if mask.any() else reconstruction.mean() * 0.0
                loss = (F.cross_entropy(logits, target) + 0.2 * mask_loss
                        + args.lambda_adversarial * F.cross_entropy(subject_logits, subject_target[global_subject])
                        + 0.1 * contrastive_loss(representation, target))
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach().cpu()))
        validation, _ = evaluate(model, loaders[1], names, device)
        subject_diagnostic = evaluate_subject_discriminator(
            model, loaders[0], names, subject_target, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation_accuracy": validation["accuracy"],
                        "validation_macro_f1": validation["macro_f1"],
                        "train_subject_discriminator_accuracy": subject_diagnostic["accuracy"],
                        "train_subject_discriminator_balanced_accuracy": subject_diagnostic["balanced_accuracy"]})
        if validation["macro_f1"] > best_score + 1e-6:
            best_score, best_epoch = validation["macro_f1"], epoch
            best_state = deepcopy({key: value.cpu() for key, value in model.state_dict().items()}); stale = 0
        else:
            stale += 1
            if stale >= args.patience: break
    model.load_state_dict(best_state); model.to(device)
    validation, _ = evaluate(model, loaders[1], names, device)
    test, predictions = evaluate(model, loaders[2], names, device)
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "normalization": statistics, "configuration": args.configuration,
                "seed": seed, "fold": fold}, output / "best_model.pt")
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0]); writer.writeheader(); writer.writerows(history)
    with (output / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=predictions[0]); writer.writeheader(); writer.writerows(predictions)
    summary = {"model": "complete descriptor-token SIMOF-Net", "configuration": args.configuration,
               "modalities": names, "classes": 9, "seed": seed, "fold": fold,
               "lambda_adversarial": args.lambda_adversarial,
               "best_epoch": best_epoch, "validation": validation, "test": test,
               "train_subjects": [subjects[x] for x in train_ids],
               "validation_subjects": [subjects[x] for x in val_ids],
               "test_subjects": [subjects[x] for x in test_ids]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def aggregate(output, seeds):
    per_seed = []
    for seed in seeds:
        rows = [json.loads(path.read_text()) for path in sorted((output / f"seed_{seed}").glob("fold_*/summary.json"))]
        if len(rows) == 5:
            per_seed.append({"seed": seed,
                             "accuracy": float(np.mean([row["test"]["accuracy"] for row in rows])),
                             "macro_f1": float(np.mean([row["test"]["macro_f1"] for row in rows]))})
    result = {"seeds": len(per_seed), "folds_per_seed": 5,
              "accuracy_mean": float(np.mean([x["accuracy"] for x in per_seed])),
              "accuracy_std": float(np.std([x["accuracy"] for x in per_seed], ddof=1)),
              "macro_f1_mean": float(np.mean([x["macro_f1"] for x in per_seed])),
              "macro_f1_std": float(np.std([x["macro_f1"] for x in per_seed], ddof=1)),
              "per_seed": per_seed}
    (output / "aggregate.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, default=Path("table4_aligned_cache"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--configuration", choices=MODALITIES, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 21, 42, 84, 123])
    parser.add_argument("--epochs", type=int, default=40); parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64); parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lambda-adversarial", type=float, default=0.1)
    args = parser.parse_args()
    arrays, labels, subject_ids, subjects = load_configuration(args.cache_root, args.configuration)
    output = args.output_root / args.configuration
    outer = KFold(5, shuffle=True, random_state=20260814)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        for fold, (outer_train, test_ids) in enumerate(outer.split(np.arange(len(subjects)))):
            destination = output / f"seed_{seed}" / f"fold_{fold}"
            if (destination / "summary.json").exists(): continue
            samples = np.flatnonzero(np.isin(subject_ids, outer_train))
            split = GroupShuffleSplit(1, test_size=0.2, random_state=20260814 + fold)
            fit_local, val_local = next(split.split(samples, labels[samples], subject_ids[samples]))
            train_ids = np.unique(subject_ids[samples[fit_local]]); val_ids = np.unique(subject_ids[samples[val_local]])
            train_fold(arrays, labels, subject_ids, subjects, train_ids, val_ids, test_ids,
                       seed, fold, args, device, destination)
    aggregate(output, args.seeds)


if __name__ == "__main__": main()
