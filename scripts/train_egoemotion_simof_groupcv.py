#!/usr/bin/env python3
"""Nine-class, five-fold subject-disjoint egoEMOTION SIMOF-Net evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit, KFold

import train_simof_net as core


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_fold(arrays, labels, subject_ids, subjects, train_idx, val_idx, test_idx,
               variant, seed, fold, args, device, out_dir):
    train_mask = np.isin(subject_ids, train_idx)
    val_mask = np.isin(subject_ids, val_idx)
    test_mask = np.isin(subject_ids, test_idx)
    normalized, statistics = core.normalize_signals(arrays, train_mask)
    train_loader = core.make_loader(normalized, labels, subject_ids, train_mask,
                                    args.batch_size, True)
    val_loader = core.make_loader(normalized, labels, subject_ids, val_mask,
                                  args.batch_size, False)
    test_loader = core.make_loader(normalized, labels, subject_ids, test_mask,
                                   args.batch_size, False)
    subject_target = torch.full((len(subjects),), -1, dtype=torch.long, device=device)
    for target, global_index in enumerate(train_idx):
        subject_target[int(global_index)] = target

    seed_everything(seed * 100 + fold)
    model = core.SIMOFNet(variant=variant, dim=64, dropout=0.35,
                          n_train_subjects=len(train_idx)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    complete = variant == "simof_complete"
    best_state, best_epoch, best_val, stale = None, -1, -1.0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            image, gaze, pupils, intensity, lbptop, target, global_subject = batch
            inputs = [value.to(device, non_blocking=True) for value in
                      (image, gaze, pupils, intensity, lbptop)]
            target = target.to(device)
            global_subject = global_subject.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, representation, recon, originals, auxiliary = model(
                    *inputs,
                    mask_probability=0.25 if complete else 0.0,
                    grl=0.1 if complete else 0.0,
                )
                emotion_loss = F.cross_entropy(logits, target)
                mask_loss = logits.sum() * 0.0
                adversarial_loss = logits.sum() * 0.0
                contrastive_loss = logits.sum() * 0.0
                if complete:
                    mask, subject_logits = auxiliary
                    squared = (recon - originals.detach()).pow(2).mean(dim=2)
                    mask_loss = squared[mask].mean()
                    adversarial_loss = F.cross_entropy(
                        subject_logits, subject_target[global_subject]
                    )
                    contrastive_loss = core.supervised_contrastive_loss(
                        representation, target
                    )
                loss = (emotion_loss + 0.2 * mask_loss + 0.1 * adversarial_loss
                        + 0.1 * contrastive_loss)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

        val_metrics, _ = core.evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        **{f"validation_{k}": v for k, v in val_metrics.items()}})
        if val_metrics["macro_f1"] > best_val + 1e-6:
            best_val = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
            if stale >= args.patience:
                break

    if best_state is None:
        raise RuntimeError("No checkpoint produced")
    model.load_state_dict(best_state)
    model.to(device)
    validation, _ = core.evaluate(model, val_loader, device)
    test, test_rows = core.evaluate(model, test_loader, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": best_state, "variant": variant, "seed": seed,
        "fold": fold, "normalization": statistics,
        "train_subjects": [subjects[i] for i in train_idx],
        "validation_subjects": [subjects[i] for i in val_idx],
        "test_subjects": [subjects[i] for i in test_idx],
    }, out_dir / "best_model.pt")
    with (out_dir / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader(); writer.writerows(history)
    with (out_dir / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=test_rows[0].keys())
        writer.writeheader(); writer.writerows(test_rows)
    summary = {
        "variant": variant, "seed": seed, "fold": fold,
        "label_space": "nine-class discrete emotion",
        "protocol": "five outer subject-disjoint folds with inner subject-disjoint validation",
        "best_epoch": best_epoch, "validation": validation, "test": test,
        "train_subjects": [subjects[i] for i in train_idx],
        "validation_subjects": [subjects[i] for i in val_idx],
        "test_subjects": [subjects[i] for i in test_idx],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return summary


def aggregate(output: Path, variants, seeds):
    final = []
    for variant in variants:
        seed_rows = []
        for seed in seeds:
            summaries = [json.loads(path.read_text()) for path in
                         sorted((output / variant / f"seed_{seed}").glob("fold_*/summary.json"))]
            if len(summaries) != 5:
                continue
            seed_rows.append({
                "seed": seed,
                "accuracy": float(np.mean([x["test"]["accuracy"] for x in summaries])),
                "macro_f1": float(np.mean([x["test"]["macro_f1"] for x in summaries])),
            })
        if len(seed_rows) == len(seeds):
            final.append({
                "variant": variant, "seeds": len(seeds), "folds_per_seed": 5,
                "accuracy_mean": float(np.mean([x["accuracy"] for x in seed_rows])),
                "accuracy_std": float(np.std([x["accuracy"] for x in seed_rows], ddof=1)),
                "macro_f1_mean": float(np.mean([x["macro_f1"] for x in seed_rows])),
                "macro_f1_std": float(np.std([x["macro_f1"] for x in seed_rows], ddof=1)),
                "per_seed": seed_rows,
            })
    (output / "aggregate.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps(final, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=["fusion", "simof_complete"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 21, 42, 84, 123])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-folds", type=int, default=5)
    args = parser.parse_args()
    arrays, labels, subject_ids, subjects = core.load_all()
    if sorted(np.unique(labels).tolist()) != list(range(9)):
        raise ValueError(f"Expected nine classes, found {sorted(np.unique(labels))}")
    unique_subjects = np.arange(len(subjects))
    outer = KFold(n_splits=5, shuffle=True, random_state=20260814)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    for variant in args.variants:
        for seed in args.seeds:
            for fold, (outer_train, test_idx) in enumerate(outer.split(unique_subjects)):
                if fold >= args.max_folds:
                    break
                fold_dir = args.output / variant / f"seed_{seed}" / f"fold_{fold}"
                if (fold_dir / "summary.json").exists():
                    continue
                outer_mask = np.isin(subject_ids, outer_train)
                outer_samples = np.flatnonzero(outer_mask)
                inner = GroupShuffleSplit(n_splits=1, test_size=0.2,
                                          random_state=20260814 + fold)
                fit_local, val_local = next(inner.split(
                    outer_samples, labels[outer_samples], subject_ids[outer_samples]
                ))
                train_idx = np.unique(subject_ids[outer_samples[fit_local]])
                val_idx = np.unique(subject_ids[outer_samples[val_local]])
                train_fold(arrays, labels, subject_ids, subjects, train_idx, val_idx,
                           test_idx, variant, seed, fold, args, device, fold_dir)
    aggregate(args.output, args.variants, args.seeds)


if __name__ == "__main__":
    main()
