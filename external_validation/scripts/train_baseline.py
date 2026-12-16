#!/usr/bin/env python3
"""Train a matched baseline using the exact eSEE-d subject splits."""

from __future__ import annotations

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit, KFold

from baseline_models import build_baseline
from train_eseed import (
    apply_scalers, compute_metrics, evaluate, fit_scalers, load_cache,
    make_loader, set_seed,
)


def train_fold(args, cfg, modalities, labels, subjects, recordings,
               train_idx, val_idx, test_idx, fold, output_dir, device):
    training = cfg["training"]
    scalers = fit_scalers(modalities, train_idx)
    normalized = apply_scalers(modalities, scalers)
    subject_map = {s: i for i, s in enumerate(sorted(set(subjects[train_idx])))}
    dims = {name: values.shape[-1] for name, values in normalized.items()}
    classes = int(labels.max()) + 1
    length = next(iter(normalized.values())).shape[1]
    model = build_baseline(args.model, dims, length, classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                                  weight_decay=training["weight_decay"])
    train_loader = make_loader(normalized, labels, subjects, train_idx, subject_map,
                               training["batch_size"], True, args.seed + fold)
    val_loader = make_loader(normalized, labels, subjects, val_idx, subject_map,
                             training["batch_size"], False, args.seed)
    test_loader = make_loader(normalized, labels, subjects, test_idx, subject_map,
                              training["batch_size"], False, args.seed)
    counts = np.bincount(labels[train_idx], minlength=classes)
    weights = torch.tensor(len(train_idx) / np.maximum(counts, 1) / classes,
                           dtype=torch.float32, device=device)
    best_score, best_epoch, best_state = -math.inf, -1, None
    patience = training["patience"]
    for epoch in range(1, training["maximum_epochs"] + 1):
        model.train()
        for inputs, target, _, _ in train_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            target = target.to(device)
            loss = F.cross_entropy(model(inputs).logits, target, weight=weights,
                                   label_smoothing=training["label_smoothing"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        metrics, *_ = evaluate(model, val_loader, device)
        if metrics["macro_f1"] > best_score + 1e-6:
            best_score, best_epoch = metrics["macro_f1"], epoch
            best_state, patience = deepcopy(model.state_dict()), training["patience"]
        else:
            patience -= 1
            if patience <= 0:
                break
    model.load_state_dict(best_state)
    test_metrics, y_true, y_pred, probabilities, sample_indices = evaluate(model, test_loader, device)
    fold_dir = output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "model": args.model, "dims": dims,
                "classes": classes, "scalers": scalers, "seed": args.seed,
                "fold": fold, "best_epoch": best_epoch}, fold_dir / "best_model.pt")
    summary = {
        "fold": fold, "best_epoch": best_epoch,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train_subjects": sorted(set(subjects[train_idx])),
        "validation_subjects": sorted(set(subjects[val_idx])),
        "test_subjects": sorted(set(subjects[test_idx])),
        "test": test_metrics,
    }
    (fold_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(fold_dir / "predictions.npz", sample_indices=sample_indices,
                        labels=y_true, predictions=y_pred, probabilities=probabilities)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/eseed.json"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--model", required=True,
                        choices=["dmlp", "cnn", "bilstm", "tcn", "transformer"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.smoke:
        cfg["training"]["maximum_epochs"] = cfg["training"]["patience"] = 2
    set_seed(args.seed)
    modalities, labels, subjects, recordings, _ = load_cache(args.cache, args.task)
    unique = np.array(sorted(set(subjects)))
    outer = KFold(cfg["outer_folds"], shuffle=True, random_state=20260730)
    run_dir = Path(cfg["output_root"]) / args.task / f"{args.model}__seed{args.seed}"
    summaries = []
    for fold, (outer_train, outer_test) in enumerate(outer.split(unique), 1):
        train_subjects, test_subjects = unique[outer_train], unique[outer_test]
        candidate = np.flatnonzero(np.isin(subjects, train_subjects))
        test_idx = np.flatnonzero(np.isin(subjects, test_subjects))
        splitter = GroupShuffleSplit(1, test_size=0.2, random_state=args.seed + fold)
        inner_train, inner_val = next(splitter.split(candidate, labels[candidate],
                                                     groups=subjects[candidate]))
        train_idx, val_idx = candidate[inner_train], candidate[inner_val]
        summaries.append(train_fold(args, cfg, modalities, labels, subjects, recordings,
                                    train_idx, val_idx, test_idx, fold, run_dir,
                                    torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")))
    metrics = {key: float(np.mean([x["test"][key] for x in summaries]))
               for key in summaries[0]["test"]}
    result = {"dataset": cfg["dataset"], "task": args.task, "model": args.model,
              "seed": args.seed, "protocol": "subject-disjoint-5fold",
              "parameter_count": summaries[0]["parameter_count"],
              "fold_mean": metrics, "folds": summaries}
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
