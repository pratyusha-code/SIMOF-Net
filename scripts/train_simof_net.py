#!/usr/bin/env python3
"""Train controlled SIMOF-Net DL ablations with subject-level evaluation."""
import argparse
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset


IMAGE_ROOT = Path("/path/to/work_dir/simof_net_cache/session_A_resnet18")
SIGNAL_ROOT = Path("/path/to/work_dir/simof_net_cache/session_A")
RESULTS_ROOT = Path("/path/to/work_dir/simof_net_results/session_A")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-simof-net-icvgip"
NUM_CLASSES = 9
VARIANTS = [
    "image_mean",
    "image_transformer",
    "fusion",
    "fusion_mask",
    "fusion_mask_adv",
    "simof_complete",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fixed_subject_split(subjects, seed=42):
    rng = np.random.RandomState(seed)
    subjects = np.asarray(sorted(subjects))
    rng.shuffle(subjects)
    return subjects[:-12], subjects[-12:-6], subjects[-6:]


def load_all():
    arrays = {k: [] for k in ["image", "gaze", "pupils", "intensity", "lbptop"]}
    labels, subject_ids, subjects = [], [], []
    image_files = sorted(IMAGE_ROOT.glob("subject_*.npz"))
    for subject_index, image_path in enumerate(image_files):
        sid = image_path.stem.replace("subject_", "")
        signal_path = SIGNAL_ROOT / f"subject_{sid}.npz"
        image_data = np.load(image_path, allow_pickle=True)
        signal_data = np.load(signal_path, allow_pickle=True)
        if not np.array_equal(image_data["labels"], signal_data["labels"]):
            raise ValueError(f"Label mismatch for subject {sid}")
        arrays["image"].append(image_data["image_embeddings"].astype(np.float32))
        for name in ["gaze", "pupils", "intensity", "lbptop"]:
            arrays[name].append(signal_data[name].astype(np.float32))
        n = len(image_data["labels"])
        labels.extend(image_data["labels"].tolist())
        subject_ids.extend([subject_index] * n)
        subjects.append(sid)
    return (
        {name: np.concatenate(parts, axis=0) for name, parts in arrays.items()},
        np.asarray(labels, dtype=np.int64),
        np.asarray(subject_ids, dtype=np.int64),
        subjects,
    )


def normalize_signals(arrays, train_mask):
    result = {"image": arrays["image"]}
    statistics = {}
    for name in ["gaze", "pupils", "intensity", "lbptop"]:
        x = arrays[name]
        reduce_axes = (0, 1)
        mean = x[train_mask].mean(axis=reduce_axes, keepdims=True)
        std = x[train_mask].std(axis=reduce_axes, keepdims=True)
        std = np.maximum(std, 1e-6)
        result[name] = ((x - mean) / std).astype(np.float32)
        statistics[name] = {"mean": mean.squeeze().tolist(), "std": std.squeeze().tolist()}
    return result, statistics


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coefficient):
        ctx.coefficient = coefficient
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


class SignalEncoder(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(in_channels, dim, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(dim, dim, 5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(self.network(x.transpose(1, 2)).squeeze(-1))


class SIMOFNet(nn.Module):
    def __init__(self, variant, dim=64, dropout=0.35, n_train_subjects=25):
        super().__init__()
        self.variant = variant
        self.dim = dim
        self.image_projection = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, dim), nn.GELU())
        temporal_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.image_temporal = nn.TransformerEncoder(temporal_layer, num_layers=1)
        self.gaze_encoder = SignalEncoder(2, dim)
        self.pupil_intensity_encoder = SignalEncoder(3, dim)
        self.lbptop_encoder = SignalEncoder(30, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.modality_embeddings = nn.Parameter(torch.randn(1, 5, dim) * 0.02)
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(fusion_layer, num_layers=2)
        self.emotion_head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, NUM_CLASSES))
        self.reconstruction_heads = nn.ModuleList([nn.Linear(dim, dim) for _ in range(4)])
        self.subject_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, n_train_subjects)
        )

    def forward(self, image, gaze, pupils, intensity, lbptop, mask_probability=0.0, grl=0.0):
        image_frames = self.image_projection(image)
        if self.variant == "image_mean":
            representation = image_frames.mean(dim=1)
            return self.emotion_head(representation), representation, None, None, None

        image_token = self.image_temporal(image_frames).mean(dim=1)
        if self.variant == "image_transformer":
            return self.emotion_head(image_token), image_token, None, None, None

        ocular = torch.cat([pupils, intensity], dim=2)
        original_tokens = torch.stack([
            image_token,
            self.gaze_encoder(gaze),
            self.pupil_intensity_encoder(ocular),
            self.lbptop_encoder(lbptop),
        ], dim=1)
        tokens = original_tokens
        mask = None
        if self.training and mask_probability > 0:
            mask = torch.rand(tokens.shape[:2], device=tokens.device) < mask_probability
            no_mask = ~mask.any(dim=1)
            if no_mask.any():
                chosen = torch.randint(0, tokens.size(1), (int(no_mask.sum()),), device=tokens.device)
                mask[no_mask, chosen] = True
            tokens = tokens.masked_fill(mask.unsqueeze(-1), 0.0)

        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        sequence = torch.cat([cls, tokens], dim=1) + self.modality_embeddings
        fused = self.fusion(sequence)
        representation = fused[:, 0]
        reconstructions = torch.stack(
            [head(representation) for head in self.reconstruction_heads], dim=1
        )
        subject_logits = self.subject_head(GradientReversal.apply(representation, grl)) if grl > 0 else None
        return self.emotion_head(representation), representation, reconstructions, original_tokens, (mask, subject_logits)


def supervised_contrastive_loss(features, labels, temperature=0.1):
    features = F.normalize(features, dim=1)
    logits = features @ features.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    identity = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positives = labels[:, None].eq(labels[None, :]) & ~identity
    exp_logits = torch.exp(logits) * (~identity)
    log_probability = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-8))
    positive_count = positives.sum(dim=1)
    valid = positive_count > 0
    if not valid.any():
        return features.sum() * 0.0
    return -(log_probability * positives).sum(dim=1)[valid].div(positive_count[valid]).mean()


def make_loader(arrays, labels, subject_ids, mask, batch_size, shuffle):
    indices = np.flatnonzero(mask)
    tensors = [
        torch.from_numpy(arrays[name][indices])
        for name in ["image", "gaze", "pupils", "intensity", "lbptop"]
    ]
    tensors += [torch.from_numpy(labels[indices]), torch.from_numpy(subject_ids[indices])]
    return DataLoader(
        TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle,
        num_workers=2, pin_memory=True, drop_last=shuffle,
    )


@torch.no_grad()
def evaluate(model, loader, device):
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
    y_true, y_pred, rows = [], [], []
    for (subject_id, label), probabilities in sorted(records.items()):
        mean_probability = np.mean(probabilities, axis=0)
        prediction = int(np.argmax(mean_probability))
        y_true.append(label)
        y_pred.append(prediction)
        rows.append({"subject_index": subject_id, "y_true": label, "y_pred": prediction, "clips": len(probabilities)})
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }
    return metrics, rows


def run(args):
    set_seed(args.seed)
    arrays, labels, subject_ids, subjects = load_all()
    train_subjects, val_subjects, test_subjects = fixed_subject_split(subjects, seed=42)
    subject_lookup = {sid: i for i, sid in enumerate(subjects)}
    train_indices = [subject_lookup[s] for s in train_subjects]
    val_indices = [subject_lookup[s] for s in val_subjects]
    test_indices = [subject_lookup[s] for s in test_subjects]
    train_mask = np.isin(subject_ids, train_indices)
    val_mask = np.isin(subject_ids, val_indices)
    test_mask = np.isin(subject_ids, test_indices)
    arrays, normalization = normalize_signals(arrays, train_mask)

    train_loader = make_loader(arrays, labels, subject_ids, train_mask, args.batch_size, True)
    val_loader = make_loader(arrays, labels, subject_ids, val_mask, args.batch_size, False)
    test_loader = make_loader(arrays, labels, subject_ids, test_mask, args.batch_size, False)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    train_subject_target = torch.full((len(subjects),), -1, dtype=torch.long, device=device)
    for target, global_index in enumerate(train_indices):
        train_subject_target[global_index] = target

    model = SIMOFNet(
        variant=args.variant, dim=args.dim, dropout=args.dropout,
        n_train_subjects=len(train_indices),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    use_mask = args.variant in {"fusion_mask", "fusion_mask_adv", "simof_complete"}
    use_adv = args.variant in {"fusion_mask_adv", "simof_complete"}
    use_contrastive = args.variant == "simof_complete"

    run_name = f"{args.variant}__seed{args.seed}"
    out_dir = RESULTS_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = wandb.init(
        entity=ENTITY, project=PROJECT, id=run_name, name=run_name,
        job_type="dl-ablation", tags=["ICVGIP", "SIMOF-Net", args.variant],
        config=vars(args), resume="allow",
    )

    best_state, best_epoch, best_val = None, -1, -1.0
    history, stale = [], 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            image, gaze, pupils, intensity, lbptop, y, global_subject = batch
            inputs = [x.to(device, non_blocking=True) for x in [image, gaze, pupils, intensity, lbptop]]
            y = y.to(device)
            global_subject = global_subject.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, representation, recon, originals, auxiliary = model(
                    *inputs,
                    mask_probability=args.mask_probability if use_mask else 0.0,
                    grl=args.adv_weight if use_adv else 0.0,
                )
                loss_emo = F.cross_entropy(logits, y)
                loss_mask = logits.sum() * 0.0
                loss_adv = logits.sum() * 0.0
                loss_con = logits.sum() * 0.0
                if use_mask:
                    mask, subject_logits = auxiliary
                    squared = (recon - originals.detach()).pow(2).mean(dim=2)
                    loss_mask = squared[mask].mean()
                if use_adv:
                    subject_logits = auxiliary[1]
                    loss_adv = F.cross_entropy(subject_logits, train_subject_target[global_subject])
                if use_contrastive:
                    loss_con = supervised_contrastive_loss(representation, y)
                loss = (
                    loss_emo
                    + args.mask_weight * loss_mask
                    + args.adv_weight * loss_adv
                    + args.contrastive_weight * loss_con
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

        val_metrics, _ = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train/loss": float(np.mean(losses))}
        row.update({f"val/{k}": v for k, v in val_metrics.items()})
        history.append(row)
        wb.log(row)
        print(run_name, row, flush=True)
        if val_metrics["macro_f1"] > best_val + 1e-6:
            best_val = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    model.to(device)
    val_metrics, val_rows = evaluate(model, val_loader, device)
    test_metrics, test_rows = (None, None)
    if args.evaluate_test:
        test_metrics, test_rows = evaluate(model, test_loader, device)

    checkpoint = {
        "model_state": best_state,
        "variant": args.variant,
        "subjects": subjects,
        "train_subjects": train_subjects.tolist(),
        "val_subjects": val_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
        "normalization": normalization,
        "args": vars(args),
    }
    torch.save(checkpoint, out_dir / "best_model.pt")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    pd.DataFrame(val_rows).to_csv(out_dir / "val_trial_predictions.csv", index=False)
    if test_rows is not None:
        pd.DataFrame(test_rows).to_csv(out_dir / "test_trial_predictions.csv", index=False)
    summary = {
        "variant": args.variant,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val,
        "val": val_metrics,
        "test": test_metrics,
        "evaluation_unit": "subject-emotion trial; mean clip probability",
        "train_subjects": train_subjects.tolist(),
        "val_subjects": val_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for key, value in val_metrics.items():
        wb.summary[f"best_val/{key}"] = value
    if test_metrics:
        for key, value in test_metrics.items():
            wb.summary[f"test/{key}"] = value
    artifact = wandb.Artifact(f"{run_name}-results", type="model-evaluation", metadata=summary)
    for path in out_dir.iterdir():
        artifact.add_file(str(path), name=path.name)
    wb.log_artifact(artifact)
    wb.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--mask-probability", type=float, default=0.25)
    parser.add_argument("--mask-weight", type=float, default=0.2)
    parser.add_argument("--adv-weight", type=float, default=0.1)
    parser.add_argument("--contrastive-weight", type=float, default=0.1)
    parser.add_argument("--evaluate-test", action="store_true")
    run(parser.parse_args())
