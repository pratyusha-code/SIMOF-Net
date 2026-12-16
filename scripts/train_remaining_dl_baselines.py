#!/usr/bin/env python3
"""Fixed subject-disjoint temporal and visual DL baselines for Session A."""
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
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18


SIGNAL_ROOT = Path("/path/to/work_dir/simof_net_cache/session_A")
IMAGE_ROOT = Path("/path/to/work_dir/et_image_cnn_cache/session_A")
OUT_ROOT = Path("/path/to/work_dir/remaining_dl_baselines/session_A_fixed_split")
ENTITY = "YOUR_WANDB_ENTITY"
PROJECT = "egoemotion-simof-net-icvgip"
MODELS = ["tcn", "bilstm", "early_fusion", "resnet18_pool", "cnn_lstm"]
NUM_CLASSES = 9


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fixed_split(subjects):
    rng = np.random.RandomState(42)
    subjects = np.asarray(sorted(subjects))
    rng.shuffle(subjects)
    return subjects[:-12], subjects[-12:-6], subjects[-6:]


class OcularDataset(Dataset):
    def __init__(self, subjects, visual):
        self.visual = visual
        parts = {name: [] for name in ["gaze", "pupils", "intensity", "lbptop"]}
        images, labels, subject_indices = [], [], []
        self.subject_names = sorted(subjects)
        for subject_index, subject in enumerate(self.subject_names):
            signal = np.load(SIGNAL_ROOT / f"subject_{subject}.npz")
            for name in parts:
                parts[name].append(signal[name].astype(np.float32))
            labels.append(signal["labels"].astype(np.int64))
            subject_indices.append(np.full(len(signal["labels"]), subject_index, dtype=np.int64))
            if visual:
                image = np.load(IMAGE_ROOT / f"subject_{subject}.npz", allow_pickle=True)
                if not np.array_equal(image["labels"], signal["labels"]):
                    raise ValueError(f"image/signal labels differ for {subject}")
                images.append(image["clips"])
        self.parts = {name: np.concatenate(values) for name, values in parts.items()}
        self.images = np.concatenate(images) if visual else None
        self.labels = np.concatenate(labels)
        self.subject_indices = np.concatenate(subject_indices)

    def normalize(self, statistics=None):
        if statistics is None:
            statistics = {}
            for name, x in self.parts.items():
                mean = x.mean((0, 1), keepdims=True)
                std = np.maximum(x.std((0, 1), keepdims=True), 1e-6)
                statistics[name] = (mean, std)
        for name, (mean, std) in statistics.items():
            self.parts[name] = ((self.parts[name] - mean) / std).astype(np.float32)
        return statistics

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        result = [torch.from_numpy(self.parts[name][index]) for name in self.parts]
        if self.visual:
            image = torch.from_numpy(self.images[index]).float().unsqueeze(1) / 255.0
            result.append(image)
        result.extend([
            torch.tensor(self.labels[index], dtype=torch.long),
            torch.tensor(self.subject_indices[index], dtype=torch.long),
        ])
        return tuple(result)


def aligned_signal(gaze, pupils, intensity, lbptop):
    if intensity.ndim == 2:
        intensity = intensity.unsqueeze(-1)
    lbptop = F.interpolate(
        lbptop.transpose(1, 2), size=gaze.size(1), mode="linear", align_corners=False
    ).transpose(1, 2)
    return torch.cat([gaze, pupils, intensity, lbptop], dim=2)


class TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(35, 64, 5, padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 96, 5, padding=4, dilation=2), nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, 96, 3, padding=4, dilation=4), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, NUM_CLASSES))

    def forward(self, gaze, pupils, intensity, lbptop, image=None):
        x = aligned_signal(gaze, pupils, intensity, lbptop).transpose(1, 2)
        return self.head(self.network(x).squeeze(-1))


class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.LSTM(35, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Dropout(0.3), nn.Linear(128, NUM_CLASSES))

    def forward(self, gaze, pupils, intensity, lbptop, image=None):
        x = aligned_signal(gaze, pupils, intensity, lbptop)
        output, _ = self.rnn(x)
        return self.head(output.mean(1))


class Encoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, 48, 5, padding=2), nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x):
        return self.network(x.transpose(1, 2)).squeeze(-1)


class EarlyFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList([Encoder(2), Encoder(2), Encoder(1), Encoder(30)])
        self.head = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 96), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(96, NUM_CLASSES),
        )

    def forward(self, gaze, pupils, intensity, lbptop, image=None):
        if intensity.ndim == 2:
            intensity = intensity.unsqueeze(-1)
        tokens = [
            encoder(x) for encoder, x in zip(
                self.encoders, [gaze, pupils, intensity, lbptop]
            )
        ]
        return self.head(torch.cat(tokens, 1))


class VisualBackbone(nn.Module):
    def __init__(self, recurrent):
        super().__init__()
        network = resnet18(pretrained=True)
        weight = network.conv1.weight.detach().mean(1, keepdim=True)
        network.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        network.conv1.weight.data.copy_(weight)
        self.encoder = nn.Sequential(*list(network.children())[:-1])
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        for parameter in self.encoder[-3:].parameters():
            parameter.requires_grad = True
        self.recurrent = recurrent
        if recurrent:
            self.temporal = nn.LSTM(512, 128, batch_first=True)
            dimension = 128
        else:
            dimension = 512
        self.head = nn.Sequential(
            nn.LayerNorm(dimension), nn.Dropout(0.35), nn.Linear(dimension, NUM_CLASSES)
        )

    def forward(self, gaze, pupils, intensity, lbptop, image=None):
        # Use eight evenly spaced frames to control memory and temporal redundancy.
        image = image[:, ::2]
        batch, time, channels, height, width = image.shape
        x = image.reshape(batch * time, channels, height, width)
        x = (x - 0.5) / 0.25
        features = self.encoder(x).flatten(1).reshape(batch, time, 512)
        if self.recurrent:
            features, _ = self.temporal(features)
        return self.head(features.mean(1))


def create_model(name):
    if name == "tcn":
        return TCN()
    if name == "bilstm":
        return BiLSTM()
    if name == "early_fusion":
        return EarlyFusion()
    if name == "resnet18_pool":
        return VisualBackbone(False)
    if name == "cnn_lstm":
        return VisualBackbone(True)
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, loader, device, subject_names, visual):
    model.eval()
    records = {}
    for batch in loader:
        signals = [x.to(device) for x in batch[:4]]
        offset = 4
        image = batch[offset].to(device) if visual else None
        if visual:
            offset += 1
        labels, subjects = batch[offset], batch[offset + 1]
        probability = torch.softmax(model(*signals, image), 1).cpu().numpy()
        for p, label, subject in zip(probability, labels.numpy(), subjects.numpy()):
            key = (subject_names[int(subject)], int(label))
            records.setdefault(key, []).append(p)
    rows = []
    for (subject, label), values in sorted(records.items()):
        probability = np.mean(values, 0)
        row = {
            "subject": subject, "y_true": label, "y_pred": int(probability.argmax()),
            "clips": len(values),
        }
        row.update({f"prob_{i}": float(value) for i, value in enumerate(probability)})
        rows.append(row)
    frame = pd.DataFrame(rows)
    metrics = {
        "accuracy": float(accuracy_score(frame.y_true, frame.y_pred)),
        "macro_f1": float(f1_score(frame.y_true, frame.y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(frame.y_true, frame.y_pred)),
    }
    return metrics, frame


def main(args):
    seed_all(args.seed)
    subjects = [path.stem.replace("subject_", "") for path in SIGNAL_ROOT.glob("subject_*.npz")]
    train_subjects, val_subjects, test_subjects = fixed_split(subjects)
    visual = args.model in {"resnet18_pool", "cnn_lstm"}
    train = OcularDataset(train_subjects, visual)
    val = OcularDataset(val_subjects, visual)
    test = OcularDataset(test_subjects, visual)
    statistics = train.normalize()
    val.normalize(statistics)
    test.normalize(statistics)
    batch = args.visual_batch if visual else args.batch_size
    train_loader = DataLoader(train, batch_size=batch, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val, batch_size=batch, shuffle=False, num_workers=2)
    test_loader = DataLoader(test, batch_size=batch, shuffle=False, num_workers=2)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model = create_model(args.model).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.visual_lr if visual else args.lr, weight_decay=1e-3,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    run_name = f"baseline_{args.model}__fixed_subject_split__seed{args.seed}"
    out_dir = OUT_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    wb = wandb.init(
        entity=ENTITY, project=PROJECT, id=run_name, name=run_name, resume="allow",
        job_type="remaining-dl-baseline", tags=["ICVGIP", "DL-baseline", args.model],
        config=vars(args),
    )
    best, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_data in train_loader:
            signals = [x.to(device) for x in batch_data[:4]]
            offset = 4
            image = batch_data[offset].to(device) if visual else None
            if visual:
                offset += 1
            target = batch_data[offset].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                loss = F.cross_entropy(model(*signals, image), target, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        val_metrics, _ = evaluate(model, val_loader, device, val.subject_names, visual)
        row = {"epoch": epoch, "train/loss": np.mean(losses)}
        row.update({f"val/{key}": value for key, value in val_metrics.items()})
        history.append(row)
        wb.log(row)
        print(row, flush=True)
        if val_metrics["macro_f1"] > best + 1e-5:
            best, best_epoch = val_metrics["macro_f1"], epoch
            best_state = deepcopy({key: value.cpu() for key, value in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    model.to(device)
    val_metrics, val_frame = evaluate(model, val_loader, device, val.subject_names, visual)
    test_metrics, test_frame = evaluate(model, test_loader, device, test.subject_names, visual)
    torch.save(
        {"model_state": best_state, "model": args.model, "args": vars(args),
         "train_subjects": train_subjects.tolist(), "val_subjects": val_subjects.tolist(),
         "test_subjects": test_subjects.tolist()},
        out_dir / "best_model.pt",
    )
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    val_frame.to_csv(out_dir / "val_trial_predictions.csv", index=False)
    test_frame.to_csv(out_dir / "test_trial_predictions.csv", index=False)
    summary = {
        "model": args.model, "seed": args.seed, "protocol": "fixed subject-disjoint split",
        "evaluation_unit": "subject-emotion trial; mean clip probability",
        "best_epoch": best_epoch, "val": val_metrics, "test": test_metrics,
        "train_subjects": train_subjects.tolist(), "val_subjects": val_subjects.tolist(),
        "test_subjects": test_subjects.tolist(),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    for group in ["val", "test"]:
        for key, value in summary[group].items():
            wb.summary[f"{group}/{key}"] = value
    artifact = wandb.Artifact(run_name, type="baseline-evaluation", metadata=summary)
    for path in out_dir.iterdir():
        artifact.add_file(str(path), name=path.name)
    wb.log_artifact(artifact)
    wb.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--visual-batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--visual-lr", type=float, default=1e-4)
    main(parser.parse_args())
