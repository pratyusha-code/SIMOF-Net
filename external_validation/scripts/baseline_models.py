#!/usr/bin/env python3
"""Matched deep baselines for multimodal sequence classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn


@dataclass
class BaselineOutput:
    logits: Tensor


def _joined(inputs: Mapping[str, Tensor]) -> Tensor:
    return torch.cat([inputs[name] for name in sorted(inputs)], dim=-1)


class DMLP(nn.Module):
    def __init__(self, input_dim: int, sequence_length: int, num_classes: int):
        super().__init__()
        width = min(512, max(128, input_dim * 8))
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim * sequence_length, width),
            nn.BatchNorm1d(width),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(width, width // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(width // 2, num_classes),
        )

    def forward(self, inputs, **_) -> BaselineOutput:
        return BaselineOutput(self.network(_joined(inputs)))


class TemporalCNN(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_dim, 64, 7, padding=3),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, inputs, **_) -> BaselineOutput:
        x = _joined(inputs).transpose(1, 2)
        return BaselineOutput(self.head(self.features(x)))


class BiLSTM(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, 64, num_layers=2, batch_first=True,
                           bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, inputs, **_) -> BaselineOutput:
        sequence, _ = self.rnn(_joined(inputs))
        return BaselineOutput(self.head(sequence.mean(dim=1)))


class TCN(nn.Module):
    def __init__(self, input_dim: int, num_classes: int):
        super().__init__()
        layers = []
        current = input_dim
        for dilation in (1, 2, 4, 8):
            layers.extend([
                nn.Conv1d(current, 96, 3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(0.2),
            ])
            current = 96
        self.network = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(96, num_classes))

    def forward(self, inputs, **_) -> BaselineOutput:
        return BaselineOutput(self.head(self.network(_joined(inputs).transpose(1, 2))))


class PlainTransformer(nn.Module):
    def __init__(self, input_dim: int, sequence_length: int, num_classes: int):
        super().__init__()
        width = 64
        self.projection = nn.Linear(input_dim, width)
        self.position = nn.Parameter(torch.randn(1, sequence_length, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 4, width * 4, dropout=0.2, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(width))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(0.2), nn.Linear(width, num_classes))

    def forward(self, inputs, **_) -> BaselineOutput:
        x = _joined(inputs)
        x = self.projection(x) + self.position[:, :x.shape[1]]
        return BaselineOutput(self.head(self.encoder(x).mean(dim=1)))


def build_baseline(name: str, modality_dims: Mapping[str, int], sequence_length: int,
                   num_classes: int) -> nn.Module:
    input_dim = sum(modality_dims.values())
    models = {
        "dmlp": lambda: DMLP(input_dim, sequence_length, num_classes),
        "cnn": lambda: TemporalCNN(input_dim, num_classes),
        "bilstm": lambda: BiLSTM(input_dim, num_classes),
        "tcn": lambda: TCN(input_dim, num_classes),
        "transformer": lambda: PlainTransformer(input_dim, sequence_length, num_classes),
    }
    if name not in models:
        raise ValueError(f"Unknown baseline {name}; choose from {sorted(models)}")
    return models[name]()
