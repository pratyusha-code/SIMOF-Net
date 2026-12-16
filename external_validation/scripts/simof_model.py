#!/usr/bin/env python3
"""Dataset-agnostic masked multimodal token model used by SIMOF-Net."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class _GradientReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs: Tensor, strength: float) -> Tensor:
        ctx.strength = strength
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, gradient: Tensor):
        return -ctx.strength * gradient, None


def gradient_reverse(inputs: Tensor, strength: float) -> Tensor:
    return _GradientReverse.apply(inputs, strength)


class TemporalTokenEncoder(nn.Module):
    """Turn one multivariate sensor sequence into one fixed-dimensional token."""

    def __init__(self, input_dim: int, token_dim: int, dropout: float) -> None:
        super().__init__()
        hidden = max(32, token_dim)
        self.input_projection = nn.Linear(input_dim, hidden)
        self.temporal = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, groups=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, token_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.attention = nn.Sequential(
            nn.Linear(token_dim, token_dim // 2),
            nn.Tanh(),
            nn.Linear(token_dim // 2, 1),
        )
        self.normalization = nn.LayerNorm(token_dim)

    def forward(self, sequence: Tensor, valid_steps: Tensor | None = None) -> Tensor:
        # sequence: batch × time × features
        encoded = self.input_projection(sequence).transpose(1, 2)
        encoded = self.temporal(encoded).transpose(1, 2)
        scores = self.attention(encoded).squeeze(-1)
        if valid_steps is not None:
            scores = scores.masked_fill(~valid_steps.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        token = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        return self.normalization(token)


@dataclass
class SimofOutput:
    logits: Tensor
    representation: Tensor
    clean_tokens: Dict[str, Tensor]
    reconstructed_tokens: Dict[str, Tensor]
    masked_modalities: Tensor
    subject_logits: Tensor | None


class SimofNet(nn.Module):
    """Masked token fusion with emotion and subject-adversarial objectives."""

    def __init__(
        self,
        modality_dims: Mapping[str, int],
        num_classes: int,
        num_subjects: int,
        token_dim: int = 64,
        fusion_layers: int = 2,
        fusion_heads: int = 4,
        dropout: float = 0.2,
        mask_probability: float = 0.25,
    ) -> None:
        super().__init__()
        if not modality_dims:
            raise ValueError("At least one modality is required")
        if token_dim % fusion_heads:
            raise ValueError("token_dim must be divisible by fusion_heads")

        self.modalities = tuple(modality_dims)
        self.mask_probability = mask_probability
        self.encoders = nn.ModuleDict(
            {
                name: TemporalTokenEncoder(input_dim, token_dim, dropout)
                for name, input_dim in modality_dims.items()
            }
        )
        self.modality_embeddings = nn.Parameter(
            torch.randn(1, len(self.modalities), token_dim) * 0.02
        )
        self.mask_tokens = nn.Parameter(
            torch.randn(1, len(self.modalities), token_dim) * 0.02
        )
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=fusion_heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(
            fusion_layer,
            num_layers=fusion_layers,
            norm=nn.LayerNorm(token_dim),
        )
        self.reconstruction_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(token_dim, token_dim * 2),
                    nn.GELU(),
                    nn.Linear(token_dim * 2, token_dim),
                )
                for name in self.modalities
            }
        )
        self.emotion_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, num_classes),
        )
        self.subject_head = (
            nn.Sequential(
                nn.LayerNorm(token_dim),
                nn.Linear(token_dim, token_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(token_dim, num_subjects),
            )
            if num_subjects > 0
            else None
        )

    def _sample_masks(self, batch_size: int, device: torch.device) -> Tensor:
        masks = torch.rand(batch_size, len(self.modalities), device=device)
        masks = masks < self.mask_probability
        # Keep at least one observed modality for every sample.
        all_masked = masks.all(dim=1)
        if all_masked.any():
            rows = all_masked.nonzero(as_tuple=False).squeeze(1)
            keep = torch.randint(len(self.modalities), (len(rows),), device=device)
            masks[rows, keep] = False
        return masks

    def forward(
        self,
        inputs: Mapping[str, Tensor],
        valid_steps: Mapping[str, Tensor] | None = None,
        apply_masking: bool = True,
        adversary_strength: float = 1.0,
    ) -> SimofOutput:
        missing = set(self.modalities).difference(inputs)
        if missing:
            raise KeyError(f"Missing model inputs: {sorted(missing)}")

        clean = {
            name: self.encoders[name](
                inputs[name],
                None if valid_steps is None else valid_steps.get(name),
            )
            for name in self.modalities
        }
        stacked = torch.stack([clean[name] for name in self.modalities], dim=1)
        if self.training and apply_masking and self.mask_probability > 0:
            masked = self._sample_masks(stacked.shape[0], stacked.device)
        else:
            masked = torch.zeros(
                stacked.shape[:2], dtype=torch.bool, device=stacked.device
            )
        tokens = torch.where(masked.unsqueeze(-1), self.mask_tokens, stacked)
        fused_tokens = self.fusion(tokens + self.modality_embeddings)
        representation = fused_tokens.mean(dim=1)
        reconstructed = {
            name: self.reconstruction_heads[name](fused_tokens[:, index])
            for index, name in enumerate(self.modalities)
        }
        subject_logits = None
        if self.subject_head is not None:
            subject_logits = self.subject_head(
                gradient_reverse(representation, adversary_strength)
            )
        return SimofOutput(
            logits=self.emotion_head(representation),
            representation=representation,
            clean_tokens=clean,
            reconstructed_tokens=reconstructed,
            masked_modalities=masked,
            subject_logits=subject_logits,
        )


def supervised_contrastive_loss(
    representations: Tensor, labels: Tensor, temperature: float = 0.1
) -> Tensor:
    """Supervised contrastive loss with safe handling of singleton classes."""
    features = F.normalize(representations, dim=-1)
    similarities = features @ features.T / temperature
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = labels[:, None].eq(labels[None, :]) & ~diagonal
    valid_anchor = positive.any(dim=1)
    if not valid_anchor.any():
        return similarities.sum() * 0.0
    similarities = similarities - similarities.max(dim=1, keepdim=True).values.detach()
    exp_similarity = torch.exp(similarities).masked_fill(diagonal, 0.0)
    log_probability = similarities - torch.log(
        exp_similarity.sum(dim=1, keepdim=True).clamp_min(1e-12)
    )
    mean_positive = (
        (log_probability * positive).sum(dim=1)
        / positive.sum(dim=1).clamp_min(1)
    )
    return -mean_positive[valid_anchor].mean()


def masked_reconstruction_loss(output: SimofOutput) -> Tensor:
    losses = []
    for index, name in enumerate(output.clean_tokens):
        selected = output.masked_modalities[:, index]
        if selected.any():
            losses.append(
                F.smooth_l1_loss(
                    output.reconstructed_tokens[name][selected],
                    output.clean_tokens[name][selected].detach(),
                )
            )
    if not losses:
        return output.representation.sum() * 0.0
    return torch.stack(losses).mean()
