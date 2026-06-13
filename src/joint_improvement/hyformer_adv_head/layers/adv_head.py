from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x, lambda_=1.0):
    return GradReverse.apply(x, lambda_)


class EnvironmentAdversaryHeadModule(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        num_targets: int,
        dropout_p: float,
        head_depth: int,
        head_act_fn: str,
    ) -> None:
        super().__init__()
        if head_depth < 1:
            raise ValueError(f"predictor_head_depth must be >= 1, got {head_depth}")

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout_p)
        self.head_depth = head_depth
        self.head_act_fn = head_act_fn

        # Dynamically build activation using your existing class helper
        activation = self._build_activation(head_act_fn)
        layers: list[nn.Module] = []

        # Layer 1: Force the bottleneck transition immediately (d_model -> hidden_dim)
        layers.append(nn.Linear(d_model, hidden_dim))
        layers.append(activation)
        if dropout_p > 0:
            layers.append(nn.Dropout(dropout_p))

        # Subsequent Layers: Keep the features capped at the bottleneck size
        for _ in range(head_depth - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(activation)
            if dropout_p > 0:
                layers.append(nn.Dropout(dropout_p))

        self.mlp = nn.Sequential(*layers)

        # The final classifier now projects from the low-capacity hidden_dim
        self.classifier = nn.Linear(hidden_dim, num_targets)

        self._init_weights()

    @staticmethod
    def _build_activation(head_act_fn: str) -> nn.Module:
        key = head_act_fn.lower().strip()
        if key == "gelu":
            return nn.GELU()
        if key == "relu":
            return nn.ReLU()
        if key in {"silu", "swish"}:
            return nn.SiLU()
        raise ValueError(f"Unsupported predictor_head_act_fn {head_act_fn!r}. Supported: 'gelu', 'relu', 'silu'.")

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def grl_lambda(self, step, max_steps, gamma=10.0):
        p = step / max_steps
        return 2.0 / (1.0 + math.exp(-gamma * p)) - 1.0

    def get_delayed_grl_lambda(self, current_step, total_steps, delay_ratio=0.5, gamma=10.0):
        """
        Locks GRL lambda at 0.0 for the first portion of training,
        then smoothly ramps up to 1.0.
        """
        p = float(current_step) / float(total_steps)

        # Phase 1: First 50% of epochs (Very low / no adversarial influence)
        if p < delay_ratio:
            return 0.0

        # Phase 2: Remaining 50% of epochs (Rescaled progress from 0.0 to 1.0)
        rescaled_p = (p - delay_ratio) / (1.0 - delay_ratio)
        return float(2.0 / (1.0 + np.exp(-gamma * rescaled_p)) - 1.0)

    def forward(self, pooled: torch.Tensor, step=None, max_steps=None) -> torch.Tensor:
        pooled = self.norm(pooled)
        pooled = self.dropout(pooled)

        # if step is not None:
        #     lambda_ = self.grl_lambda(step, max_steps)
        #     #lambda_ = self.get_delayed_grl_lambda(step, max_steps)
        # else:
        lambda_ = 1.0

        pooled = grad_reverse(pooled, lambda_)

        if self.mlp is not None:
            pooled = self.mlp(pooled)
        logits = self.classifier(pooled)
        return logits
