"""
Enhanced scoring functions for multi-objective optimization.

Current baseline: Sum of Z-score normalized + min-max normalized rewards
This module provides enhanced alternatives that can be tested and compared.
"""

from __future__ import annotations

import numpy as np
import torch
from typing import Literal, Callable

from experiments.offline_optimization.helpers import manual_docking_target_transform


# Constants from current implementation
DS_MEAN = 8.19646667
DS_STD = 1.02184514
SA_MEAN = 3.06933226
SA_STD = 0.84075993
QED_MEAN = 0.73222901
QED_STD = 0.14083078

# Thresholds in normalized space (after manual_docking_target_transform)
DS_THRESHOLD = 0.515  # DS < -10.3 → normalized > 0.515
SA_THRESHOLD = 0.556  # SA < 5 → normalized > 0.556
QED_THRESHOLD = 0.5   # QED > 0.5


def _normalize_predictions(predictions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Normalize predictions to [0,1] range following current approach.
    
    Returns:
        ds_normalized, sa_normalized, qed_normalized: All in [0,1] range
    """
    # Reverse z-score normalization
    ds_predictions = (predictions[:, 0] - DS_MEAN) / DS_STD
    ds_predictions = (-1) * ds_predictions  # Negate (lower is better for raw DS)
    ds_predictions = (ds_predictions + 1) / 2  # Min-max to [0,1]
    
    sa_predictions = (predictions[:, 1] - SA_MEAN) / SA_STD
    sa_predictions = (-1) * sa_predictions  # Negate (lower is better for raw SA)
    sa_predictions = (sa_predictions + 1) / 2  # Min-max to [0,1]
    
    qed_predictions = (predictions[:, 2] - QED_MEAN) / QED_STD
    qed_predictions = (qed_predictions + 1) / 2  # Min-max to [0,1]
    
    return ds_predictions, sa_predictions, qed_predictions


def baseline_sum(predictions: torch.Tensor) -> torch.Tensor:
    """
    Baseline: Simple sum of normalized rewards (current approach).
    
    This is the current working approach.
    """
    ds, sa, qed = _normalize_predictions(predictions)
    return ds + sa + qed


def weighted_sum(
    predictions: torch.Tensor,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> torch.Tensor:
    """
    Weighted sum of normalized rewards.
    
    Args:
        predictions: Model predictions (batch_size, 3)
        weights: Weights for [DS, SA, QED]. Default emphasizes DS.
    
    Returns:
        Weighted sum scores
    """
    ds, sa, qed = _normalize_predictions(predictions)
    weights_tensor = torch.tensor(weights, device=predictions.device, dtype=predictions.dtype)
    return weights_tensor[0] * ds + weights_tensor[1] * sa + weights_tensor[2] * qed


def multiplicative(predictions: torch.Tensor) -> torch.Tensor:
    """
    Multiplicative combination: ds * sa * qed.
    
    Strongly enforces all objectives must be good.
    """
    ds, sa, qed = _normalize_predictions(predictions)
    return ds * sa * qed


def geometric_mean(predictions: torch.Tensor) -> torch.Tensor:
    """
    Geometric mean: (ds * sa * qed)^(1/3).
    
    Balanced between sum and product.
    """
    ds, sa, qed = _normalize_predictions(predictions)
    product = ds * sa * qed
    return torch.pow(product, 1.0 / 3.0)


def hybrid_sum_multiply(
    predictions: torch.Tensor,
    base_weight: float = 1.0,
    multiply_weight: float = 0.5,
) -> torch.Tensor:
    """
    Hybrid: Sum + Multiplicative boost.
    
    Combines benefits of additive and multiplicative approaches.
    
    Args:
        predictions: Model predictions
        base_weight: Weight for sum term
        multiply_weight: Weight for multiplicative term
    """
    ds, sa, qed = _normalize_predictions(predictions)
    base_score = ds + sa + qed
    multiply_score = ds * sa * qed
    return base_weight * base_score + multiply_weight * multiply_score


def threshold_penalty(
    predictions: torch.Tensor,
    penalty_strength: float = 2.0,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> torch.Tensor:
    """
    Weighted sum with soft penalties for missing thresholds.
    
    Args:
        predictions: Model predictions
        penalty_strength: Strength of penalty for missing thresholds
        weights: Weights for [DS, SA, QED]
    """
    ds, sa, qed = _normalize_predictions(predictions)
    
    # Base weighted sum
    base = weights[0] * ds + weights[1] * sa + weights[2] * qed
    
    # Soft penalties for missing thresholds
    ds_penalty = torch.maximum(
        torch.tensor(0.0, device=predictions.device),
        DS_THRESHOLD - ds
    ) * penalty_strength
    sa_penalty = torch.maximum(
        torch.tensor(0.0, device=predictions.device),
        SA_THRESHOLD - sa
    ) * penalty_strength
    qed_penalty = torch.maximum(
        torch.tensor(0.0, device=predictions.device),
        QED_THRESHOLD - qed
    ) * penalty_strength
    
    return base - ds_penalty - sa_penalty - qed_penalty


def threshold_bonus(
    predictions: torch.Tensor,
    bonus_strength: float = 1.5,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> torch.Tensor:
    """
    Weighted sum with bonuses for exceeding thresholds.
    
    Args:
        predictions: Model predictions
        bonus_strength: Strength of bonus for exceeding thresholds
        weights: Weights for [DS, SA, QED]
    """
    ds, sa, qed = _normalize_predictions(predictions)
    
    # Base weighted sum
    base = weights[0] * ds + weights[1] * sa + weights[2] * qed
    
    # Bonuses for exceeding thresholds
    ds_bonus = torch.maximum(
        torch.tensor(0.0, device=predictions.device),
        ds - DS_THRESHOLD
    ) * bonus_strength
    sa_bonus = torch.maximum(
        torch.tensor(0.0, device=predictions.device),
        sa - SA_THRESHOLD
    ) * bonus_strength
    qed_bonus = torch.maximum(
        torch.tensor(0.0, device=predictions.device),
        qed - QED_THRESHOLD
    ) * bonus_strength
    
    return base + ds_bonus + sa_bonus + qed_bonus


def sigmoid_gating(
    predictions: torch.Tensor,
    steepness: float = 20.0,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> torch.Tensor:
    """
    Weighted sum with sigmoid gates for smooth threshold enforcement.
    
    Args:
        predictions: Model predictions
        steepness: Steepness of sigmoid (higher = sharper threshold)
        weights: Weights for [DS, SA, QED]
    """
    ds, sa, qed = _normalize_predictions(predictions)
    
    # Base weighted sum
    base = weights[0] * ds + weights[1] * sa + weights[2] * qed
    
    # Sigmoid gates
    ds_gate = 1.0 / (1.0 + torch.exp(-steepness * (ds - DS_THRESHOLD)))
    sa_gate = 1.0 / (1.0 + torch.exp(-steepness * (sa - SA_THRESHOLD)))
    qed_gate = 1.0 / (1.0 + torch.exp(-steepness * (qed - QED_THRESHOLD)))
    
    return base * ds_gate * sa_gate * qed_gate


def sigmoid_heavy_penalty(
    predictions: torch.Tensor,
    penalty_strength: float = 10.0,
    steepness: float = 50.0,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
    """
    Sum with heavy sigmoid-based penalties for being below thresholds.
    
    Heavily penalizes being far from thresholds. Once you cross the threshold,
    the penalty disappears (sigmoid approaches 1, acting as a gate).
    
    The penalty is computed as:
    - When value << threshold: Large penalty (sigmoid → 0, so penalty is large)
    - When value >= threshold: No penalty (sigmoid → 1, so penalty → 0)
    
    Args:
        predictions: Model predictions
        penalty_strength: Maximum penalty strength when far below threshold
        steepness: Steepness of sigmoid (higher = sharper transition at threshold)
        weights: Weights for [DS, SA, QED] in base sum
    
    Returns:
        Scores with heavy penalties for missing thresholds
    """
    ds, sa, qed = _normalize_predictions(predictions)
    
    # Base sum (can be weighted or equal)
    base = weights[0] * ds + weights[1] * sa + weights[2] * qed
    
    # Sigmoid penalty gates: 1/(1 + exp(steepness * (threshold - value)))
    # When value << threshold: gate → 0 (heavy penalty)
    # When value >= threshold: gate → 1 (no penalty)
    ds_gate = 1.0 / (1.0 + torch.exp(steepness * (DS_THRESHOLD - ds)))
    sa_gate = 1.0 / (1.0 + torch.exp(steepness * (SA_THRESHOLD - sa)))
    qed_gate = 1.0 / (1.0 + torch.exp(steepness * (QED_THRESHOLD - qed)))
    
    # Penalty = penalty_strength * (1 - gate)
    # When gate → 0 (far below): penalty → penalty_strength
    # When gate → 1 (at/above): penalty → 0
    ds_penalty = penalty_strength * (1.0 - ds_gate)
    sa_penalty = penalty_strength * (1.0 - sa_gate)
    qed_penalty = penalty_strength * (1.0 - qed_gate)
    
    # Subtract penalties from base score
    return base - ds_penalty - sa_penalty - qed_penalty


def threshold_boost(
    predictions: torch.Tensor,
    boost_strength: float = 2.0,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> torch.Tensor:
    """
    Weighted sum with multiplicative boost when all thresholds are met.
    
    Args:
        predictions: Model predictions
        boost_strength: Multiplicative boost factor when all thresholds met
        weights: Weights for [DS, SA, QED]
    """
    ds, sa, qed = _normalize_predictions(predictions)
    
    # Base weighted sum
    base = weights[0] * ds + weights[1] * sa + weights[2] * qed
    
    # Check if all thresholds met
    all_met = (ds >= DS_THRESHOLD) & (sa >= SA_THRESHOLD) & (qed >= QED_THRESHOLD)
    boost_factor = torch.where(all_met, torch.tensor(boost_strength, device=predictions.device), torch.tensor(1.0, device=predictions.device))
    
    return base * boost_factor


def dynamic_weighted_sum(
    predictions: torch.Tensor,
    round_number: int,
    max_rounds: int = 20,
) -> torch.Tensor:
    """
    Weighted sum with dynamic weights that change over optimization rounds.
    
    Early rounds: Focus on DS (hardest objective)
    Later rounds: Balance all objectives
    
    Args:
        predictions: Model predictions
        round_number: Current optimization round
        max_rounds: Total number of optimization rounds
    """
    ds, sa, qed = _normalize_predictions(predictions)
    
    # Progress from 0 to 1
    progress = min(round_number / max_rounds, 1.0)
    
    # Early: DS-focused, Late: balanced
    ds_weight = 0.7 - 0.2 * progress  # 0.7 → 0.5
    sa_weight = 0.15 + 0.1 * progress  # 0.15 → 0.25
    qed_weight = 0.15 + 0.1 * progress  # 0.15 → 0.25
    
    return ds_weight * ds + sa_weight * sa + qed_weight * qed


def power_mean(
    predictions: torch.Tensor,
    p: float = 2.0,
) -> torch.Tensor:
    """
    Power mean (generalized mean) of normalized rewards.
    
    p=1: Arithmetic mean (sum/3)
    p→∞: Maximum
    p→-∞: Minimum
    p=2: Quadratic mean
    
    Args:
        predictions: Model predictions
        p: Power parameter
    """
    ds, sa, qed = _normalize_predictions(predictions)
    
    if p == 0:
        # Geometric mean (limit as p→0)
        return torch.pow(ds * sa * qed, 1.0 / 3.0)
    elif p == float('inf'):
        return torch.maximum(torch.maximum(ds, sa), qed)
    elif p == float('-inf'):
        return torch.minimum(torch.minimum(ds, sa), qed)
    else:
        # General case
        mean_p = (ds**p + sa**p + qed**p) / 3.0
        return torch.pow(mean_p, 1.0 / p)


# Mapping of strategy names to functions
SCORING_FUNCTIONS = {
    "baseline_sum": baseline_sum,
    "weighted_sum": weighted_sum,
    "multiplicative": multiplicative,
    "geometric_mean": geometric_mean,
    "hybrid_sum_multiply": hybrid_sum_multiply,
    "threshold_penalty": threshold_penalty,
    "threshold_bonus": threshold_bonus,
    "sigmoid_gating": sigmoid_gating,
    "sigmoid_heavy_penalty": sigmoid_heavy_penalty,
    "threshold_boost": threshold_boost,
    "dynamic_weighted_sum": dynamic_weighted_sum,
    "power_mean": power_mean,
}


def get_scoring_function(
    strategy: str | Literal[
        "baseline_sum",
        "weighted_sum",
        "multiplicative",
        "geometric_mean",
        "hybrid_sum_multiply",
        "threshold_penalty",
        "threshold_bonus",
        "sigmoid_gating",
        "sigmoid_heavy_penalty",
        "threshold_boost",
        "dynamic_weighted_sum",
        "power_mean",
    ],
    **kwargs,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Get a scoring function by name.
    
    Args:
        strategy: Name of the scoring strategy
        **kwargs: Additional arguments to pass to the scoring function
    
    Returns:
        Scoring function that takes predictions and returns scores
    
    Example:
        >>> scorer = get_scoring_function("weighted_sum", weights=(0.6, 0.25, 0.15))
        >>> scores = scorer(predictions)
    """
    if strategy not in SCORING_FUNCTIONS:
        raise ValueError(
            f"Unknown strategy: {strategy}. "
            f"Available: {list(SCORING_FUNCTIONS.keys())}"
        )
    
    func = SCORING_FUNCTIONS[strategy]
    
    # Return partial function with kwargs if provided
    if kwargs:
        from functools import partial
        return partial(func, **kwargs)
    
    return func

