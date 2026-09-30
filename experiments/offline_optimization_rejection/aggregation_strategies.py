"""
Brainstorming document: Aggregation strategies for multi-objective optimization
Target: DS < -10.3, QED > 0.5, SA < 5

After manual_docking_target_transform:
- DS: -target[:, 0] / 20  (DS=-10.3 → normalized=0.515, higher is better)
- SA: (10 - target[:, 1]) / 9  (SA=5 → normalized=0.556, higher is better)
- QED: target[:, 2]  (already [0,1], higher is better)

Thresholds in normalized space:
- DS_norm > 0.515
- SA_norm > 0.556
- QED > 0.5
"""

import numpy as np
from typing import Any


def strategy_1_hard_gating(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
) -> np.ndarray:
    """
    Strategy 1: Hard threshold gating with multiplicative reward
    
    Only reward if ALL thresholds are met, otherwise return 0.
    This creates a strong incentive to meet all constraints.
    
    Pros: Very clear signal, forces all constraints
    Cons: No gradient for samples that don't meet all thresholds
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Check if all thresholds are met
    meets_ds = ds >= ds_threshold
    meets_sa = sa >= sa_threshold
    meets_qed = qed >= qed_threshold
    
    all_met = meets_ds & meets_sa & meets_qed
    
    # Only reward if all thresholds met, otherwise 0
    base_score = ds * sa * qed
    return np.where(all_met, base_score, 0.0)


def strategy_2_soft_sigmoid_gating(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    steepness: float = 20.0,
) -> np.ndarray:
    """
    Strategy 2: Soft threshold gating with sigmoid
    
    Use sigmoid functions to create smooth transitions around thresholds.
    Provides gradients even when thresholds aren't met.
    
    Pros: Smooth gradients, differentiable
    Cons: Less sharp cutoff, may allow sub-threshold samples
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Sigmoid gates: 1/(1 + exp(-steepness * (value - threshold)))
    ds_gate = 1.0 / (1.0 + np.exp(-steepness * (ds - ds_threshold)))
    sa_gate = 1.0 / (1.0 + np.exp(-steepness * (sa - sa_threshold)))
    qed_gate = 1.0 / (1.0 + np.exp(-steepness * (qed - qed_threshold)))
    
    # Multiply base score by gates
    base_score = ds * sa * qed
    return base_score * ds_gate * sa_gate * qed_gate


def strategy_3_threshold_bonuses(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    bonus_strength: float = 2.0,
) -> np.ndarray:
    """
    Strategy 3: Multiplicative with threshold bonuses
    
    Start with multiplicative base, add bonuses for meeting thresholds.
    Creates strong incentive to exceed thresholds.
    
    Pros: Rewards exceeding thresholds, maintains gradients
    Cons: May over-emphasize one constraint if others are easy
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    base_score = ds * sa * qed
    
    # Bonuses for meeting/exceeding thresholds
    ds_bonus = np.where(ds >= ds_threshold, bonus_strength * (ds - ds_threshold), 0.0)
    sa_bonus = np.where(sa >= sa_threshold, bonus_strength * (sa - sa_threshold), 0.0)
    qed_bonus = np.where(qed >= qed_threshold, bonus_strength * (qed - qed_threshold), 0.0)
    
    return base_score + ds_bonus + sa_bonus + qed_bonus


def strategy_4_penalty_based(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    penalty_strength: float = 10.0,
) -> np.ndarray:
    """
    Strategy 4: Penalty-based aggregation
    
    Start with weighted sum, subtract heavy penalties for missing thresholds.
    Ensures all constraints are important.
    
    Pros: Clear penalty structure, maintains gradients
    Cons: Need to tune penalty strength carefully
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Weighted base score (DS most important)
    base_score = 0.5 * ds + 0.3 * sa + 0.2 * qed
    
    # Penalties for missing thresholds
    ds_penalty = np.where(ds < ds_threshold, penalty_strength * (ds_threshold - ds), 0.0)
    sa_penalty = np.where(sa < sa_threshold, penalty_strength * (sa_threshold - sa), 0.0)
    qed_penalty = np.where(qed < qed_threshold, penalty_strength * (qed_threshold - qed), 0.0)
    
    return base_score - ds_penalty - sa_penalty - qed_penalty


def strategy_5_lexicographic(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    epsilon: float = 0.01,
) -> np.ndarray:
    """
    Strategy 5: Lexicographic ordering
    
    Prioritize DS first, then QED, then SA.
    Only consider next objective if previous is above threshold.
    
    Pros: Clear priority, ensures primary objective (DS) is met
    Cons: May ignore secondary objectives if primary is easy
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Primary: DS
    score = ds.copy()
    
    # Secondary: QED (only if DS threshold met)
    ds_met = ds >= ds_threshold
    score = np.where(ds_met, score + epsilon * qed, score)
    
    # Tertiary: SA (only if both DS and QED thresholds met)
    qed_met = qed >= qed_threshold
    both_met = ds_met & qed_met
    score = np.where(both_met, score + epsilon * epsilon * sa, score)
    
    return score


def strategy_6_exponential_rewards(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    exponent: float = 3.0,
) -> np.ndarray:
    """
    Strategy 6: Exponential rewards for exceeding thresholds
    
    Use exponential scaling to heavily reward exceeding thresholds.
    Creates strong incentive to push beyond minimum requirements.
    
    Pros: Strong reward for exceeding thresholds
    Cons: May create very large score differences
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Normalize by threshold (value > 1 if exceeds threshold)
    ds_ratio = ds / ds_threshold
    sa_ratio = sa / sa_threshold
    qed_ratio = qed / qed_threshold
    
    # Exponential scaling
    ds_reward = np.power(np.maximum(ds_ratio, 0.0), exponent)
    sa_reward = np.power(np.maximum(sa_ratio, 0.0), exponent)
    qed_reward = np.power(np.maximum(qed_ratio, 0.0), exponent)
    
    # Weighted combination
    return 0.5 * ds_reward + 0.3 * sa_reward + 0.2 * qed_reward


def strategy_7_multiplicative_with_gates(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    gate_strength: float = 5.0,
) -> np.ndarray:
    """
    Strategy 7: Multiplicative with threshold gates
    
    Multiply predictions, but gate each by threshold indicator.
    Missing a threshold heavily penalizes the score.
    
    Pros: Strong multiplicative structure, clear threshold enforcement
    Cons: Can create very small scores if one constraint is barely missed
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Threshold indicators (0 if below, 1 if above, with smooth transition)
    ds_indicator = np.maximum(0.0, np.minimum(1.0, gate_strength * (ds - ds_threshold) + 0.5))
    sa_indicator = np.maximum(0.0, np.minimum(1.0, gate_strength * (sa - sa_threshold) + 0.5))
    qed_indicator = np.maximum(0.0, np.minimum(1.0, gate_strength * (qed - qed_threshold) + 0.5))
    
    # Multiplicative with gates
    return ds * sa * qed * ds_indicator * sa_indicator * qed_indicator


def strategy_8_weighted_sum_with_multiplicative_boost(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    boost_strength: float = 2.0,
) -> np.ndarray:
    """
    Strategy 8: Weighted sum with multiplicative boost when all thresholds met
    
    Start with weighted sum, multiply by boost factor if all thresholds met.
    Balances individual objectives with constraint satisfaction.
    
    Pros: Balanced approach, strong reward for meeting all constraints
    Cons: May not be as strict as pure multiplicative
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Weighted base score
    base_score = 0.5 * ds + 0.3 * sa + 0.2 * qed
    
    # Check if all thresholds met
    all_met = (ds >= ds_threshold) & (sa >= sa_threshold) & (qed >= qed_threshold)
    
    # Boost if all thresholds met
    boost_factor = np.where(all_met, boost_strength, 1.0)
    
    return base_score * boost_factor


def strategy_9_curriculum_learning(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    round_number: int = 0,
    max_rounds: int = 20,
) -> np.ndarray:
    """
    Strategy 9: Curriculum learning approach
    
    Gradually increase constraint strictness over rounds.
    Early rounds focus on DS, later rounds enforce all constraints.
    
    Pros: Allows model to learn gradually
    Cons: Requires tracking round number
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Progress from 0 to 1 over rounds
    progress = min(round_number / max_rounds, 1.0)
    
    # Early: focus on DS only
    early_score = ds
    
    # Late: enforce all constraints multiplicatively
    late_score = ds * sa * qed
    late_gate = (
        (ds >= ds_threshold) & 
        (sa >= sa_threshold) & 
        (qed >= qed_threshold)
    ).astype(float)
    late_score = np.where(late_gate > 0, late_score, 0.0)
    
    # Interpolate
    return (1 - progress) * early_score + progress * late_score


def strategy_10_pareto_aware(
    predictions: np.ndarray,
    ds_threshold: float = 0.515,
    sa_threshold: float = 0.556,
    qed_threshold: float = 0.5,
    base_weight: float = 0.1,
) -> np.ndarray:
    """
    Strategy 10: Pareto-aware aggregation
    
    Use weighted sum, but heavily penalize if any constraint is far from threshold.
    Encourages balanced improvement across all objectives.
    
    Pros: Encourages balanced solutions
    Cons: May be less effective if one constraint is much harder
    """
    ds = predictions[:, 0]
    sa = predictions[:, 1]
    qed = predictions[:, 2]
    
    # Distance from thresholds (normalized)
    ds_dist = np.maximum(0.0, ds_threshold - ds) / ds_threshold
    sa_dist = np.maximum(0.0, sa_threshold - sa) / sa_threshold
    qed_dist = np.maximum(0.0, qed_threshold - qed) / qed_threshold
    
    # Penalty based on worst constraint
    worst_constraint = np.maximum(ds_dist, np.maximum(sa_dist, qed_dist))
    
    # Weighted sum
    base_score = 0.5 * ds + 0.3 * sa + 0.2 * qed
    
    # Apply penalty
    return base_score * (1.0 - base_weight * worst_constraint)


# Example usage and comparison
if __name__ == "__main__":
    # Example predictions (batch_size=3, features=3)
    # Row 1: All thresholds met
    # Row 2: DS and QED met, SA below threshold
    # Row 3: All below thresholds
    example_predictions = np.array([
        [0.6, 0.7, 0.6],  # All met
        [0.6, 0.4, 0.6],  # SA below
        [0.3, 0.3, 0.3],  # All below
    ])
    
    print("Example predictions:")
    print(example_predictions)
    print("\nStrategy results:")
    
    strategies = [
        ("Hard Gating", strategy_1_hard_gating),
        ("Soft Sigmoid", strategy_2_soft_sigmoid_gating),
        ("Threshold Bonuses", strategy_3_threshold_bonuses),
        ("Penalty Based", strategy_4_penalty_based),
        ("Lexicographic", strategy_5_lexicographic),
        ("Exponential", strategy_6_exponential_rewards),
        ("Multiplicative Gates", strategy_7_multiplicative_with_gates),
        ("Weighted + Boost", strategy_8_weighted_sum_with_multiplicative_boost),
        ("Curriculum", strategy_9_curriculum_learning),
        ("Pareto Aware", strategy_10_pareto_aware),
    ]
    
    for name, strategy_fn in strategies:
        try:
            if name == "Curriculum":
                scores = strategy_fn(example_predictions, round_number=10)
            else:
                scores = strategy_fn(example_predictions)
            print(f"{name:20s}: {scores}")
        except Exception as e:
            print(f"{name:20s}: Error - {e}")

