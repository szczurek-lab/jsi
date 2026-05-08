# Multi-Objective Scoring Function Enhancements

## Current Approach
The current `_model_predictions_to_scores` function:
1. Reverses z-score normalization for each objective
2. Transforms DS and SA (negate + min-max normalize to [0,1])
3. Transforms QED (min-max normalize to [0,1])
4. **Sums all three normalized rewards**

This simple additive approach has started working, but can be enhanced in several ways.

---

## Enhancement Categories

### 1. **Weighted Combinations**

#### 1.1 Adaptive Weighted Sum
Instead of equal weights (1:1:1), use learned or domain-informed weights:
```python
# Example: DS is most critical, QED and SA are secondary
weights = np.array([0.5, 0.3, 0.2])  # [DS, SA, QED]
return np.dot(normalized_rewards, weights)
```

**Pros**: Reflects relative importance of objectives  
**Cons**: Requires tuning or learning weights

#### 1.2 Dynamic Weighting Based on Progress
Adjust weights based on optimization round or current performance:
```python
# Early rounds: focus on DS
# Later rounds: balance all objectives
progress = round_number / max_rounds
ds_weight = 0.7 - 0.2 * progress  # Decreases from 0.7 to 0.5
sa_weight = 0.15 + 0.1 * progress  # Increases from 0.15 to 0.25
qed_weight = 0.15 + 0.1 * progress  # Increases from 0.15 to 0.25
```

**Pros**: Curriculum learning effect, focuses on hardest objective first  
**Cons**: Requires tracking optimization progress

#### 1.3 Self-Adaptive Weights Based on Distribution
Adjust weights based on current batch statistics:
```python
# Increase weight for objectives that are harder to optimize
ds_std = np.std(ds_normalized)
sa_std = np.std(sa_normalized)
qed_std = np.std(qed_normalized)
total_std = ds_std + sa_std + qed_std

# Higher variance = harder to optimize = higher weight
weights = np.array([ds_std, sa_std, qed_std]) / total_std
```

**Pros**: Automatically adapts to difficulty  
**Cons**: Can be unstable, may need smoothing

---

### 2. **Non-Linear Combinations**

#### 2.1 Multiplicative Combination
Use product instead of sum to enforce all objectives:
```python
# Product: all objectives must be good
return ds_normalized * sa_normalized * qed_normalized
```

**Pros**: Strongly enforces all objectives, creates sharper distinctions  
**Cons**: Can create very small scores, may be too strict

#### 2.2 Geometric Mean
Balance between sum and product:
```python
# Geometric mean: more balanced than product
return np.power(ds_normalized * sa_normalized * qed_normalized, 1/3)
```

**Pros**: Less extreme than product, still enforces all objectives  
**Cons**: Still can be too strict if one objective is poor

#### 2.3 Hybrid: Sum with Multiplicative Boost
Combine additive and multiplicative:
```python
base_score = ds_normalized + sa_normalized + qed_normalized
multiplicative_boost = ds_normalized * sa_normalized * qed_normalized
# Boost when all objectives are good
return base_score + 0.5 * multiplicative_boost
```

**Pros**: Benefits from both approaches  
**Cons**: More complex, requires tuning boost factor

#### 2.4 Power Mean (Generalized Mean)
Use power mean for different emphasis:
```python
p = 2.0  # p=1: arithmetic mean, p→∞: max, p→-∞: min
return np.power(
    (ds_normalized**p + sa_normalized**p + qed_normalized**p) / 3,
    1/p
)
```

**Pros**: Flexible, can interpolate between sum and max  
**Cons**: Requires tuning p parameter

---

### 3. **Threshold-Aware Scoring**

#### 3.1 Threshold Gating with Soft Penalties
Penalize missing thresholds but maintain gradients:
```python
ds_threshold = 0.515  # After normalization
sa_threshold = 0.556
qed_threshold = 0.5

# Base score
base = ds_normalized + sa_normalized + qed_normalized

# Soft penalties for missing thresholds
ds_penalty = np.maximum(0, ds_threshold - ds_normalized) * 2.0
sa_penalty = np.maximum(0, sa_threshold - sa_normalized) * 2.0
qed_penalty = np.maximum(0, qed_threshold - qed_normalized) * 2.0

return base - ds_penalty - sa_penalty - qed_penalty
```

**Pros**: Maintains gradients, enforces thresholds  
**Cons**: Requires tuning penalty strength

#### 3.2 Threshold Bonuses
Reward exceeding thresholds:
```python
base = ds_normalized + sa_normalized + qed_normalized

# Bonuses for exceeding thresholds
ds_bonus = np.maximum(0, ds_normalized - ds_threshold) * 1.5
sa_bonus = np.maximum(0, sa_normalized - sa_threshold) * 1.5
qed_bonus = np.maximum(0, qed_normalized - qed_threshold) * 1.5

return base + ds_bonus + sa_bonus + qed_bonus
```

**Pros**: Encourages exceeding minimum requirements  
**Cons**: May over-emphasize easy objectives

#### 3.3 Sigmoid Gating
Smooth threshold enforcement:
```python
steepness = 20.0
ds_gate = 1.0 / (1.0 + np.exp(-steepness * (ds_normalized - ds_threshold)))
sa_gate = 1.0 / (1.0 + np.exp(-steepness * (sa_normalized - sa_threshold)))
qed_gate = 1.0 / (1.0 + np.exp(-steepness * (qed_normalized - qed_threshold)))

base = ds_normalized + sa_normalized + qed_normalized
return base * ds_gate * sa_gate * qed_gate
```

**Pros**: Smooth, differentiable, maintains gradients  
**Cons**: Less sharp cutoff than hard thresholds

---

### 4. **Rank-Based Scoring**

#### 4.1 Rank-Based Normalization
Use ranks instead of raw values to reduce sensitivity to outliers:
```python
# Convert to ranks (higher rank = better)
ds_ranks = scipy.stats.rankdata(ds_normalized)
sa_ranks = scipy.stats.rankdata(sa_normalized)
qed_ranks = scipy.stats.rankdata(qed_normalized)

# Normalize ranks to [0,1]
n = len(ds_normalized)
ds_ranks_norm = ds_ranks / n
sa_ranks_norm = sa_ranks / n
qed_ranks_norm = qed_ranks / n

return ds_ranks_norm + sa_ranks_norm + qed_ranks_norm
```

**Pros**: Robust to outliers, focuses on relative performance  
**Cons**: Loses information about absolute differences

#### 4.2 Percentile-Based Scoring
Use percentile thresholds:
```python
# Calculate percentiles in current batch
ds_percentile = scipy.stats.percentileofscore(ds_normalized, ds_normalized) / 100
sa_percentile = scipy.stats.percentileofscore(sa_normalized, sa_normalized) / 100
qed_percentile = scipy.stats.percentileofscore(qed_normalized, qed_normalized) / 100

return ds_percentile + sa_percentile + qed_percentile
```

**Pros**: Adaptive to current distribution  
**Cons**: May not be stable across batches

---

### 5. **Pareto-Aware Scoring**

#### 5.1 Pareto Dominance Bonus
Add bonus for Pareto-optimal solutions:
```python
from src.joint_improvement.utils.metrics.hypervolume import is_non_dominated

# Check if solution is Pareto-optimal in current batch
rewards = np.stack([ds_normalized, sa_normalized, qed_normalized], axis=1)
is_pareto = is_non_dominated(rewards, maximize=True)

base = ds_normalized + sa_normalized + qed_normalized
pareto_bonus = is_pareto.astype(float) * 0.5  # 50% bonus for Pareto-optimal

return base + pareto_bonus
```

**Pros**: Encourages diverse, high-quality solutions  
**Cons**: Requires computing Pareto front (can be expensive)

#### 5.2 Hypervolume Contribution
Score based on hypervolume contribution:
```python
from src.joint_improvement.utils.metrics.hypervolume import calculate_hypervolume

# Calculate hypervolume with and without each solution
# Score = hypervolume contribution
# (More complex, requires efficient implementation)
```

**Pros**: Theoretically optimal for multi-objective optimization  
**Cons**: Computationally expensive, complex to implement

---

### 6. **Normalization Improvements**

#### 6.1 Adaptive Min-Max Normalization
Use batch statistics instead of fixed ranges:
```python
# Use current batch min/max for normalization
ds_min, ds_max = ds_normalized.min(), ds_normalized.max()
ds_adaptive = (ds_normalized - ds_min) / (ds_max - ds_min + 1e-8)

# Same for SA and QED
# Then sum
```

**Pros**: Adapts to current distribution  
**Cons**: Can be unstable, loses absolute scale information

#### 6.2 Robust Normalization (Median + IQR)
Use median and interquartile range instead of mean/std:
```python
ds_median = np.median(ds_normalized)
ds_iqr = np.percentile(ds_normalized, 75) - np.percentile(ds_normalized, 25)
ds_robust = (ds_normalized - ds_median) / (ds_iqr + 1e-8)
# Then normalize to [0,1] and sum
```

**Pros**: Robust to outliers  
**Cons**: May lose sensitivity to extreme values

#### 6.3 Quantile-Based Normalization
Normalize using quantiles:
```python
# Map to quantiles
ds_quantile = np.searchsorted(np.sort(ds_normalized), ds_normalized) / len(ds_normalized)
# Same for SA and QED
# Then sum
```

**Pros**: Robust, distribution-agnostic  
**Cons**: Loses information about value magnitudes

---

### 7. **Ensemble Approaches**

#### 7.1 Multiple Scoring Functions
Combine multiple scoring strategies:
```python
score1 = ds_normalized + sa_normalized + qed_normalized  # Current
score2 = ds_normalized * sa_normalized * qed_normalized  # Multiplicative
score3 = np.power(ds_normalized * sa_normalized * qed_normalized, 1/3)  # Geometric mean

# Weighted ensemble
return 0.5 * score1 + 0.3 * score2 + 0.2 * score3
```

**Pros**: Benefits from multiple perspectives  
**Cons**: More complex, requires tuning ensemble weights

#### 7.2 Round-Dependent Strategy Selection
Use different strategies at different optimization stages:
```python
if round_number < 5:
    # Early: focus on DS
    return ds_normalized * 2.0 + sa_normalized + qed_normalized
elif round_number < 15:
    # Middle: balanced
    return ds_normalized + sa_normalized + qed_normalized
else:
    # Late: enforce all with multiplicative
    return ds_normalized * sa_normalized * qed_normalized
```

**Pros**: Curriculum learning, adapts to optimization stage  
**Cons**: Requires tracking round number

---

### 8. **Advanced Techniques**

#### 8.1 Learned Scoring Function
Train a small neural network to combine objectives:
```python
# Small MLP that learns optimal combination
# Input: [ds_normalized, sa_normalized, qed_normalized]
# Output: single score
# Trained on historical optimization data
```

**Pros**: Can learn optimal combination from data  
**Cons**: Requires training data, adds complexity

#### 8.2 Multi-Task Learning Approach
Use separate scoring functions for different objectives, then combine:
```python
# DS-focused score
ds_score = ds_normalized * 2.0 - np.maximum(0, sa_threshold - sa_normalized)

# SA-focused score  
sa_score = sa_normalized * 2.0 - np.maximum(0, qed_threshold - qed_normalized)

# QED-focused score
qed_score = qed_normalized * 2.0 - np.maximum(0, ds_threshold - ds_normalized)

# Combine
return (ds_score + sa_score + qed_score) / 3
```

**Pros**: Balances multiple perspectives  
**Cons**: More complex, requires careful tuning

#### 8.3 Constraint Satisfaction Priority
Prioritize meeting all constraints, then optimize:
```python
# Phase 1: Constraint satisfaction
all_met = (ds_normalized >= ds_threshold) & \
          (sa_normalized >= sa_threshold) & \
          (qed_normalized >= qed_threshold)

# Phase 2: Optimization
if all_met:
    # All constraints met: optimize sum
    return ds_normalized + sa_normalized + qed_normalized
else:
    # Missing constraints: minimize distance to thresholds
    ds_dist = np.maximum(0, ds_threshold - ds_normalized)
    sa_dist = np.maximum(0, sa_threshold - sa_normalized)
    qed_dist = np.maximum(0, qed_threshold - qed_normalized)
    return -(ds_dist + sa_dist + qed_dist)  # Negative distance (closer is better)
```

**Pros**: Clear two-phase optimization  
**Cons**: May get stuck in constraint satisfaction phase

---

## Recommended Next Steps

### Quick Wins (Easy to Implement)
1. **Weighted Sum**: Change equal weights to `[0.5, 0.3, 0.2]` for [DS, SA, QED]
2. **Threshold Penalties**: Add soft penalties for missing thresholds
3. **Multiplicative Boost**: Add multiplicative term when all thresholds met

### Medium Effort (Moderate Complexity)
4. **Sigmoid Gating**: Implement smooth threshold enforcement
5. **Dynamic Weighting**: Adjust weights based on optimization round
6. **Hybrid Approach**: Combine sum with multiplicative boost

### Advanced (Higher Complexity)
7. **Pareto-Aware Scoring**: Add bonuses for Pareto-optimal solutions
8. **Ensemble Methods**: Combine multiple scoring strategies
9. **Learned Scoring**: Train a small network to learn optimal combination

---

## Implementation Priority

**Phase 1 (Immediate)**:
- Weighted sum with tuned weights
- Threshold-aware penalties/bonuses
- Multiplicative boost when all thresholds met

**Phase 2 (Short-term)**:
- Sigmoid gating for smooth threshold enforcement
- Dynamic weighting based on optimization progress
- Hybrid sum + multiplicative approach

**Phase 3 (Long-term)**:
- Pareto-aware scoring
- Ensemble of multiple strategies
- Learned scoring function

---

## Testing Strategy

For each enhancement:
1. **Ablation Study**: Compare with baseline (current sum approach)
2. **Hyperparameter Tuning**: Optimize weights, penalties, thresholds
3. **Cross-Validation**: Test across different optimization rounds
4. **Metrics**: Track hit rate, hypervolume, diversity, convergence speed






