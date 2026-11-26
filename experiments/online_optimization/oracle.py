"""Oracle definition for z-score guided online optimization.

This module owns how a molecule is scored: the raw oracle call (docking, SA, QED),
the running z-score statistics used to normalize those objectives, the reward weights
that combine them, and the callable handed to the sampler as its leaf-evaluation function.
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch
from loguru import logger
from rdkit import Chem

from experiments.online_optimization.helpers import max_tanimoto_similarity_to_training
from jsi.utils.chemistry import (
    calculate_docking_batch,
    calculate_qed_batch,
    calculate_sa_batch,
    calculate_validity,
    has_radicals,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from experiments.online_optimization.helpers import OptimizationState


class ZScoreStats(TypedDict):
    docking_mean: float
    docking_std: float
    sa_mean: float
    sa_std: float
    qed_mean: float
    qed_std: float
    n: int


def oracle_call(solutions: list[str], target: str, device: str | torch.device, seed: int | None = None) -> np.ndarray:
    """Call the oracle to evaluate solutions.

    Parameters
    ----------
    solutions : list[str]
        List of SMILES strings to evaluate.
    target : str
        Target protein for docking calculations.
    device : str | torch.device
        Device to use for docking. Can be 'cpu', 'gpu', 'cuda', or torch.device.
        If torch.device, will be converted to 'cpu' or 'gpu' string.
    seed : int | None, optional
        Random seed for reproducible docking. If provided, sets DOCKING_SEED environment variable.

    Returns
    -------
    np.ndarray
        Array of shape (n_solutions, 3) containing [docking_score, sa, qed] for each solution.
    """
    # Set seed in environment for docking functions to use
    if seed is not None:
        os.environ["DOCKING_SEED"] = str(seed)

    # Convert to string format expected by calculate_docking_batch
    if isinstance(device, torch.device):
        device_str = "gpu" if device.type == "cuda" else "cpu"
    elif isinstance(device, str):
        # Normalize string: "cuda" or "cuda:0" -> "gpu", "cpu" -> "cpu"
        device_str = "gpu" if "cuda" in device.lower() else device.lower()
    else:
        device_str = "cpu"

    ds = calculate_docking_batch(solutions, target=target, device=device_str)
    sa = calculate_sa_batch(solutions)
    qed = calculate_qed_batch(solutions)
    return np.concatenate([ds.reshape(-1, 1), sa.reshape(-1, 1), qed.reshape(-1, 1)], axis=1)


def compute_zscore_stats(
    oracle_cache: dict[str, tuple[float, float, float, float]],
    eps: float,
) -> ZScoreStats:
    """Compute z-score stats over every molecule currently in the oracle cache."""
    docking = []
    sa = []
    qed = []
    for docking_score, sa_raw, qed_val, _max_sim in oracle_cache.values():
        if not (np.isfinite(docking_score) and np.isfinite(sa_raw) and np.isfinite(qed_val)):
            continue
        docking.append(float(docking_score))
        sa.append(float(sa_raw))
        qed.append(float(qed_val))

    if len(docking) == 0:
        return {
            "docking_mean": 0.0,
            "docking_std": 1.0,
            "sa_mean": 0.0,
            "sa_std": 1.0,
            "qed_mean": 0.0,
            "qed_std": 1.0,
            "n": 0,
        }

    docking_arr = np.array(docking, dtype=np.float64)
    sa_arr = np.array(sa, dtype=np.float64)
    qed_arr = np.array(qed, dtype=np.float64)

    docking_mean = float(np.mean(docking_arr))
    sa_mean = float(np.mean(sa_arr))
    qed_mean = float(np.mean(qed_arr))

    docking_std = float(np.std(docking_arr) + eps)
    sa_std = float(np.std(sa_arr) + eps)
    qed_std = float(np.std(qed_arr) + eps)

    return {
        "docking_mean": docking_mean,
        "docking_std": docking_std,
        "sa_mean": sa_mean,
        "sa_std": sa_std,
        "qed_mean": qed_mean,
        "qed_std": qed_std,
        "n": int(len(docking_arr)),
    }


def compute_zscore_stats_for_smiles(
    smiles_list: Sequence[str],
    oracle_cache: dict[str, tuple[float, float, float, float]],
    eps: float,
) -> ZScoreStats:
    """Compute z-score stats over a specific subset of cached SMILES (budgeted set)."""
    docking = []
    sa = []
    qed = []
    for smi in smiles_list:
        if smi not in oracle_cache:
            continue
        docking_score, sa_raw, qed_val, _max_sim = oracle_cache[smi]
        if not (np.isfinite(docking_score) and np.isfinite(sa_raw) and np.isfinite(qed_val)):
            continue
        docking.append(float(docking_score))
        sa.append(float(sa_raw))
        qed.append(float(qed_val))

    if len(docking) == 0:
        return {
            "docking_mean": 0.0,
            "docking_std": 1.0,
            "sa_mean": 0.0,
            "sa_std": 1.0,
            "qed_mean": 0.0,
            "qed_std": 1.0,
            "n": 0,
        }

    docking_arr = np.array(docking, dtype=np.float64)
    sa_arr = np.array(sa, dtype=np.float64)
    qed_arr = np.array(qed, dtype=np.float64)

    return {
        "docking_mean": float(np.mean(docking_arr)),
        "docking_std": float(np.std(docking_arr) + eps),
        "sa_mean": float(np.mean(sa_arr)),
        "sa_std": float(np.std(sa_arr) + eps),
        "qed_mean": float(np.mean(qed_arr)),
        "qed_std": float(np.std(qed_arr) + eps),
        "n": int(len(docking_arr)),
    }


def update_zscore_stats(state: OptimizationState, budget: int, eps: float, output_dir: Path) -> None:
    """Recompute the z-score statistics behind the reward and save them next to the results."""
    # Recompute z-score stats ONLY over the budgeted (kept) molecules so far.
    budgeted_smiles = [smi for smi in state.cumulative_molecules[: int(budget)] if smi in state.oracle_cache]
    state.stats_holder["stats"] = compute_zscore_stats_for_smiles(
        smiles_list=budgeted_smiles,
        oracle_cache=state.oracle_cache,
        eps=float(eps),
    )

    # Persist current z-score stats (if any) for reproducibility/debugging.
    if state.stats_holder["stats"] is not None:
        s = state.stats_holder["stats"]
        logger.debug(
            "Z-score stats: "
            f"n={s['n']} docking(mean={s['docking_mean']:.3f}, std={s['docking_std']:.3f}) "
            f"sa(mean={s['sa_mean']:.3f}, std={s['sa_std']:.3f}) "
            f"qed(mean={s['qed_mean']:.3f}, std={s['qed_std']:.3f})"
        )
        stats_path = output_dir / "zscore_stats.json"
        with open(stats_path, "w") as f:
            json.dump(s, f, indent=2)


def parse_reward_weights(raw: str) -> tuple[float, ...]:
    """Parse the ``docking,sa,qed`` weights. They are normalized by their sum where they are used."""
    weights = tuple(float(x) for x in str(raw).split(","))
    if len(weights) != 3:
        raise ValueError(f"--reward-weights must have exactly 3 comma-separated values, got: {raw!r}")
    return weights


def save_reward_weights(output_dir: Path, weights: tuple[float, ...], normalized: tuple[float, ...]) -> None:
    """Write the raw and the normalized reward weights next to the results."""
    with open(output_dir / "reward_weights.json", "w") as f:
        json.dump(
            {
                "docking_weight": weights[0],
                "sa_weight": weights[1],
                "qed_weight": weights[2],
                "docking_weight_normalized": normalized[0],
                "sa_weight_normalized": normalized[1],
                "qed_weight_normalized": normalized[2],
            },
            f,
            indent=2,
        )


def combined_score_zscore(
    docking_score: float,
    sa_raw: float,
    qed: float,
    stats: ZScoreStats,
    weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
) -> float:
    """Z-scored combined score with correct objective directions.

    - Docking: lower is better -> higher score should be better => z = (mean - docking) / std
    - SA: lower is better -> higher score should be better => z = (mean - sa) / std
    - QED: higher is better => z = (qed - mean) / std

    ``weights`` is (docking_weight, sa_weight, qed_weight); the weighted average
    is normalized by the sum of weights, so weights need not sum to 1.
    """
    zdock = (stats["docking_mean"] - float(docking_score)) / stats["docking_std"]
    zsa = (stats["sa_mean"] - float(sa_raw)) / stats["sa_std"]
    zqed = (float(qed) - stats["qed_mean"]) / stats["qed_std"]
    w_dock, w_sa, w_qed = weights
    return float((w_dock * zdock + w_sa * zsa + w_qed * zqed) / (w_dock + w_sa + w_qed))


def create_docking_oracle_zscore(
    target: str,
    device: str,
    tokenizer,
    oracle_cache: dict[str, tuple[float, float, float, float]],  # docking, sa_raw, qed, max_sim
    train_fingerprints: list,
    stats_holder: dict[str, ZScoreStats | None],
    zscore_eps: float,
    seed: int | None = None,
    validity_counts: dict[str, int] | None = None,
    reward_weights: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
) -> Callable[[torch.Tensor], float]:
    """Build the leaf-evaluation callable handed to the sampler."""
    docking_device = "gpu" if "cuda" in device.lower() else "cpu"
    invalid_penalty = 0
    docking_seed = seed
    if validity_counts is None:
        validity_counts = {"n_decoded": 0, "n_invalid": 0}

    def oracle_fn(input_idx: torch.Tensor | list) -> float:
        # (Same robust token->SMILES decoding as in run_oracle.py)
        if isinstance(input_idx, list):

            def flatten(lst):
                result = []
                for item in lst:
                    if isinstance(item, (list, tuple)):
                        result.extend(flatten(item))
                    elif isinstance(item, (int, float, np.integer, np.floating)):
                        result.append(int(item))
                    elif isinstance(item, torch.Tensor):
                        result.extend(flatten(item.tolist()))
                    else:
                        try:
                            result.append(int(item))
                        except (ValueError, TypeError):
                            pass
                return result

            flat_list = flatten(input_idx)
            if len(flat_list) == 0:
                return invalid_penalty
            input_idx = torch.tensor(flat_list, dtype=torch.long)
        elif isinstance(input_idx, torch.Tensor):
            if input_idx.dtype != torch.long:
                input_idx = input_idx.long()
            if input_idx.dim() > 1:
                input_idx = input_idx.flatten()
        else:
            return invalid_penalty

        if len(input_idx) == 0:
            return invalid_penalty

        if input_idx.dim() != 1:
            input_idx = input_idx.flatten()

        try:
            token_ids_list = input_idx.cpu().tolist()

            def ensure_flat_ints(lst):
                result = []
                for item in lst:
                    if isinstance(item, (list, tuple)):
                        result.extend(ensure_flat_ints(item))
                    else:
                        result.append(int(item))
                return result

            token_ids = ensure_flat_ints(token_ids_list)
        except (ValueError, TypeError, AttributeError):
            return invalid_penalty

        if len(token_ids) == 0:
            return invalid_penalty

        input_idx_clean = torch.tensor(token_ids, dtype=torch.long)
        try:
            smiles = tokenizer.decode(input_idx_clean)
        except (TypeError, ValueError, RuntimeError):
            return invalid_penalty

        validity_counts["n_decoded"] += 1
        if not calculate_validity(smiles) or has_radicals(smiles):
            validity_counts["n_invalid"] += 1
            return invalid_penalty

        # Canonicalize SMILES before caching to avoid duplicate oracle calls for the same molecule.
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return invalid_penalty
        canonical_smiles = Chem.MolToSmiles(mol)

        if canonical_smiles in oracle_cache:
            docking_score, sa_raw, qed, max_sim = oracle_cache[canonical_smiles]
        else:
            try:
                oracle_result = oracle_call([canonical_smiles], target=target, device=docking_device, seed=docking_seed)
                docking_score = float(oracle_result[0, 0])
                sa_raw = float(oracle_result[0, 1])
                qed = float(oracle_result[0, 2])
                max_sim = max_tanimoto_similarity_to_training(canonical_smiles, train_fingerprints)
                oracle_cache[canonical_smiles] = (docking_score, sa_raw, qed, max_sim)
            except Exception:
                return invalid_penalty

        # Use z-score stats computed in `main()` over the budgeted set.
        # If not available yet (very beginning), fall back to stats from the current cache.
        stats = stats_holder.get("stats")
        if stats is None:
            stats = compute_zscore_stats(oracle_cache=oracle_cache, eps=float(zscore_eps))
            stats_holder["stats"] = stats
        combined_score = combined_score_zscore(
            docking_score=docking_score, sa_raw=sa_raw, qed=qed, stats=stats, weights=reward_weights
        )

        return float(combined_score)

    return oracle_fn
