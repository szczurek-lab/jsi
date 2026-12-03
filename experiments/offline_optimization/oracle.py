"""Oracle functions for offline optimization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from jsi.utils.chemistry import (
    calculate_docking_batch,
    calculate_qed_batch,
    calculate_sa_batch,
)

if TYPE_CHECKING:
    import torch


def oracle_call(solutions: list[str], target: str, device: torch.device) -> np.ndarray:
    """Call the oracle to evaluate solutions.
    
    Parameters
    ----------
    solutions : list[str]
        List of SMILES strings to evaluate.
    target : str
        Target protein for docking calculations.
    
    Returns
    -------
    np.ndarray
        Array of shape (n_solutions, 3) containing [docking_score, sa, qed] for each solution.
    """
    ds = calculate_docking_batch(solutions, target=target, device=device)
    sa = calculate_sa_batch(solutions)
    qed = calculate_qed_batch(solutions)
    return np.concatenate([ds.reshape(-1, 1), sa.reshape(-1, 1), qed.reshape(-1, 1)], axis=1)
