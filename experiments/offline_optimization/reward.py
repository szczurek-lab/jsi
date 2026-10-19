"""Reward functions for offline optimization."""

from __future__ import annotations

import torch


def reward_call(predictions: torch.Tensor) -> torch.Tensor:
    """Compute reward scores from Z-score model predictions.

    Negates DS and SA (lower-is-better objectives) and combines all three into a
    single scalar per sample as a weighted sum, with DS weighted twice as heavily
    as SA and QED. The weights sum to 1, so the reward keeps the scale of the
    previous uniform average.

    Parameters
    ----------
    predictions : torch.Tensor
        Z-score normalized predictions of shape (n_samples, 3): [ds, sa, qed].

    Returns
    -------
    torch.Tensor
        Reward scores of shape (n_samples,). Higher is better.
    """
    ds_reward = (-1) * predictions[:, 0]
    sa_reward = (-1) * predictions[:, 1]
    qed_reward = predictions[:, 2]
    return 0.5 * ds_reward + 0.25 * sa_reward + 0.25 * qed_reward


def reward_fn(
    input_idx: torch.Tensor,
    model: torch.nn.Module,
    device: torch.device,
) -> float:
    """Evaluate a single candidate using the model's predictor head and compute reward."""
    input_idx = input_idx.unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_idx).to(device)
    predictions = model.predict(input_idx, attention_mask=attention_mask).detach().cpu()
    return reward_call(predictions).item()
