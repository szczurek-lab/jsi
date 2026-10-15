from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
from loguru import logger
from tqdm import tqdm

from joint_improvement.utils.data.target_transforms import ZScoreScaler

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from joint_improvement.tokenizers.smiles import SMILESTokenizer

from experiments.offline_optimization.helpers import (
    manual_docking_target_transform,
)
from experiments.offline_optimization_optimized.inference import (
    calculate_model_predictions,
    is_valid_and_radical_free,
)


def _truncate_at_eos(samples: torch.Tensor, eos_token_id: int) -> list[torch.Tensor]:
    """Cut each row of a batched generation at its first EOS token.

    ``generate`` tracks which rows have finished but does not stop sampling for
    them, so in a batch it keeps appending tokens to a finished row until every
    row has emitted EOS. ``decode`` skips special tokens rather than stopping at
    them, so those trailing tokens would otherwise be concatenated onto the
    molecule. Rows that never emit EOS are returned whole, matching what
    single-sequence generation produces when it hits the length cap.
    """
    truncated: list[torch.Tensor] = []
    for row in samples:
        eos_positions = (row == eos_token_id).nonzero()
        end = int(eos_positions[0].item()) + 1 if eos_positions.numel() else row.size(0)
        truncated.append(row[:end])
    return truncated


def _model_predictions_to_scores(predictions: torch.Tensor) -> float:
    # predictions = manual_docking_target_transform(
    #     predictions
    # )  
    # ds_predictions = (predictions[:, 0] - 8.19646667) / 1.02184514
    ds_predictions = (-1) * predictions[:, 0]
    ds_predictions = (ds_predictions + 1) / 2
    # sa_predictions = (predictions[:, 1] - 3.06933226) / 0.84075993
    sa_predictions = (-1) * predictions[:, 1]
    sa_predictions = (sa_predictions + 1) / 2
    # qed_predictions = (predictions[:, 2] - 0.73222901) / 0.14083078
    qed_predictions = predictions[:, 2]
    qed_predictions = (qed_predictions + 1) / 2
    return (ds_predictions + sa_predictions + qed_predictions) / 3

# return (ds_predictions + sa_predictions + qed_predictions) / 3

def oracle_fn(
    input_idx: torch.Tensor,
    tokenizer: SMILESTokenizer,
    target_transforms: list[ZScoreScaler],
    model: torch.nn.Module,
    device: torch.device,
) -> float:
    smiles = tokenizer.decode(input_idx)
    # if not (calculate_validity(smiles) & (not has_radicals(smiles))):
    #     return 0.0

    input_idx = input_idx.unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_idx).to(device)
    predictions = (
        model.predict(
            input_ids=input_idx,
            attention_mask=attention_mask,
        )
        .detach()
        .cpu()
    )
    # for target_transform in target_transforms:
    #     predictions = target_transform.inverse_transform(predictions)
        
    # if predictions[:, 1].item() > 5:
    #     return 0.0
    
    # if predictions[:, 2].item() < 0.5:
    #     return 0.0
    
    # if predictions[:, 1].item() > 5:
    #     return 0.0
    
    return _model_predictions_to_scores(predictions).item()


def sample_solutions(
    tokenizer: SMILESTokenizer,
    model: torch.nn.Module,
    advantage_fn: Callable,
    oracle_fn: Callable,
    device: torch.device,
    num_samples: int,
    max_sequence_length: int,
    temperature: float,
    top_k: int | None,
    beam_width: int,
    num_rounds: int,
    advantage_constant: float,
    normalize_advantage_value: bool,
    min_nucleus_top_p: float,
    target_transforms: list[ZScoreScaler],
    rng: np.random.Generator,
    replan_steps: int = 10,
    best_of_n: int = 256,
) -> tuple[Sequence[str], Sequence[float], Sequence[np.ndarray]]:
    """Samples new solutions from the model.

    Returns tuples of (SMILES, ranking_score, predicted_[ds, sa, qed]) where the
    predicted values are on the physical scale (inverse-transformed model predictions).
    """
    prefix_input_ids = (
        torch.tensor([tokenizer.task_token_ids["lm"], tokenizer.bos_token_id])
        .unsqueeze(0)
        .to(device)
    )
    oracle = partial(oracle_fn, tokenizer=tokenizer, target_transforms=target_transforms, model=model, device=device)

    sampled_solutions: list[str] = []
    sampled_scores: list[float] = []
    sampled_predicted_values: list[np.ndarray] = []

    with tqdm(total=num_samples, desc=f"Sampling new solutions using best of {best_of_n}") as pbar:
        
        for idx in range(num_samples):
            
            # Draw all best-of-n candidates in one batch. `generate` samples each row
            # independently, so this is the same distribution as n sequential draws
            # without paying the per-call launch overhead n times.
            samples = model.generate(
                prefix_input_ids=prefix_input_ids.repeat(best_of_n, 1),
                max_sequence_length=max_sequence_length - len(prefix_input_ids[0]),
                eos_token_id=tokenizer.eos_token_id,
                temperature=temperature,
                top_k=top_k,
                generator=rng,
            )
            smiles = [
                tokenizer.decode(row, skip_special_tokens=True)
                for row in _truncate_at_eos(samples, tokenizer.eos_token_id)
            ]
            valid_smiles = [
                smile for smile in smiles if is_valid_and_radical_free(smile)
            ]  # SATURN-style safety guards ensuring comparability

            if len(valid_smiles) == 0:
                continue
            
            # TODO: add diversity filtering

            predictions = calculate_model_predictions(
                valid_smiles,
                tokenizer,
                model,
                device,
                target_transforms=target_transforms,
            )  # raw predictions
            scores = _model_predictions_to_scores(predictions)
            best_idx = np.argmax(
                scores
            )  # choose the lowest docking score (best)
            best_solution = valid_smiles[best_idx]
            best_score = scores[best_idx]
            best_predicted_values = np.asarray(predictions[best_idx])
            if best_solution not in sampled_solutions:
                sampled_solutions.append(best_solution)
                sampled_scores.append(best_score)
                sampled_predicted_values.append(best_predicted_values)
            else:
                continue
            pbar.update(1)

    if len(sampled_solutions) > num_samples:
        return (
            sampled_solutions[:num_samples],
            sampled_scores[:num_samples],
            sampled_predicted_values[:num_samples],
        )
    return sampled_solutions, sampled_scores, sampled_predicted_values
