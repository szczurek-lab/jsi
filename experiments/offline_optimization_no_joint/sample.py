from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm import tqdm

from joint_improvement.utils.chemistry import calculate_validity, has_radicals
from joint_improvement.utils.data.target_transforms import ZScoreScaler

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from joint_improvement.tokenizers.smiles import SMILESTokenizer
    from experiments.offline_optimization_no_joint.chemprop_predictor import ChempropPredictor

from experiments.offline_optimization_no_joint.helpers import calculate_model_predictions


def _model_predictions_to_scores(predictions):
    """Score z-score normalized predictions [docking_score, sa, qed]. Higher is better."""
    ds_predictions = (-1) * predictions[:, 0]
    ds_predictions = (ds_predictions + 1) / 2
    sa_predictions = (-1) * predictions[:, 1]
    sa_predictions = (sa_predictions + 1) / 2
    qed_predictions = predictions[:, 2]
    qed_predictions = (qed_predictions + 1) / 2
    return (ds_predictions + sa_predictions + qed_predictions) / 3


def oracle_fn(
    input_idx: torch.Tensor,
    tokenizer: SMILESTokenizer,
    model: torch.nn.Module,
    device: torch.device,
    **_,
) -> float:
    """Oracle for Hyformer predictor. Model outputs z-score predictions directly."""
    input_idx = input_idx.unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_idx).to(device)
    predictions = (
        model.predict(input_ids=input_idx, attention_mask=attention_mask).detach().cpu()
    )
    return float(_model_predictions_to_scores(predictions).item())


def oracle_fn_chemprop(
    input_idx: torch.Tensor,
    tokenizer: "SMILESTokenizer",
    model: "ChempropPredictor",
    **_,
) -> float:
    """Oracle for ChempropPredictor. Accepts same kwargs as oracle_fn (unused ones dropped)."""
    smiles = tokenizer.decode(input_idx)
    predictions = model.predict_zscore([smiles])  # [1, 3], z-score normalized
    predictions_tensor = torch.from_numpy(predictions).float()
    return float(_model_predictions_to_scores(predictions_tensor).item())


def sample_solutions(
    tokenizer: SMILESTokenizer,
    generator: torch.nn.Module,
    predictor: torch.nn.Module,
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
) -> tuple[Sequence[str], Sequence[float]]:
    """Samples new solutions from the model and returns tuples of (SMILES, ranking_score)."""
    prefix_input_ids = (
        torch.tensor([tokenizer.task_token_ids["lm"], tokenizer.bos_token_id])
        .unsqueeze(0)
        .to(device)
    )

    oracle = partial(
        oracle_fn,
        tokenizer=tokenizer,
        target_transforms=target_transforms,
        model=predictor,
        device=device,
    )

    sampled_solutions: list[str] = []
    sampled_scores: list[float] = []

    with tqdm(total=num_samples, desc="Sampling new solutions") as pbar:
        for _ in range(num_samples):
            samples = generator.generate(
                prefix_input_ids=prefix_input_ids,
                max_sequence_length=max_sequence_length - len(prefix_input_ids[0]),
                advantage_fn=advantage_fn,
                eos_token_id=tokenizer.eos_token_id,
                oracle_fn=oracle,
                temperature=temperature,
                top_k=top_k,
                beam_width=beam_width,
                num_rounds=num_rounds,
                advantage_constant=advantage_constant,
                normalize_advantage_value=normalize_advantage_value,
                min_nucleus_top_p=min_nucleus_top_p,
                rng=rng,
            )
            smiles = tokenizer.batch_decode(samples, skip_special_tokens=True)
            valid_smiles = [
                smile
                for smile in smiles
                if calculate_validity(smile) & (not has_radicals(smile))
            ]  # SATURN-style safety guards ensuring comparability
            if len(valid_smiles) == 0:
                continue

            predictions = calculate_model_predictions(
                valid_smiles,
                tokenizer,
                predictor,
                device,
                target_transforms=target_transforms,
            )  # z-score normalized
            scores = _model_predictions_to_scores(predictions)
            best_idx = int(np.argmax(scores))
            best_solution = valid_smiles[best_idx]
            best_score = float(scores[best_idx])
            if best_solution not in sampled_solutions:
                sampled_solutions.append(best_solution)
                sampled_scores.append(best_score)
            else:
                continue
            pbar.update(1)

    if len(sampled_solutions) > num_samples:
        return sampled_solutions[:num_samples], sampled_scores[:num_samples]
    return sampled_solutions, sampled_scores
