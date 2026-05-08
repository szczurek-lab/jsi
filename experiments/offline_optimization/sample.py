from __future__ import annotations

import warnings
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm import tqdm

from joint_improvement.utils.chemistry import calculate_validity, has_radicals
from joint_improvement.utils.data.target_transforms import ZScoreScaler

if TYPE_CHECKING:
    from collections.abc import Callable

    from joint_improvement.tokenizers.smiles import SMILESTokenizer

from experiments.offline_optimization.helpers import (
    calculate_log_chi_square_per_sample,
    calculate_model_log_probs,
    calculate_model_predictions,
    filter_flat_generation_dict,
)
from experiments.offline_optimization.reward import reward_call, reward_fn
from experiments.offline_optimization.solutions import SampledSolutions


def sample_solutions(
    tokenizer: SMILESTokenizer,
    model: torch.nn.Module,
    device: torch.device,
    num_samples: int,
    max_sequence_length: int,
    temperature: float,
    top_k: int | None,
    beam_width: int,
    num_rounds: int,
    advantage_constant: float | Callable[[int], float],
    normalize_advantage_value: bool,
    min_nucleus_top_p: float,
    target_transforms: list[ZScoreScaler],
    rng: np.random.Generator | np.random.RandomState,
    docking_score_threshold: float,
    sa_score_threshold: float,
    qed_score_threshold: float,
    safety_margin: float,
    run_until_batch_size: bool = False,
) -> SampledSolutions:
    """Sample solutions using SBS.

    Parameters
    ----------
    run_until_batch_size:
        If ``True``, keep running SBS calls until exactly ``num_samples`` unique
        valid hits are collected (no silent early stop). If ``False`` (default),
        run exactly ``num_samples`` SBS calls and warn if fewer hits are found.

    Returns
    -------
    SampledSolutions
        ``true_scores`` is ``None`` — fill it in after calling the oracle.
    """

    docking_score_threshold = docking_score_threshold * (1 + safety_margin)
    qed_score_threshold = qed_score_threshold * (1 - safety_margin)

    sampled_smiles: list[str] = []
    sampled_predicted_scores: list[np.ndarray] = []
    sampled_log_prob: list[float] = []
    sampled_round_idx: list[int] = []
    sampled_reward: list[float] = []

    reward = partial(reward_fn, model=model, device=device)

    prefix_input_ids = (
        torch.tensor([tokenizer.task_token_ids["lm"], tokenizer.bos_token_id])
        .unsqueeze(0)
        .to(device)
    )

    def _should_continue() -> bool:
        return len(sampled_smiles) < num_samples

    with tqdm(total=num_samples, desc="Sampling new solutions") as pbar:
        iterator = iter(_should_continue, False) if run_until_batch_size else range(num_samples)
        for _ in iterator:
            samples, per_candidate_info = model.generate(
                prefix_input_ids=prefix_input_ids,
                max_sequence_length=max_sequence_length - len(prefix_input_ids[0]),
                advantage_fn=lambda x: x,
                eos_token_id=tokenizer.eos_token_id,
                oracle_fn=reward,
                temperature=temperature,
                top_k=top_k,
                beam_width=beam_width,
                num_rounds=num_rounds,
                advantage_constant=advantage_constant,
                normalize_advantage_value=normalize_advantage_value,
                min_nucleus_top_p=min_nucleus_top_p,
                rng=rng,
                return_full_info=True,
            )
            smiles = tokenizer.batch_decode(samples)

            predictions_z = calculate_model_predictions(
                smiles, tokenizer, model, device, target_transforms=None,
            )
            predictions = predictions_z.detach().cpu().numpy().copy()
            for target_transform in target_transforms:
                predictions = target_transform.inverse_transform(predictions)

            predicted_ds = predictions[:, 0]
            predicted_sa = predictions[:, 1]
            predicted_qed = predictions[:, 2]

            invalid_mask = np.array(
                [not (calculate_validity(s) & (not has_radicals(s))) for s in smiles],
                dtype=bool,
            )
            predicted_ds[invalid_mask] = 0.0    # above any plausible threshold
            predicted_sa[invalid_mask] = 10.0   # above any plausible threshold
            predicted_qed[invalid_mask] = 0.0   # below any plausible threshold

            hits = (
                (predicted_ds <= docking_score_threshold)
                & (predicted_sa <= sa_score_threshold)
                & (predicted_qed >= qed_score_threshold)
            )

            hits_arr = np.asarray(hits, dtype=bool)
            if not hits_arr.any():
                continue

            rnd = np.asarray(per_candidate_info["round_idx"], dtype=int)
            early_stop_round = int(rnd[hits_arr].min())
            keep_indices = np.flatnonzero(rnd <= early_stop_round).tolist()

            predictions_z = predictions_z[keep_indices]
            predictions = predictions[keep_indices]
            smiles = [smiles[i] for i in keep_indices]
            per_candidate_info = filter_flat_generation_dict(per_candidate_info, keep_indices)
            hits_kept = hits_arr[np.asarray(keep_indices, dtype=int)]

            scores = reward_call(predictions_z)
            hits_kept_t = torch.as_tensor(hits_kept, device=scores.device, dtype=torch.bool)
            if not bool(hits_kept_t.any().item()):
                continue

            # Among hits, select the one most on-distribution under the current model
            # (lowest log chi-square between SBS log-probs and AR log-probs).
            hit_indices = np.flatnonzero(hits_kept)
            hit_smiles = [smiles[i] for i in hit_indices]
            hit_sbs_log_probs = np.array([per_candidate_info["log_prob"][i] for i in hit_indices])
            hit_ar_log_probs = calculate_model_log_probs(hit_smiles, tokenizer, model, device)
            log_chi2 = calculate_log_chi_square_per_sample(hit_sbs_log_probs, hit_ar_log_probs)
            best_idx = int(hit_indices[int(np.argmin(log_chi2))])
            best_solution = smiles[best_idx]

            if best_solution not in sampled_smiles:
                sampled_smiles.append(best_solution)
                sampled_predicted_scores.append(
                    np.asarray(predictions[best_idx], dtype=np.float64).reshape(3)
                )
                sampled_log_prob.append(float(per_candidate_info["log_prob"][best_idx]))
                sampled_round_idx.append(int(per_candidate_info["round_idx"][best_idx]))
                sampled_reward.append(float(scores[best_idx].item()))
                pbar.update(1)

    if len(sampled_smiles) < num_samples:
        warnings.warn(
            f"Only collected {len(sampled_smiles)}/{num_samples} unique solutions.",
            stacklevel=2,
        )

    pred_arr = (
        np.stack(sampled_predicted_scores, axis=0)
        if sampled_predicted_scores
        else np.zeros((0, 3), dtype=np.float64)
    )
    return SampledSolutions(
        smiles=sampled_smiles,
        predicted_scores=pred_arr,
        log_prob=np.asarray(sampled_log_prob, dtype=np.float64),
        round_idx=np.asarray(sampled_round_idx, dtype=np.int64),
        reward=np.asarray(sampled_reward, dtype=np.float64),
    )
