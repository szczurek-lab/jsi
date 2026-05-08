from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import torch
from tqdm import tqdm

from joint_improvement.utils.data.target_transforms import ZScoreScaler

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from joint_improvement.tokenizers.smiles import SMILESTokenizer

from experiments.amp.helpers import (
    calculate_model_predictions,
    compute_fitness,
    levenshtein_distance,
)


def _model_predictions_to_scores(predictions: torch.Tensor) -> torch.Tensor:
    """Convert MIC predictions to objective scores for maximization.

    Lower MIC is better, so we maximize ``-MIC``.
    """
    return -predictions[:, 0]


def oracle_fn(
    input_idx: torch.Tensor,
    tokenizer: SMILESTokenizer,
    target_transforms: list[ZScoreScaler],
    model: torch.nn.Module,
    device: torch.device,
    max_seq_len: int,
) -> float:
    seq = tokenizer.decode(input_idx.detach().cpu(), skip_special_tokens=True)
    if not seq.strip():
        return -1e9

    # Build prediction inputs exactly like `PredictionCollator`:
    #   input_ids = [task_token_id(prediction)] + tokenizer(seq) (which already includes BOS/EOS)
    tok = tokenizer([seq])
    encoded = tok["input_ids"][0]
    masks = tok["attention_mask"][0]

    pred_task_id = tokenizer.task_token_ids["prediction"]
    row_ids = [pred_task_id] + encoded
    row_mask = [1] + masks

    # Truncate before padding (matches collator ordering).
    row_ids = row_ids[:max_seq_len]
    row_mask = row_mask[:max_seq_len]

    pad_id = tokenizer.pad_token_id
    pad_to = ((max_seq_len + 31) // 32) * 32
    row_ids = row_ids + [pad_id] * (pad_to - len(row_ids))
    row_mask = row_mask + [0] * (pad_to - len(row_mask))

    ids = torch.tensor([row_ids], dtype=torch.long, device=device)
    attn = torch.tensor([row_mask], dtype=torch.long, device=device)

    with torch.inference_mode():
        pred_z = model.predict(input_ids=ids, attention_mask=attn).detach().cpu().numpy()

    mic = pred_z
    for target_transform in target_transforms:
        mic = target_transform.inverse_transform(mic)

    mic_value = float(np.asarray(mic, dtype=np.float32).reshape(-1)[0])
    # Lower MIC is better => maximize -MIC.
    return float(-mic_value)


def _normalized_levenshtein(a: str, b: str) -> float:
    denom = max(len(a), len(b))
    if denom == 0:
        return 0.0
    return float(levenshtein_distance(a, b) / denom)


def _diversity_to_selected(
    seq: str,
    selected_sequences: list[str],
    *,
    max_refs: int = 256,
    sample_refs: int | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Average normalized Levenshtein distance to already-selected sequences.

    Higher => more diverse vs the current selected set.
    """
    if not selected_sequences:
        return 0.0

    refs = selected_sequences[-int(max_refs) :] if max_refs > 0 else selected_sequences
    if sample_refs is not None and sample_refs > 0 and len(refs) > sample_refs:
        if rng is None:
            refs = refs[:sample_refs]
        else:
            idx = rng.choice(len(refs), size=int(sample_refs), replace=False)
            refs = [refs[int(i)] for i in idx]

    # Skip exact matches (should be rare due to dedupe, but safe)
    vals = [_normalized_levenshtein(seq, r) for r in refs if r and r != seq]
    if not vals:
        return 0.0
    return float(np.mean(vals))


class _OnlineZScore:
    """Numerically stable running mean/std for z-scoring.

    Uses Welford's algorithm. If variance is not available yet, returns 0.0 z.
    """

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, x: float) -> None:
        x = float(x)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def std(self) -> float:
        if self.n < 2:
            return 0.0
        var = self.m2 / (self.n - 1)
        return float(np.sqrt(max(var, 0.0)))

    def z(self, x: float, eps: float = 1e-8) -> float:
        s = self.std()
        if s <= eps:
            return 0.0
        return float((float(x) - self.mean) / s)


def oracle_fn_combined(
    input_idx: torch.Tensor,
    tokenizer: SMILESTokenizer,
    target_transforms: list[ZScoreScaler],
    model: torch.nn.Module,
    device: torch.device,
    max_seq_len: int,
    *,
    selected_sequences: list[str],
    mic_stats: _OnlineZScore,
    fitness_stats: _OnlineZScore,
    diversity_stats: _OnlineZScore,
    diversity_max_refs: int = 256,
    diversity_sample_refs: int | None = None,
    rng: np.random.Generator | None = None,
) -> float:
    """Combined oracle for Gumbeldore.

    We maximize:
        score = w_mic * (-MIC) + w_fitness * fitness(seq) + w_diversity * diversity(seq, selected)
    """
    seq = tokenizer.decode(input_idx.detach().cpu(), skip_special_tokens=True)
    seq = seq.strip()
    if not seq:
        return -1e9

    # MIC term (same code path as oracle_fn)
    tok = tokenizer([seq])
    encoded = tok["input_ids"][0]
    masks = tok["attention_mask"][0]

    pred_task_id = tokenizer.task_token_ids["prediction"]
    row_ids = [pred_task_id] + encoded
    row_mask = [1] + masks

    row_ids = row_ids[:max_seq_len]
    row_mask = row_mask[:max_seq_len]

    pad_id = tokenizer.pad_token_id
    pad_to = ((max_seq_len + 31) // 32) * 32
    row_ids = row_ids + [pad_id] * (pad_to - len(row_ids))
    row_mask = row_mask + [0] * (pad_to - len(row_mask))

    ids = torch.tensor([row_ids], dtype=torch.long, device=device)
    attn = torch.tensor([row_mask], dtype=torch.long, device=device)

    with torch.inference_mode():
        pred_z = model.predict(input_ids=ids, attention_mask=attn).detach().cpu().numpy()

    mic = pred_z
    for target_transform in target_transforms:
        mic = target_transform.inverse_transform(mic)
    mic_value = float(np.asarray(mic, dtype=np.float32).reshape(-1)[0])

    # Compute raw auxiliary metrics
    mic_neg = float(-mic_value)  # higher is better
    fit = float(compute_fitness(seq))
    div = _diversity_to_selected(
        seq,
        selected_sequences,
        max_refs=diversity_max_refs,
        sample_refs=diversity_sample_refs,
        rng=rng,
    )

    # Update running stats then z-score.
    mic_stats.update(mic_neg)
    fitness_stats.update(fit)
    diversity_stats.update(div)

    z_mic = mic_stats.z(mic_neg)
    z_fit = fitness_stats.z(fit)
    z_div = diversity_stats.z(div)

    return float((z_mic + z_fit + z_div) / 3.0)


def sample_solutions(
    tokenizer: SMILESTokenizer,
    model: torch.nn.Module,
    advantage_fn: Callable,
    oracle_fn: Callable,
    device: torch.device,
    num_samples: int,
    max_sequence_length: int,
    best_k: int,
    temperature: float,
    top_k: int | None,
    beam_width: int,
    num_rounds: int,
    advantage_constant: float,
    normalize_advantage_value: bool,
    min_nucleus_top_p: float,
    target_transforms: list[ZScoreScaler],
    rng: np.random.Generator,
    *,
    oracle_mode: str = "mic",
    diversity_max_refs: int = 256,
    diversity_sample_refs: int | None = 128,
) -> tuple[Sequence[str], Sequence[float]]:
    """Samples new solutions from the model and returns tuples of (SMILES, ranking_score)."""
    prefix_input_ids = torch.tensor([tokenizer.task_token_ids["lm"], tokenizer.bos_token_id]).unsqueeze(0).to(device)

    sampled_solutions: list[str] = []
    sampled_scores: list[float] = []

    mic_stats = _OnlineZScore()
    fitness_stats = _OnlineZScore()
    diversity_stats = _OnlineZScore()

    if oracle_mode not in {"mic", "combined"}:
        raise ValueError(f"oracle_mode must be 'mic' or 'combined', got {oracle_mode!r}")

    if oracle_mode == "mic":
        oracle = partial(
            oracle_fn,
            tokenizer=tokenizer,
            target_transforms=target_transforms,
            model=model,
            device=device,
            max_seq_len=max_sequence_length,
        )
    else:
        oracle = partial(
            oracle_fn_combined,
            tokenizer=tokenizer,
            target_transforms=target_transforms,
            model=model,
            device=device,
            max_seq_len=max_sequence_length,
            selected_sequences=sampled_solutions,
            mic_stats=mic_stats,
            fitness_stats=fitness_stats,
            diversity_stats=diversity_stats,
            diversity_max_refs=diversity_max_refs,
            diversity_sample_refs=diversity_sample_refs,
            rng=rng,
        )

    with tqdm(total=num_samples, desc="Sampling new solutions") as pbar:
        while True:
            if len(sampled_solutions) >= num_samples:
                return sampled_solutions[:num_samples], sampled_scores[:num_samples]

            samples = model.generate(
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
            sequences = tokenizer.batch_decode(samples, skip_special_tokens=True)
            valid_sequences = [seq for seq in sequences if seq.strip()]
            if len(valid_sequences) == 0:
                continue
            # Dedupe to avoid wasting prediction budget on exact duplicates.
            valid_sequences = list(dict.fromkeys(valid_sequences))

            # TODO: add diversity filtering

            predictions = calculate_model_predictions(
                valid_sequences,
                tokenizer,
                model,
                device,
                target_transforms=target_transforms,
            )  # MIC predictions in original units (after inverse transforms)
            mic_preds = predictions[:, 0].reshape(-1)

            # Select the best-K peptides from this generation call.
            k = int(best_k)
            if k <= 0:
                raise ValueError(f"best_k must be >= 1, got {best_k}")
            k = min(k, len(valid_sequences))
            if oracle_mode == "mic":
                # lowest MIC
                best_indices = np.argsort(mic_preds)[:k]
            else:
                # combined: z-score each metric within this candidate batch and average
                mic_neg = (-mic_preds).astype(np.float32)
                fitness_vals = np.array([compute_fitness(s) for s in valid_sequences], dtype=np.float32)
                div_vals = np.array(
                    [
                        _diversity_to_selected(
                            s,
                            sampled_solutions,
                            max_refs=diversity_max_refs,
                            sample_refs=diversity_sample_refs,
                            rng=rng,
                        )
                        for s in valid_sequences
                    ],
                    dtype=np.float32,
                )

                def zscore(v: np.ndarray) -> np.ndarray:
                    mu = float(np.mean(v))
                    sd = float(np.std(v))
                    if sd <= 1e-8:
                        return np.zeros_like(v, dtype=np.float32)
                    return (v - mu) / sd

                scores = (zscore(mic_neg) + zscore(fitness_vals) + zscore(div_vals)) / 3.0
                best_indices = np.argsort(-scores)[:k]

            added = 0
            for idx in best_indices:
                seq = valid_sequences[int(idx)]
                mic = float(mic_preds[int(idx)])
                if seq in sampled_solutions:
                    continue
                sampled_solutions.append(seq)
                sampled_scores.append(mic)
                added += 1
                if len(sampled_solutions) >= num_samples:
                    break
            if added == 0:
                continue
            pbar.update(added)
