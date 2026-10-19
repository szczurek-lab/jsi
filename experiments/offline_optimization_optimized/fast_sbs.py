"""Incremental SBS with the per-leaf and per-token overheads removed.

The search is unchanged: same trie, same stochastic beam search, same Gumbeldore
log-probability updates, same advantage schedule, all ``num_rounds`` rounds
sampled. Two things differ, neither of which alters what is computed.

1. Leaf rewards are evaluated in one padded batch per round.
   ``IncrementalSBS.compute_expected_outcome`` evaluates every leaf in the beam;
   the reference does so one molecule at a time, which is 128 single-sample
   forward passes per round. The reward is the same function
   (``reward_call`` on the prediction head applied to the raw SBS state, which
   begins with the ``lm`` task token) — only the batching differs. Padding is
   safe because the prediction path masks padded keys and pools position 0.

2. Search states stay on the CPU. The reference builds every child state with a
   GPU ``torch.cat`` and a one-element GPU tensor allocation — on the order of
   60k of them per ``generate`` call — purely to append token ids. Token ids
   only need to reach the GPU when a forward pass consumes them.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import joint_improvement.generators.utils.gumbeldore.stochastic_beam_search as sbs
from experiments.offline_optimization.reward import reward_call
from joint_improvement.generators.utils.gumbeldore.incremental_sbs import IncrementalSBS

if TYPE_CHECKING:
    from collections.abc import Callable

    from joint_improvement.generators.utils.linear_scheduler import LinearScheduler
    from joint_improvement.hyformer import Hyformer

# One inference batch comfortably holds a full SBS round (beam_width=128).
DEFAULT_REWARD_BATCH_SIZE = 512


class BatchedLeafEvaluator:
    """Leaf reward, evaluated in batches and memoised by token sequence.

    Returns the same value as ``experiments.offline_optimization.reward.reward_fn``
    composed with ``advantage_fn``, which is what
    ``GumbeldoreMixin._leaf_evaluation_fn`` builds in the reference path.
    """

    def __init__(
        self,
        model: Hyformer,
        device: torch.device,
        pad_token_id: int,
        advantage_fn: Callable[[float], float],
        batch_size: int = DEFAULT_REWARD_BATCH_SIZE,
    ) -> None:
        self.model = model
        self.device = device
        self.pad_token_id = pad_token_id
        self.advantage_fn = advantage_fn
        self.batch_size = batch_size
        self._cache: dict[tuple[int, ...], float] = {}

    @staticmethod
    def _key(state: torch.Tensor) -> tuple[int, ...]:
        return tuple(state.tolist())

    def _pad(self, states: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        longest = max(state.size(0) for state in states)
        input_ids = torch.full((len(states), longest), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(states), longest), dtype=torch.long)
        for i, state in enumerate(states):
            length = state.size(0)
            input_ids[i, :length] = state.to("cpu")
            attention_mask[i, :length] = 1
        return input_ids, attention_mask

    def prefetch(self, states: list[torch.Tensor]) -> None:
        """Evaluate every state not already cached, in batches."""
        pending: dict[tuple[int, ...], torch.Tensor] = {}
        for state in states:
            key = self._key(state)
            if key not in self._cache:
                pending[key] = state
        if not pending:
            return

        keys = list(pending)
        for start in range(0, len(keys), self.batch_size):
            chunk_keys = keys[start : start + self.batch_size]
            input_ids, attention_mask = self._pad([pending[key] for key in chunk_keys])
            predictions = self.model.predict(
                input_ids.to(self.device),
                attention_mask=attention_mask.to(self.device),
            )
            rewards = reward_call(predictions.detach().cpu())
            for key, reward in zip(chunk_keys, rewards.tolist()):
                self._cache[key] = float(reward)

    def __call__(self, state: torch.Tensor) -> float:
        key = self._key(state)
        if key not in self._cache:
            self.prefetch([state])
        return self.advantage_fn(self._cache[key])


class BatchedIncrementalSBS(IncrementalSBS):
    """``IncrementalSBS`` that evaluates a round's leaf rewards in one batch."""

    def __init__(self, *, leaf_evaluator: BatchedLeafEvaluator, **kwargs: Any) -> None:
        super().__init__(leaf_evaluation_fn=leaf_evaluator, **kwargs)
        self.leaf_evaluator = leaf_evaluator

    def compute_expected_outcome(self, sbs_leaves: list[sbs.BeamLeaf], **kwargs: Any) -> Any:
        """Warm the reward cache in one batch, then defer to the reference implementation.

        The base implementation calls ``leaf_evaluation_fn`` once per leaf; after
        this prefetch every one of those calls is a dictionary lookup.
        """
        self.leaf_evaluator.prefetch([leaf.state[1] for leaf in sbs_leaves])
        return super().compute_expected_outcome(sbs_leaves, **kwargs)


def _child_log_probability_fn(
    states: list[torch.Tensor],
    *,
    model: Hyformer,
    device: torch.device,
    temperature: float,
    top_k: int | None,
) -> list[np.ndarray]:
    """``GumbeldoreMixin._child_log_probability_fn`` with a CPU-to-device hop.

    The reference keeps states on the device throughout; here they live on the
    CPU and the whole beam is transferred once per expansion step.
    """
    input_ids = torch.stack(states, dim=0).to(device)
    logits = model._get_model_logits(input_ids)  # noqa: SLF001 - reference wiring
    logits = model._transform_logits(logits, temperature=temperature, top_k=top_k)  # noqa: SLF001
    log_probs = model._compute_log_probs(logits)  # noqa: SLF001
    log_probs = log_probs.detach().cpu().numpy()
    return [log_probs[i].squeeze(0) for i in range(log_probs.shape[0])]


def generate(  # noqa: PLR0913 - mirrors the reference signature
    model: Hyformer,
    *,
    prefix_input_ids: torch.Tensor,
    max_sequence_length: int,
    eos_token_id: int,
    pad_token_id: int,
    device: torch.device,
    temperature: float,
    top_k: int | None,
    beam_width: int,
    num_rounds: int,
    advantage_constant: float | LinearScheduler,
    normalize_advantage_value: bool,
    min_nucleus_top_p: float,
    rng: np.random.Generator | None,
    advantage_fn: Callable[[float], float] = lambda x: x,
) -> tuple[list[torch.Tensor], dict[str, list]]:
    """``GumbeldoreMixin.generate`` wired to :class:`BatchedIncrementalSBS`.

    Parameters
    ----------
    prefix_input_ids : torch.Tensor
        Shape (1, prefix_length), on the CPU.

    Returns
    -------
    tuple[list[torch.Tensor], dict[str, list]]
        Leaf states and the per-leaf metadata returned by the reference path with
        ``return_full_info=True``.
    """
    was_training = model.training
    model.eval()

    try:
        leaf_evaluator = BatchedLeafEvaluator(
            model=model,
            device=device,
            pad_token_id=pad_token_id,
            advantage_fn=advantage_fn,
        )
        sampler = BatchedIncrementalSBS(
            initial_states=[prefix_input_ids[0]],
            child_log_probability_fn=functools.partial(
                _child_log_probability_fn,
                model=model,
                device=device,
                temperature=temperature,
                top_k=top_k,
            ),
            child_transition_fn=functools.partial(
                model._child_transition_fn,  # noqa: SLF001 - reference wiring
                max_sequence_length=max_sequence_length,
                eos_token_id=eos_token_id,
            ),
            leaf_evaluator=leaf_evaluator,
            memory_aggressive=False,
        )

        leaves_batch, round_info_batch = sampler.perform_incremental_sbs(
            beam_width=beam_width,
            num_rounds=num_rounds,
            log_prob_update_type="gumbeldore",
            advantage_constant=advantage_constant,
            min_max_normalize_advantage=normalize_advantage_value,
            expected_value_use_simple_mean=False,
            use_pure_outcomes=False,
            normalize_advantage_by_visit_count=False,
            perform_first_round_deterministic=False,
            min_nucleus_top_p=min_nucleus_top_p,
            return_round_info=True,
            rng=rng,
        )
    finally:
        if was_training:
            model.train()

    states: list[torch.Tensor] = []
    log_prob: list[float] = []
    round_idx: list[int] = []
    rank_in_round: list[int] = []
    for leaf, (r, k) in zip(leaves_batch[0], round_info_batch[0], strict=True):
        states.append(leaf.state)
        log_prob.append(float(leaf.log_probability))
        round_idx.append(int(r))
        rank_in_round.append(int(k))

    return states, {
        "log_prob": log_prob,
        "round_idx": round_idx,
        "rank_in_round": rank_in_round,
    }
