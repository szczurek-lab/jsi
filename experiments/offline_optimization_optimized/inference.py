"""Inference helpers with the per-call overheads removed.

These compute exactly what the corresponding helpers in
:mod:`experiments.offline_optimization.helpers` compute. Only the mechanics of
getting there differ:

- ``num_workers=0``. The reference helpers spawn a four-process worker pool per
  call to tokenise a few hundred short strings; the pool costs more than the
  work it does, and these helpers are called once per SBS round.
- Padding to the batch maximum instead of a fixed 128. The fixed length is a
  ``torch.compile`` accommodation (see ``BaseCollatorWithPadding._apply_padding``)
  and ``compile`` is disabled in these runs, while ZINC SMILES are ~50 tokens.
- Larger inference batches, so a round of 128 candidates is one forward pass
  rather than two.

Padding length does not change the results. The prediction path runs
bidirectional attention with the padding mask applied as a key-padding mask
(``hyformer/layers/attention.py:50``) and pools position 0, so masked positions
cannot reach it; the LM path is causal, so trailing padding cannot reach earlier
positions. Batch composition does change floating-point reduction order, so
values agree to float32 associativity rather than bit-exactly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from rdkit import Chem, RDLogger

from experiments.offline_optimization.helpers import _log_probs_from_logits
from joint_improvement.hyformer import Hyformer
from joint_improvement.tokenizers import SMILESTokenizer
from joint_improvement.utils import (
    LMCollator,
    PredictionCollator,
    SequenceDataLoader,
    SequenceDataset,
)
from joint_improvement.utils.data.target_transforms import ZScoreScaler

# The reference validity predicates suppress RDKit's parse warnings on import; this
# module replaces them as the only caller, so it has to do the same.
RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]

# Matches the multiple used by ``BaseCollatorWithPadding._apply_padding``.
_PAD_MULTIPLE = 32

# One inference batch comfortably holds a full SBS round (beam_width=128).
DEFAULT_BATCH_SIZE = 512


class _BatchMaxPaddingMixin:
    """Pad to the batch maximum (rounded up to ``_PAD_MULTIPLE``), not ``max_length``."""

    def _apply_padding(
        self,
        input_ids: list[list[int]],
        attention_mask: list[list[int]],
    ) -> tuple[list[list[int]], list[list[int]]]:
        pad_token_id = self.tokenizer.pad_token_id
        longest = max(len(seq) for seq in input_ids)
        pad_to_length = ((longest + _PAD_MULTIPLE - 1) // _PAD_MULTIPLE) * _PAD_MULTIPLE

        input_ids = [seq + [pad_token_id] * (pad_to_length - len(seq)) for seq in input_ids]
        attention_mask = [mask + [0] * (pad_to_length - len(mask)) for mask in attention_mask]
        return input_ids, attention_mask


class BatchMaxPredictionCollator(_BatchMaxPaddingMixin, PredictionCollator):
    """``PredictionCollator`` padding to the batch maximum."""


class BatchMaxLMCollator(_BatchMaxPaddingMixin, LMCollator):
    """``LMCollator`` padding to the batch maximum."""


def is_valid_and_radical_free(smiles: str) -> bool:
    """Single-parse equivalent of ``calculate_validity(s) and not has_radicals(s)``.

    The reference test parses every SMILES twice, once per predicate. The
    truth table is unchanged: an unparseable, empty or atomless molecule is
    rejected, as is one carrying radical electrons.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if not smiles or mol is None or mol.GetNumAtoms() == 0:
            return False
        return not any(atom.GetNumRadicalElectrons() > 0 for atom in mol.GetAtoms())
    except Exception:  # noqa: BLE001 - mirrors the bare handlers in the reference predicates
        return False


@torch.no_grad()
def calculate_model_predictions(
    solutions: Sequence[str],
    tokenizer: SMILESTokenizer,
    model: Hyformer,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    target_transforms: list[ZScoreScaler] | None = None,
) -> torch.Tensor:
    """Calculates the model predictions for the given solutions."""
    dataset = SequenceDataset(sequences=list(solutions))
    dataloader = SequenceDataLoader(
        dataset=dataset,
        collator=BatchMaxPredictionCollator(tokenizer=tokenizer),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    was_training = model.training
    model.eval()

    logits_chunks: list[torch.Tensor] = []
    for batch in dataloader:
        batch_device = batch.to(device)
        outputs = model(
            input_ids=batch_device.input_ids,
            attention_mask=batch_device.attention_mask,
            task=batch_device.task,
        )
        logits_chunks.append(outputs.logits.detach().cpu().float())

    if was_training:
        model.train()

    predicted = torch.cat(logits_chunks, dim=0)
    if target_transforms is not None:
        for target_transform in target_transforms:
            predicted = target_transform.inverse_transform(predicted)

    return predicted


@torch.no_grad()
def calculate_model_log_probs(
    solutions: Sequence[str],
    tokenizer: SMILESTokenizer,
    model: Hyformer,
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """Compute per-sequence log-probabilities under the model's LM head.

    Returns
    -------
    np.ndarray
        Shape (n,) — sum of log p(x_t | x_{<t}) over non-padding tokens.
    """
    dataset = SequenceDataset(sequences=list(solutions))
    dataloader = SequenceDataLoader(
        dataset=dataset,
        collator=BatchMaxLMCollator(tokenizer=tokenizer),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    was_training = model.training
    model.eval()

    logit_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    for batch in dataloader:
        batch_device = batch.to(device)
        outputs = model(
            input_ids=batch_device.input_ids,
            attention_mask=batch_device.attention_mask,
            task=batch_device.task,
        )
        logit_batches.append(outputs.logits.detach().cpu().float())
        label_batches.append(batch_device.labels.detach().cpu())

    if was_training:
        model.train()

    # Batches may now have different padded widths, so concatenate per batch.
    return np.concatenate(
        [_log_probs_from_logits(logits, labels) for logits, labels in zip(logit_batches, label_batches)]
    )
