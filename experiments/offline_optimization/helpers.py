import gc
from collections.abc import Sequence
from pathlib import Path

import torch
import numpy as np
from loguru import logger

from experiments.helpers import load_dataset
from joint_improvement.tokenizers import SMILESTokenizer
from joint_improvement.hyformer import Hyformer
from joint_improvement.utils import (
    SequenceDataset,
    SequenceDataLoader,
    PredictionCollator,
    LMCollator,
)
from joint_improvement.utils.data.target_transforms import ZScoreScaler
from joint_improvement.utils.memory import free_gpu_memory


def filter_flat_generation_dict(d: dict, indices: Sequence[int]) -> dict:
    """Keep only ``indices`` entries from each parallel list value in ``d``."""
    out = dict(d)
    for k, v in d.items():
        if isinstance(v, list):
            out[k] = [v[i] for i in indices]
    return out


def manual_docking_target_transform(target: np.ndarray) -> np.ndarray:
    assert (
        target.ndim == 2
    ), f"Expected 2D array, but got {target.ndim}D array with shape {target.shape}"
    assert (
        target.shape[1] == 3
    ), f"Expected second dimension to be 3, but got shape {target.shape}"

    result = np.array(
        [
            -target[:, 0] / 20,  # docking score
            (10 - target[:, 1]) / 9,  # sa
            target[:, 2],  # qed
        ],
        dtype=target.dtype,
    ).T

    return result


def load_docking_datasets(
    offline_dataset_config_path: Path,
    pretrain_dataset_config_path: Path | None = None,
    test_dataset_config_path: Path | None = None,
    config_dump_dir: Path | None = None,
) -> dict[str, SequenceDataset | None]:
    """Load a single docking dataset from configuration file and apply the docking target transform."""
    # load datasets
    datasets = {
        "offline": load_dataset(offline_dataset_config_path, config_dump_dir),
        "pretrain": (
            load_dataset(pretrain_dataset_config_path, None)
            if pretrain_dataset_config_path is not None
            else None
        ),
        "test": (
            load_dataset(test_dataset_config_path, None)
            if test_dataset_config_path is not None
            else None
        ),
    }

    # remove SMILES with invalid docking scores (target[0] > 0)
    for dataset in datasets.values():
        if dataset is None or dataset.targets is None:
            continue
        targets_array = np.array(dataset.targets)
        # Create mask for valid entries (docking score <= 0)
        valid_mask = targets_array[:, 0] < 0
        # Filter sequences and targets
        filtered_sequences = [
            seq for seq, valid in zip(dataset.sequences, valid_mask) if valid
        ]
        # Keep as an ndarray: SequenceDataset stores _targets as one, and append()
        # requires it (self._targets.ndim).
        filtered_targets = targets_array[valid_mask]
        # Create new dataset with filtered data
        dataset._sequences = filtered_sequences
        dataset._targets = filtered_targets
        logger.info(
            f"Filtered dataset: removed {np.sum(~valid_mask)} entries with invalid docking scores, "
            f"{len(filtered_sequences)} entries remaining"
        )

    # get mean, std of all targets from train data
    mean = np.mean(datasets["offline"].targets, axis=0)
    std = np.std(datasets["offline"].targets, axis=0)
    logger.info(f"Inferred offline dataset mean: {mean}, std: {std}")

    # Use ZScoreScaler directly
    datasets["offline"].target_transforms = [ZScoreScaler(mean, std)]
    if datasets["test"] is not None:
        datasets["test"].target_transforms = [ZScoreScaler(mean, std)]
    return datasets


@torch.no_grad()
def calculate_model_predictions(
    solutions: Sequence[str],
    tokenizer: SMILESTokenizer,
    model: Hyformer,
    device: torch.device,
    batch_size: int = 64,
    target_transforms: list[ZScoreScaler] | None = None,
) -> np.ndarray:
    """Calculates the model predictions for the given solutions."""
    dataset = SequenceDataset(sequences=solutions)
    dataloader = SequenceDataLoader(
        dataset=dataset,
        collator=PredictionCollator(tokenizer=tokenizer),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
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
        logits = outputs.logits.detach().cpu().float()
        logits_chunks.append(logits)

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
    batch_size: int = 64,
) -> np.ndarray:
    """Compute per-sequence log-probabilities under the model's LM head.

    Returns
    -------
    np.ndarray
        Shape (n,) — sum of log p(x_t | x_{<t}) over non-padding tokens.
    """
    dataset = SequenceDataset(sequences=solutions)
    dataloader = SequenceDataLoader(
        dataset=dataset,
        collator=LMCollator(tokenizer=tokenizer),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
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

    logits = torch.cat(logit_batches, dim=0)
    labels = torch.cat(label_batches, dim=0)
    return _log_probs_from_logits(logits, labels)


def _log_probs_from_logits(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> np.ndarray:
    """Compute sequence-level sum of token log-probs.

    Parameters
    ----------
    logits : torch.Tensor
        Shape (batch, seq_len, vocab_size).
    labels : torch.Tensor
        Shape (batch, seq_len).
    ignore_index : int
        Token id to exclude (padding).

    Returns
    -------
    np.ndarray
        Shape (batch,) — sum of log p(x_t | x_{<t}) over non-padding tokens.
    """
    log_probs = torch.log_softmax(logits, dim=-1)          # (batch, seq_len, vocab)
    log_probs = log_probs[:, :-1, :].contiguous()          # shift for next-token prediction
    labels = labels[:, 1:].contiguous()

    token_lp = log_probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # (batch, seq_len-1)
    mask = labels != ignore_index
    seq_lp = (token_lp * mask.float()).sum(dim=-1)         # (batch,)
    return seq_lp.cpu().numpy().astype(float)


def free_memory(trainer: object):
    free_gpu_memory(
        model=None,  # Keep model on GPU (not needed for docking, but keep in case)
        trainer=trainer,
        move_model_to_cpu=False,  # Set to True if you want to free even more memory
        clear_optimizer=True,  # This frees the most memory (~2x model size for Adam)
        clear_cache=True,
    )

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        

def calculate_log_chi_square_per_sample(log_prob: np.ndarray, log_prob_ref: np.ndarray) -> np.ndarray:
    """Per-sample log chi-square: log((P(x_i)/Q(x_i) - 1)^2).

    Suitable for selection via argmin — lower means more on-distribution under P
    relative to Q. When P(x) ≈ Q(x) the value goes to -inf (chi-square → 0).

    Parameters
    ----------
    log_prob : np.ndarray
        Shape (n,) — log Q(x) for each sample.
    log_prob_ref : np.ndarray
        Shape (n,) — log P(x) for each sample.

    Returns
    -------
    np.ndarray
        Shape (n,).
    """
    log_ratio = log_prob_ref - log_prob  # log(P(x)/Q(x))
    return 2.0 * np.log(np.abs(np.expm1(log_ratio)))
        