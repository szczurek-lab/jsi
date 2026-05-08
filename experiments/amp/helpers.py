import gc
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch

from joint_improvement.hyformer import Hyformer
from joint_improvement.tokenizers import SMILESTokenizer
from joint_improvement.utils import (
    LMCollator,
    PredictionCollator,
    SequenceDataLoader,
    SequenceDataset,
)
from joint_improvement.utils.data.target_transforms import ZScoreScaler
from joint_improvement.utils.memory import free_gpu_memory


def save_solutions(
    peptides: Sequence[str],
    objective_values: Sequence[Sequence[float]],
    out_dir: Path | None = None,
    optimization_round: int | None = None,
) -> None:
    """Saves peptides with their corresponding objective values to a JSON file.

    Parameters
    ----------
    peptides : Sequence[str]
        List of SMILES strings.
    objective_values : Sequence[Sequence[float]]
        List of objective value arrays, where each array contains [docking_score, sa, qed].
    out_dir : Path | None, optional
        Output directory to save the solutions file. If None, no file is saved.
    optimization_round : int | None, optional
        Optimization round number. If provided, solutions are stored per round.
    """
    if out_dir is None:
        return

    # Convert to lists and ensure they're the same length
    peptides_list = list(peptides)
    objective_values_list = [list(obj_vals) for obj_vals in objective_values]

    if len(peptides_list) != len(objective_values_list):
        raise ValueError(
            f"Length mismatch: {len(peptides_list)} peptides but {len(objective_values_list)} objective values"
        )

    # Create current solutions data with explicit breakdown
    current_solutions = [
        {
            "peptides": peptide,
            "mic": float(obj_vals[0]),
        }
        for peptide, obj_vals in zip(peptides_list, objective_values_list, strict=True)
    ]

    with open(out_dir / "solutions.json", "w") as f:
        json.dump(current_solutions, f, indent=2)


@torch.no_grad()
def calculate_model_predictions(
    peptides: Sequence[str],
    tokenizer: SMILESTokenizer,
    model: Hyformer,
    device: torch.device,
    batch_size: int = 64,
    target_transforms: list[ZScoreScaler] | None = None,
) -> np.ndarray:
    """Calculates the model predictions for the given solutions."""
    dataset = SequenceDataset(sequences=peptides)
    dataloader = SequenceDataLoader(
        dataset=dataset,
        collator=PredictionCollator(tokenizer=tokenizer),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=False,
        drop_last=False,
    )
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

    # Convert to numpy so ZScoreScaler.inverse_transform handles vectors properly.
    predicted = torch.cat(logits_chunks, dim=0).numpy()
    if target_transforms is not None:
        for target_transform in target_transforms:
            predicted = target_transform.inverse_transform(predicted)

    return predicted


@torch.no_grad()
def calculate_model_perplexity(
    solutions: Sequence[str],
    tokenizer: SMILESTokenizer,
    model: Hyformer,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Calculates the model perplexity for the given solutions."""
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
        logits = outputs.logits.detach().cpu().float()
        labels = batch_device.labels.detach().cpu()

        logit_batches.append(logits)
        label_batches.append(labels)

    if was_training:
        model.train()

    logits = torch.cat(logit_batches, dim=0)
    labels = torch.cat(label_batches, dim=0)

    # Calculate perplexity from logits
    return _perplexity_from_logits(logits, labels)


def _perplexity_from_logits(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> np.ndarray:
    """Compute sequence-level perplexity from token logits.

    Based on the implementation from seqme (https://github.com/szczurek-lab/seqme).

    Parameters
    ----------
    logits : torch.Tensor
        Float tensor of shape (batch, seq_len, vocab_size) with unnormalized scores.
    labels : torch.Tensor
        Long tensor of shape (batch, seq_len) with token ids used as targets.
    ignore_index : int, optional
        Index to ignore in the labels. Default is -100.

    Returns
    -------
    np.ndarray
        Array of shape (batch,) with perplexity per sequence.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape (batch, seq_len, vocab_size), got {logits.shape}")
    if labels.ndim != 2:
        raise ValueError(f"labels must have shape (batch, seq_len), got {labels.shape}")
    if labels.shape[:2] != logits.shape[:2]:
        raise ValueError(f"labels and logits must share (batch, seq_len), got {labels.shape} and {logits.shape}")

    # Log-softmax over the vocabulary for numerical stability
    log_probs = torch.log_softmax(logits, dim=-1)  # (batch, seq_len, vocab)

    # Shift log_probs and labels by one for next token prediction
    log_probs = log_probs[:, :-1, :].contiguous()
    labels = labels[:, 1:].contiguous()

    ppls = torch.zeros(log_probs.shape[0])
    for idx, (log_prob, label) in enumerate(zip(log_probs, labels, strict=True)):
        ppl = 0.0
        n = 0
        for lp, lab in zip(log_prob, label, strict=True):
            if lab == ignore_index:
                continue
            n += 1
            ppl += lp[lab].item()
        if n > 0:
            ppls[idx] = ppl / n
        else:
            ppls[idx] = float("inf")  # Handle empty sequence case

    ppls = torch.exp(-ppls)

    return ppls.cpu().numpy().astype(float)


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


# Fitness function for peptides

hydrophobicity_scale = {
    "I": 0.73,
    "F": 0.61,
    "V": 0.54,
    "L": 0.53,
    "W": 0.37,
    "M": 0.26,
    "A": 0.25,
    "G": 0.16,
    "C": 0.04,
    "Y": 0.02,
    "P": -0.07,
    "T": -0.18,
    "S": -0.26,
    "H": -0.40,
    "E": -0.62,
    "N": -0.64,
    "Q": -0.69,
    "D": -0.72,
    "K": -1.1,
    "R": -1.8,
}

helix_propensity_scale = {
    "A": 0.00,
    "R": 0.21,
    "N": 0.65,
    "D": 0.69,
    "C": 0.68,
    "E": 0.40,
    "Q": 0.39,
    "G": 1.00,
    "H": 0.61,
    "I": 0.41,
    "L": 0.21,
    "K": 0.26,
    "M": 0.24,
    "F": 0.54,
    "P": 3.16,
    "S": 0.50,
    "T": 0.66,
    "V": 0.61,
    "W": 0.49,
    "Y": 0.53,
}


def compute_fitness(peptide_sequence):
    if not peptide_sequence:
        return 0.0
    angle_offset = 100 * (np.pi / 180)  # Convert 100 degrees to radians
    cos_terms = 0
    sin_terms = 0
    exp_sum = 0

    for i, residue in enumerate(peptide_sequence):
        h = hydrophobicity_scale.get(residue, 0)
        hx = helix_propensity_scale.get(residue, 0)

        cos_terms += h * np.cos(i * angle_offset)
        sin_terms += h * np.sin(i * angle_offset)
        exp_sum += np.exp(hx)

    fitness = np.sqrt(cos_terms**2 + sin_terms**2) / exp_sum
    return fitness


def compute_perplexity_peptides(
    generated_sequences,
    batch_size: int = 4,
    max_length: int | None = 256,
    use_fp16: bool = True,
    device: str | None = None,
):
    """Per-sequence perplexity under ProGen2 (external baseline).

    We implement this directly with `transformers` because the `evaluate` perplexity metric
    cannot pass `trust_remote_code=True`, which is required for `hugohrban/progen2-medium`.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model_id = "hugohrban/progen2-medium"
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"}:
        raise ValueError(f"device must be 'cpu' or 'cuda' (got {device!r})")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("device='cuda' requested but CUDA is not available")

    model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
    model.eval()
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    # Same padding logic as HF's evaluate perplexity metric
    if tokenizer.pad_token is None:
        existing_special_tokens = list(tokenizer.special_tokens_map_extended.values())
        if len(existing_special_tokens) == 0:
            raise ValueError("Tokenizer has no pad_token and no existing special tokens to reuse as padding.")
        tokenizer.add_special_tokens({"pad_token": existing_special_tokens[0]})

    # Keep alignment with input list: return NaN perplexity for empty strings.
    sequences = list(generated_sequences)
    out = [float("nan")] * len(sequences)

    nonempty_idx = [i for i, s in enumerate(sequences) if isinstance(s, str) and s]
    if len(nonempty_idx) == 0:
        return out

    bos_id = tokenizer.bos_token_id
    if bos_id is None:
        raise ValueError("Model tokenizer must define bos_token_id for perplexity computation.")

    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    # Process in mini-batches to avoid OOM.
    with torch.inference_mode():
        for start in range(0, len(nonempty_idx), int(batch_size)):
            batch_ix = nonempty_idx[start : start + int(batch_size)]
            batch_seqs = [sequences[i] for i in batch_ix]

            enc = tokenizer(
                batch_seqs,
                add_special_tokens=False,
                padding=True,
                truncation=(max_length is not None),
                max_length=max_length,
                return_tensors="pt",
                return_attention_mask=True,
            )
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)

            # Require at least 1 token so BOS can be added
            if not torch.all(attn_mask.sum(1) >= 1):
                raise ValueError("Each peptide must contain at least one token.")

            bos = torch.full((input_ids.size(0), 1), bos_id, dtype=input_ids.dtype, device=device)
            input_ids = torch.cat([bos, input_ids], dim=1)
            attn_mask = torch.cat([torch.ones_like(bos), attn_mask], dim=1)

            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.float16) if (use_fp16 and device == "cuda") else None
            )
            if autocast is None:
                logits = model(input_ids, attention_mask=attn_mask).logits
            else:
                with autocast:
                    logits = model(input_ids, attention_mask=attn_mask).logits

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_attn = attn_mask[:, 1:].contiguous()

            token_losses = loss_fct(shift_logits.transpose(1, 2), shift_labels)  # [B, T-1]
            seq_nll = (token_losses * shift_attn).sum(1) / shift_attn.sum(1)
            ppls = torch.exp(seq_nll).detach().cpu().numpy().astype(float).tolist()

            for i, ppl in zip(batch_ix, ppls, strict=True):
                out[int(i)] = float(ppl)

            # Reduce fragmentation during long runs
            if device == "cuda":
                torch.cuda.empty_cache()

    return out


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein edit distance between two strings.

    Allowed edits: insertion, deletion, substitution.
    """
    if s1 == s2:
        return 0
    if len(s1) < len(s2):
        s1, s2 = s2, s1

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        current_row = [i]
        for j, c2 in enumerate(s2, start=1):
            insertions = previous_row[j] + 1
            deletions = current_row[j - 1] + 1
            substitutions = previous_row[j - 1] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def peptide_diversity_levenshtein(strings: Iterable[str]) -> float:
    """Compute normalized Levenshtein diversity.

    Computes diversity using Eq. 6 style averaging, replacing Soergel with
    **normalized** Levenshtein distance.

    Important:
    - Duplicates are removed first, matching the use of N_u in Eq. 6.
    - Input can be peptide sequences or any strings.
    - Normalization makes the distance roughly comparable across different lengths:
      lev_norm(s1,s2) = lev(s1,s2) / max(len(s1), len(s2)).

    Returns
    -------
        float: Eq.6-style average pairwise normalized Levenshtein diversity (higher = more diverse)
    """
    unique_strings: list[str] = list(dict.fromkeys(s for s in strings if s))
    n_u = len(unique_strings)

    if n_u < 2:
        return 0.0

    pairwise_sum = 0.0
    for i in range(n_u - 1):
        for j in range(i + 1, n_u):
            s1 = unique_strings[i]
            s2 = unique_strings[j]
            denom = max(len(s1), len(s2))
            if denom == 0:
                continue
            pairwise_sum += levenshtein_distance(s1, s2) / denom

    return (2.0 / (n_u**2)) * pairwise_sum
