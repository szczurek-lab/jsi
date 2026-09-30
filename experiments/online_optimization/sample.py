from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from loguru import logger

from joint_improvement.utils.chemistry import calculate_validity, has_radicals

if TYPE_CHECKING:
    from joint_improvement.tokenizers.smiles import SMILESTokenizer


def smiles_encodable_for_training(tokenizer: "SMILESTokenizer", smiles: str) -> bool:
    """Return True if SMILES can be encoded without OOV when unk_token is unset.

    Rare bracket atoms (e.g. [SH]) may be missing from the ZINC vocab; those must be
    dropped before oracle bookkeeping / LM finetuning to avoid DataLoader KeyError.
    """
    if tokenizer.unk_token_id is not None:
        return True
    try:
        tokenizer.encode(smiles, add_special_tokens=False)
        return True
    except KeyError:
        return False


def sample_new_solutions(
    tokenizer: "SMILESTokenizer",
    model: torch.nn.Module,
    advantage_fn: Callable,
    oracle: Callable,
    device: torch.device,
    num_samples: int,  # Not used in single-run mode, kept for compatibility
    max_sequence_length: int,
    temperature: float,
    top_k: int | None,
    beam_width: int,
    num_rounds: int,
    advantage_constant: float,
    normalize_advantage_value: bool,
    min_nucleus_top_p: float,
    rng: np.random.Generator | None = None,
) -> tuple[Sequence[str], Sequence[float], Sequence[str]]:
    """Samples new solutions from the model using a SINGLE Gumbeldore run (like reference script).

    Runs Gumbeldore once with beam_width and num_rounds, collects ALL unique valid molecules
    from all rounds, then returns them. This matches the reference script's behavior where
    each iteration runs Gumbeldore once, processes all molecules, fine-tunes, then moves to next iteration.

    Returns
    -------
    - sampled_solutions: All unique valid molecules from this single Gumbeldore run
    - sampled_scores: Oracle scores for all sampled solutions
    - all_valid_smiles: Same as sampled_solutions (all unique valid molecules from this run)
    """
    prefix_input_ids = torch.tensor([tokenizer.task_token_ids["lm"], tokenizer.bos_token_id]).unsqueeze(0).to(device)

    logger.info(f"Running Gumbeldore once: beam_width={beam_width}, num_rounds={num_rounds}")
    logger.info(
        f"Expected samples: up to {beam_width * num_rounds} (beam_width * num_rounds), "
        "but may be less due to duplicates/invalid"
    )

    # Run Gumbeldore ONCE (not in a loop)
    samples = model.generate(
        prefix_input_ids=prefix_input_ids,
        max_sequence_length=max_sequence_length,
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

    # Collect ALL samples from this run (not just last round)
    # The model.generate() returns sequences from all rounds
    logger.debug(f"Generated {len(samples)} total samples from Gumbeldore run")
    smiles = tokenizer.batch_decode(samples, skip_special_tokens=True)
    logger.debug(f"Decoded {len(smiles)} SMILES strings")

    # Filter to valid molecules fully encodable by the tokenizer (no OOV regex tokens)
    chem_ok = [
        smile
        for smile in smiles
        if calculate_validity(smile) and not has_radicals(smile) and len(smile) >= 10  # Minimum length filter
    ]
    valid_smiles = [s for s in chem_ok if smiles_encodable_for_training(tokenizer, s)]
    if len(chem_ok) > len(valid_smiles):
        logger.info(
            f"Skipped {len(chem_ok) - len(valid_smiles)} chem-valid molecules with "
            f"tokenizer OOV tokens (e.g. rare [X] atoms)"
        )

    logger.info(f"Found {len(valid_smiles)} valid molecules (out of {len(smiles)} decoded)")

    # Get unique valid molecules and their oracle scores
    # Oracle was already called during Gumbeldore, but we need to get scores for tracking
    sampled_solutions: list[str] = []
    sampled_scores: list[float] = []
    seen_smiles: set[str] = set()

    for smile in valid_smiles:
        if smile not in seen_smiles:
            seen_smiles.add(smile)
            # Encode smile and manually add task token + BOS to match format expected by oracle
            # Format: [task_token_id, bos_token_id, ...smiles_tokens...]
            encoded_smile = tokenizer.encode(smile, add_special_tokens=False)
            input_ids = [tokenizer.task_token_ids["lm"], tokenizer.bos_token_id] + encoded_smile
            input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device)
            score = oracle(input_tensor)  # Oracle should use cache if available
            sampled_solutions.append(smile)
            sampled_scores.append(score)

    logger.info(f"Collected {len(sampled_solutions)} unique valid molecules from this Gumbeldore run")

    # Return all unique valid molecules from this single run
    all_valid_smiles_tracked = list(sampled_solutions)  # Same as sampled_solutions in single-run mode
    return sampled_solutions, sampled_scores, all_valid_smiles_tracked
