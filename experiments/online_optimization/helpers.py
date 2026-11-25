from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from loguru import logger

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdMolDescriptors

    _RDKIT_AVAILABLE = True
except ImportError:
    _RDKIT_AVAILABLE = False
    Chem = None
    DataStructs = None
    rdMolDescriptors = None

from jsi.utils.chemistry.docking import DOCKING_THRESHOLDS

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from experiments.online_optimization.oracle import ZScoreStats


QED_HIT_MIN = 0.5
SA_HIT_MAX = 5.0
# A hit is "novel" if its max Tanimoto similarity to the training set is at most this value.
NOVELTY_MAX_SIMILARITY = 0.4


# Docking score, SA, QED and max Tanimoto similarity to the training set, as computed by the oracle.
OracleScores = tuple[float, float, float, float]


@dataclass
class OptimizationState:
    """Everything the optimization loop accumulates over a run."""

    oracle_cache: dict[str, OracleScores] = field(default_factory=dict)
    stats_holder: dict[str, ZScoreStats | None] = field(default_factory=lambda: {"stats": None})
    validity_counts: dict[str, int] = field(default_factory=lambda: {"n_decoded": 0, "n_invalid": 0})
    cumulative_molecules: list[str] = field(default_factory=list)
    cumulative_molecules_set: set[str] = field(default_factory=set)
    hit_molecules: list[str] = field(default_factory=list)
    # Hits that are also dissimilar to the training set (max_sim <= NOVELTY_MAX_SIMILARITY).
    # Reported only — training uses all hits, not just these.
    novel_hit_molecules: list[str] = field(default_factory=list)
    oracle_queries_count: int = 0
    hits_at_last_training: int = 0


def get_optimization_threshold(target: str) -> float:
    """Returns the optimization threshold for the given target."""
    return DOCKING_THRESHOLDS[target]


def save_solutions(
    smiles: Sequence[str],
    objective_values: Sequence[Sequence[float]],
    out_dir: Path | None = None,
    optimization_round: int | None = None,
) -> None:
    """Saves SMILES strings with their corresponding objective values to a JSON file.

    Parameters
    ----------
    smiles : Sequence[str]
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
    smiles_list = list(smiles)
    objective_values_list = [list(obj_vals) for obj_vals in objective_values]

    if len(smiles_list) != len(objective_values_list):
        raise ValueError(
            f"Length mismatch: {len(smiles_list)} SMILES but {len(objective_values_list)} objective values"
        )

    # Validate that each objective value has 3 or 4 components (3: docking, sa, qed; 4: adds tanimoto_similarity)
    for i, obj_vals in enumerate(objective_values_list):
        if len(obj_vals) not in (3, 4):
            raise ValueError(
                f"Expected 3 or 4 objective values (docking_score, sa, qed[, tanimoto_similarity]) for SMILES {i}, "
                f"but got {len(obj_vals)} values"
            )

    # Create current solutions data with explicit breakdown
    current_solutions = [
        {
            "smiles": smi,
            "docking_score": float(obj_vals[0]),
            "sa": float(obj_vals[1]),
            "qed": float(obj_vals[2]),
            **({"tanimoto_similarity": float(obj_vals[3])} if len(obj_vals) >= 4 else {}),
        }
        for smi, obj_vals in zip(smiles_list, objective_values_list, strict=False)
    ]

    solutions_file = out_dir / "solutions.json"
    if solutions_file.exists():
        with open(solutions_file) as f:
            all_solutions = json.load(f)
        if optimization_round is not None:
            all_solutions[f"round_{optimization_round}"] = current_solutions
        else:
            # If no round specified, append to existing list or update
            if isinstance(all_solutions, list):
                all_solutions.extend(current_solutions)
            else:
                all_solutions["solutions"] = current_solutions
    else:
        if optimization_round is not None:
            all_solutions = {f"round_{optimization_round}": current_solutions}
        else:
            all_solutions = current_solutions

    with open(solutions_file, "w") as f:
        json.dump(all_solutions, f, indent=2)


def randomize_smiles(smiles: str) -> str:
    """Shuffle atom numbering to generate a randomized SMILES string.

    Parameters
    ----------
    smiles : str
        Input SMILES string.

    Returns
    -------
    str
        Randomized SMILES string. Returns original if randomization fails.
    """
    if not _RDKIT_AVAILABLE:
        raise ImportError("RDKit is required for SMILES randomization.")

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        new_atom_order = list(range(mol.GetNumHeavyAtoms()))
        random.shuffle(new_atom_order)
        randomized = Chem.RenumberAtoms(mol, new_atom_order)
        return Chem.MolToSmiles(randomized, canonical=False, isomericSmiles=True)
    except Exception:
        return smiles


def randomize_smiles_batch(smiles_batch: Iterable[str], existing: set[str] | None = None) -> list[str]:
    """Randomize a batch of SMILES strings, filtering out duplicates.

    Parameters
    ----------
    smiles_batch : Iterable[str]
        Batch of SMILES strings to randomize.
    existing : Optional[Set[str]], optional
        Set of existing SMILES to avoid duplicates. If None, creates a new set.

    Returns
    -------
    list[str]
        List of randomized SMILES strings (duplicates filtered out).
    """
    if existing is None:
        existing = set()
    randomized: list[str] = []
    for original in smiles_batch:
        augmented = randomize_smiles(original)
        if augmented in existing:
            continue
        existing.add(augmented)
        randomized.append(augmented)
    return randomized


def load_training_dataset_fingerprints(train_dataset_path: Path) -> list:
    """Load the training set and precompute Morgan fingerprints for novelty scoring."""
    train_data = np.load(train_dataset_path)
    train_smiles = train_data["sequence"].tolist()

    logger.info(f"Computing fingerprints for {len(train_smiles):,} training molecules (used to identify novel hits)")
    train_fingerprints = []
    for smi in train_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            train_fingerprints.append(fp)

    if len(train_fingerprints) < len(train_smiles):
        logger.warning(f"Skipped {len(train_smiles) - len(train_fingerprints)} unparsable training molecules")
    return train_fingerprints


def max_tanimoto_similarity_to_training(query_smiles: str, train_fingerprints: list) -> float:
    """Return the highest Tanimoto similarity between a molecule and the training set."""
    mol = Chem.MolFromSmiles(query_smiles)
    if mol is None or len(train_fingerprints) == 0:
        return 0.0
    query_fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    similarities = DataStructs.BulkTanimotoSimilarity(query_fp, train_fingerprints)
    return float(np.max(similarities))


def register_samples(
    sampled_solutions: list[str],
    state: OptimizationState,
    docking_threshold: float,
    cache_before_sampling: set[str],
) -> None:
    """Add the newly sampled molecules to the run state: results, hits, novel hits and the oracle-query count."""
    for smi in sampled_solutions:
        mol = Chem.MolFromSmiles(smi)
        canonical = Chem.MolToSmiles(mol) if mol is not None else None
        if canonical is None:
            continue
        if canonical not in state.oracle_cache:
            continue
        if canonical not in state.cumulative_molecules_set:
            state.cumulative_molecules_set.add(canonical)
            state.cumulative_molecules.append(canonical)

            docking, sa, qed, max_sim = state.oracle_cache[canonical]
            is_hit = docking < docking_threshold and qed > QED_HIT_MIN and sa < SA_HIT_MAX
            if is_hit and canonical not in state.hit_molecules:
                state.hit_molecules.append(canonical)
                if max_sim <= NOVELTY_MAX_SIMILARITY and canonical not in state.novel_hit_molecules:
                    state.novel_hit_molecules.append(canonical)

            if canonical not in cache_before_sampling:
                state.oracle_queries_count += 1


def trim_to_budget(state: OptimizationState, budget: int) -> None:
    """Keep only the first ``budget`` molecules, because the last iteration can overshoot the budget."""
    if len(state.cumulative_molecules) > budget:
        logger.info(
            f"Last iteration exceeded the budget ({len(state.cumulative_molecules)} molecules); "
            f"keeping the first {budget}"
        )
        state.cumulative_molecules = state.cumulative_molecules[:budget]
        state.cumulative_molecules_set = set(state.cumulative_molecules)
        state.hit_molecules = [smi for smi in state.hit_molecules if smi in state.cumulative_molecules_set]
        state.novel_hit_molecules = [smi for smi in state.novel_hit_molecules if smi in state.cumulative_molecules_set]


def save_outputs(state: OptimizationState, output_dir: Path) -> float:
    """Write the validity statistics and the solutions. Returns the share of decoded molecules that were invalid."""
    n_decoded = state.validity_counts["n_decoded"]
    n_invalid = state.validity_counts["n_invalid"]
    invalid_rate = n_invalid / n_decoded if n_decoded else float("nan")
    with open(output_dir / "generation_validity_stats.json", "w") as f:
        json.dump(
            {
                "invalid_rate": invalid_rate,
                "n_hits": len(state.hit_molecules),
                "n_novel_hits": len(state.novel_hit_molecules),
            },
            f,
            indent=2,
        )

    solutions = state.cumulative_molecules
    objective_values = [
        [
            state.oracle_cache.get(smi, (0.0, 10.0, 0.0, 0.0))[0],  # docking
            state.oracle_cache.get(smi, (0.0, 10.0, 0.0, 0.0))[1],  # sa
            state.oracle_cache.get(smi, (0.0, 10.0, 0.0, 0.0))[2],  # qed
            state.oracle_cache.get(smi, (0.0, 10.0, 0.0, 0.0))[3],  # tanimoto similarity
        ]
        for smi in solutions
    ]
    save_solutions(solutions, objective_values, out_dir=output_dir)
    return invalid_rate


def start_memory_tracking(device: str) -> bool:
    """Reset the CUDA peak-memory counters. Returns False, and tracks nothing, when not running on CUDA."""
    measure_memory = "cuda" in device.lower() and torch.cuda.is_available()
    if measure_memory:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    return measure_memory


def save_peak_memory_stats(output_dir: Path) -> tuple[float, str]:
    """Write the peak CUDA memory of this run to ``peak_memory_stats.json``.

    Returns the peak allocated memory in GB and the GPU name.
    """
    torch.cuda.synchronize()
    peak_allocated_gb = torch.cuda.max_memory_allocated() / 1e9
    peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
    gpu_name = torch.cuda.get_device_name(0)
    with open(output_dir / "peak_memory_stats.json", "w") as f:
        json.dump(
            {
                "peak_allocated_gb": peak_allocated_gb,
                "peak_reserved_gb": peak_reserved_gb,
                "gpu_name": gpu_name,
            },
            f,
            indent=2,
        )
    return peak_allocated_gb, gpu_name
