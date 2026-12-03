"""Online molecular optimization with Joint Self-Improvement (JSI)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from loguru import logger

try:
    import sympy  # noqa: F401
except (BrokenPipeError, ImportError):
    logger.warning("Failed to pre-import sympy, but continuing anyway")

# Ensure experiments package is importable
if (project_root := Path(__file__).parent.parent.parent) not in [Path(p) for p in sys.path]:
    sys.path.insert(0, str(project_root))

from experiments.helpers import (
    create_dataloader,
    load_model,
    load_tokenizer,
    load_trainer,
    str_to_bool,
)
from experiments.online_optimization.helpers import (
    NOVELTY_MAX_SIMILARITY,
    QED_HIT_MIN,
    SA_HIT_MAX,
    OptimizationState,
    get_optimization_threshold,
    load_training_dataset_fingerprints,
    randomize_smiles_batch,
    register_samples,
    save_outputs,
    save_peak_memory_stats,
    start_memory_tracking,
    trim_to_budget,
)
from experiments.online_optimization.logging_utils import configure_logging
from experiments.online_optimization.oracle import (
    create_docking_oracle_zscore,
    parse_reward_weights,
    save_reward_weights,
    update_zscore_stats,
)
from experiments.online_optimization.sample import (
    sample_new_solutions,
    smiles_encodable_for_training,
)
from jsi.utils import SequenceDataLoader, SequenceDataset, set_seed

if TYPE_CHECKING:
    from collections.abc import Callable

    from jsi.tokenizers.smiles import SMILESTokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Online molecular optimization with Joint Self-Improvement (JSI).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-ckpt", type=Path, default=None)
    parser.add_argument("--trainer-config", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--num-rounds", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--oracle-budget", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--advantage-constant", type=float, default=1.0)
    parser.add_argument("--normalize-advantage-value", type=str_to_bool, default=True)
    parser.add_argument("--min-nucleus-top-p", type=float, default=1.0)
    parser.add_argument("--finetune-augmentations", type=int, default=5)
    parser.add_argument(
        "--train-dataset-path",
        type=Path,
        required=True,
        help="Required. Training set (.npz with a 'sequence' array of SMILES) used to identify novel hits: "
        f"hits with a max Tanimoto similarity of at most {NOVELTY_MAX_SIMILARITY} to it.",
    )
    parser.add_argument(
        "--hit-threshold",
        type=int,
        default=30,
        help="Number of hit molecules required before training (default: 30)",
    )
    parser.add_argument(
        "--zscore-eps",
        type=float,
        default=1e-6,
        help="Small epsilon to avoid division by zero in z-scoring.",
    )
    parser.add_argument(
        "--reward-weights",
        type=str,
        default="1,1,1",
        help="Comma-separated (docking_weight, sa_weight, qed_weight) for the weighted-sum "
        "z-scored reward. Normalized by their sum, so e.g. '1,1,1' (default) is equivalent "
        "to equal 1/3 weights, and '0.5,0.25,0.25' emphasizes docking.",
    )
    parser.add_argument(
        "--quickvina2-gpu-binary",
        type=str,
        default=os.environ.get("QUICKVINA2_GPU_BINARY", None),
        help="Path to the QuickVina2-GPU binary used for GPU docking (default: environment variable QUICKVINA2_GPU_BINARY).",
    )
    return parser


def train_on_hit_molecules(
    model: torch.nn.Module,
    hit_molecules: list[str],
    tokenizer,
    args,
    training_round: int,
) -> None:
    n_hits_in = len(hit_molecules)
    hit_molecules = [s for s in hit_molecules if smiles_encodable_for_training(tokenizer, s)]
    n_skipped = n_hits_in - len(hit_molecules)
    if len(hit_molecules) == 0:
        logger.info("No hits with tokens in the vocabulary to fine-tune on; skipping this round")
        return

    augmented_molecules = list(hit_molecules)
    if args.finetune_augmentations > 0:
        existing_smiles = set(hit_molecules)
        for original_smi in hit_molecules:
            augmented_variants = randomize_smiles_batch(
                [original_smi] * args.finetune_augmentations,
                existing_smiles,
            )
            if augmented_variants:
                valid_augmented = []
                for aug_smi in augmented_variants:
                    try:
                        _ = tokenizer(aug_smi)
                        valid_augmented.append(aug_smi)
                        existing_smiles.add(aug_smi)
                    except (KeyError, ValueError):
                        pass
                if valid_augmented:
                    augmented_molecules.extend(valid_augmented)

    all_molecules_for_training = [
        s for s in dict.fromkeys(augmented_molecules) if smiles_encodable_for_training(tokenizer, s)
    ]
    skipped_note = (
        f"; {n_skipped} {'hit' if n_skipped == 1 else 'hits'} skipped, tokens not in vocabulary" if n_skipped else ""
    )
    logger.info(
        f"Fine-tuning round {training_round} on {len(hit_molecules)} hits "
        f"({len(all_molecules_for_training)} molecules after augmentation{skipped_note})"
    )

    train_dataset = SequenceDataset(sequences=all_molecules_for_training, targets=None)

    trainer = load_trainer(
        args.trainer_config,
        model,
        args.device,
        args.output_dir,
        config_dump_dir=args.output_dir,
    )

    train_loaders: dict[str, SequenceDataLoader] = {}
    if "lm" in trainer.config.tasks.keys():
        train_loaders["lm"] = create_dataloader(
            dataset=train_dataset,
            tokenizer=tokenizer,
            task_name="lm",
            batch_size=trainer.config.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            shuffle=True,
        )
    else:
        logger.warning("'lm' task not found in trainer config, skipping training")
        return

    trainer.train(train_loaders=train_loaders, val_loaders=None)


def log_run_header(
    args: argparse.Namespace, seed: int, docking_threshold: float, normalized_weights: tuple[float, ...]
) -> None:
    """Log the run configuration and the hit definition once, at the start."""
    w_dock, w_sa, w_qed = normalized_weights
    logger.info(
        f"Starting online optimization: target={args.target}, seed={seed}, budget={args.oracle_budget}, "
        f"reward weights (docking, sa, qed) = ({w_dock:.3f}, {w_sa:.3f}, {w_qed:.3f})"
    )
    logger.info(
        f"Setup: beam_width={args.beam_width}, num_rounds={args.num_rounds}, "
        f"advantage_constant={args.advantage_constant:g}, fine-tune after {args.hit_threshold} new hits | "
        f"hit = docking < {docking_threshold:g}, QED > {QED_HIT_MIN:g}, SA < {SA_HIT_MAX:g}; "
        f"novel = max Tanimoto <= {NOVELTY_MAX_SIMILARITY:g}"
    )


def fine_tune(
    args: argparse.Namespace,
    tokenizer: SMILESTokenizer,
    state: OptimizationState,
    training_round: int,
    seed: int,
) -> tuple[torch.nn.Module, np.random.Generator]:
    """Reload the pretrained model, fine-tune it on all hits so far and reset the random generators.

    Returns the fine-tuned model and a fresh random generator.
    """
    model = load_model(
        args.model_config,
        args.model_ckpt,
        args.device,
        config_dump_dir=args.output_dir,
    )
    train_on_hit_molecules(
        model=model,
        hit_molecules=state.hit_molecules,
        tokenizer=tokenizer,
        args=args,
        training_round=training_round,
    )

    set_seed(seed, deterministic=True)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ["HYFORMER_GLOBAL_SEED"] = str(seed)
    rng = np.random.default_rng(seed)

    state.hits_at_last_training = len(state.hit_molecules)
    return model, rng


def run_optimization_loop(
    args: argparse.Namespace,
    model: torch.nn.Module,
    tokenizer: SMILESTokenizer,
    oracle: Callable[[torch.Tensor], float],
    state: OptimizationState,
    rng: np.random.Generator,
    seed: int,
    docking_threshold: float,
) -> None:
    """Sample with Gumbeldore, score new molecules and fine-tune on new hits until the oracle budget is used up."""
    iteration = 0
    training_round = 0

    while state.oracle_queries_count < args.oracle_budget:
        iteration += 1

        model.eval()
        cache_before_sampling = set(state.oracle_cache.keys())

        sampled_solutions = sample_new_solutions(
            tokenizer=tokenizer,
            model=model,
            advantage_fn=lambda x: x,
            oracle=oracle,
            device=args.device,
            num_samples=0,
            max_sequence_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            beam_width=args.beam_width,
            num_rounds=args.num_rounds,
            advantage_constant=args.advantage_constant,
            normalize_advantage_value=args.normalize_advantage_value,
            min_nucleus_top_p=args.min_nucleus_top_p,
            rng=rng,
        )

        register_samples(sampled_solutions, state, docking_threshold, cache_before_sampling)

        logger.info(
            f"Iteration {iteration} | sampled {len(sampled_solutions)} unique valid | "
            f"oracle queries {state.oracle_queries_count}/{args.oracle_budget} | "
            f"hits {len(state.hit_molecules)} (novel {len(state.novel_hit_molecules)}) | "
            f"new hits since fine-tuning {len(state.hit_molecules) - state.hits_at_last_training}/{args.hit_threshold}"
        )

        update_zscore_stats(state, args.oracle_budget, args.zscore_eps, args.output_dir)

        # Train on hit molecules when we have N more hits since last training
        new_hits = len(state.hit_molecules) - state.hits_at_last_training
        if new_hits >= args.hit_threshold:
            training_round += 1
            model, rng = fine_tune(args, tokenizer, state, training_round, seed)


def log_final_counts(state: OptimizationState) -> None:
    """Log the number of molecules, hits and novel hits that make up the result."""
    n_molecules = len(state.cumulative_molecules)
    hit_ratio = 100 * len(state.hit_molecules) / n_molecules if n_molecules else 0.0
    logger.info(
        f"Finished: {n_molecules} molecules, {len(state.hit_molecules)} hits ({hit_ratio:.1f}%), "
        f"{len(state.novel_hit_molecules)} novel hits"
    )


def log_summary(args: argparse.Namespace, invalid_rate: float, measure_memory: bool) -> None:
    """Log the closing summary line. On CUDA it includes the peak GPU memory, which is also saved to a file."""
    summary = f"Invalid molecules: {100 * invalid_rate:.1f}%"
    if measure_memory:
        peak_allocated_gb, gpu_name = save_peak_memory_stats(args.output_dir)
        summary += f" | peak GPU memory {peak_allocated_gb:.2f} GB ({gpu_name})"
    logger.info(summary)


def main() -> None:
    args = build_parser().parse_args()
    if args.quickvina2_gpu_binary is not None:
        os.environ["QUICKVINA2_GPU_BINARY"] = args.quickvina2_gpu_binary
    configure_logging()

    seed = int(args.seed)
    set_seed(seed, deterministic=True)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ["HYFORMER_GLOBAL_SEED"] = str(seed)
    rng = np.random.default_rng(seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    measure_memory = start_memory_tracking(args.device)

    docking_threshold = get_optimization_threshold(args.target)

    reward_weights = parse_reward_weights(args.reward_weights)
    normalized_weights = tuple(w / sum(reward_weights) for w in reward_weights)
    save_reward_weights(args.output_dir, reward_weights, normalized_weights)
    log_run_header(args, seed, docking_threshold, normalized_weights)

    train_fingerprints = load_training_dataset_fingerprints(args.train_dataset_path)
    tokenizer = load_tokenizer(args.tokenizer_config, config_dump_dir=args.output_dir)
    model = load_model(
        args.model_config,
        args.model_ckpt,
        args.device,
        config_dump_dir=args.output_dir,
    )

    state = OptimizationState()
    docking_oracle = create_docking_oracle_zscore(
        args.target,
        args.device,
        tokenizer,
        state.oracle_cache,
        train_fingerprints,
        state.stats_holder,
        zscore_eps=float(args.zscore_eps),
        seed=seed,
        validity_counts=state.validity_counts,
        reward_weights=reward_weights,
    )

    run_optimization_loop(args, model, tokenizer, docking_oracle, state, rng, seed, docking_threshold)

    trim_to_budget(state, args.oracle_budget)
    log_final_counts(state)
    invalid_rate = save_outputs(state, args.output_dir)
    log_summary(args, invalid_rate, measure_memory)


if __name__ == "__main__":
    if os.path.exists("/dev/shm"):
        os.environ["TMPDIR"] = "/dev/shm"
    else:
        os.environ["TMPDIR"] = "/tmp"
    main()
