"""Oracle-guided online optimization script (z-score oracle) for Joint Self-Improvement."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from loguru import logger

# Pre-import sympy to avoid BrokenPipeError during optimizer creation
try:
    import sympy  # noqa: F401
except (BrokenPipeError, ImportError):
    logger.warning("Failed to pre-import sympy, but continuing anyway")

# Ensure experiments package is importable
if (project_root := Path(__file__).parent.parent.parent) not in [Path(p) for p in sys.path]:
    sys.path.insert(0, str(project_root))

from rdkit import Chem  # noqa: E402

from experiments.helpers import (  # noqa: E402
    create_dataloader,
    load_model,
    load_tokenizer,
    load_trainer,
)
from experiments.online_optimization.helpers import (  # noqa: E402
    get_optimization_threshold,
    load_training_dataset_fingerprints,
    randomize_smiles_batch,
    save_solutions,
)
from experiments.online_optimization.oracle import (  # noqa: E402
    ZScoreStats,
    compute_zscore_stats_for_smiles,
    create_docking_oracle_zscore,
)
from experiments.online_optimization.sample import (  # noqa: E402
    sample_new_solutions,
    smiles_encodable_for_training,
)
from joint_improvement.utils import SequenceDataLoader, SequenceDataset, set_seed  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Oracle-guided online optimization script (z-score oracle).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-ckpt", type=Path, default=None)
    parser.add_argument("--trainer-config", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-rounds", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--oracle-budget", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--beam-width", type=int, default=16)
    parser.add_argument("--advantage-constant", type=float, default=1.0)
    parser.add_argument("--normalize-advantage-value", type=bool, default=True)
    parser.add_argument("--min-nucleus-top-p", type=float, default=1.0)
    parser.add_argument("--finetune-augmentations", type=int, default=5)
    parser.add_argument(
        "--train-dataset-path",
        type=Path,
        default="/home/aih/serra.korkmaz/projects/joint-improvement/data/vocabularies/train.npz",
        help="Path to training dataset for Tanimoto similarity calculation",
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
    return parser


def train_on_hit_molecules(
    model: torch.nn.Module,
    hit_molecules: list[str],
    tokenizer,
    args,
) -> None:
    n_hits_in = len(hit_molecules)
    hit_molecules = [s for s in hit_molecules if smiles_encodable_for_training(tokenizer, s)]
    if n_hits_in > len(hit_molecules):
        logger.info(
            f"Dropped {n_hits_in - len(hit_molecules)} hits with tokenizer OOV tokens (not in vocab; e.g. [SH])"
        )
    if len(hit_molecules) == 0:
        logger.info("No hit molecules to train on")
        return

    logger.info(f"Training on {len(hit_molecules)} hit molecules")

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
    n_original = len(hit_molecules)
    n_augmented = len(all_molecules_for_training) - n_original
    logger.info(
        f"After augmentation: {len(all_molecules_for_training)} molecules "
        f"({n_original} original + {n_augmented} augmented)"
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
    logger.info("Training completed!")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    seed = int(args.seed)
    set_seed(seed, deterministic=True)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    os.environ["HYFORMER_GLOBAL_SEED"] = str(seed)
    rng = np.random.default_rng(seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    measure_memory = "cuda" in args.device.lower() and torch.cuda.is_available()
    if measure_memory:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    threshold = get_optimization_threshold(args.target)
    oracle_queries_count = 0

    train_fingerprints = load_training_dataset_fingerprints(args.train_dataset_path)

    logger.info("Loading tokenizer...")
    tokenizer = load_tokenizer(args.tokenizer_config, config_dump_dir=args.output_dir)
    logger.info("Loading model...")
    model = load_model(
        args.model_config,
        args.model_ckpt,
        args.device,
        config_dump_dir=args.output_dir,
    )
    logger.info("Model loaded successfully")

    oracle_cache: dict[str, tuple[float, float, float, float]] = {}
    stats_holder: dict[str, ZScoreStats | None] = {"stats": None}
    cumulative_molecules: list[str] = []
    cumulative_molecules_set: set[str] = set()
    hit_molecules: list[str] = []
    # Hits that are also dissimilar to the training set (max_sim <= 0.4).
    # Reported only — training uses all hits, not just these.
    novel_hit_molecules: list[str] = []
    validity_counts: dict[str, int] = {"n_decoded": 0, "n_invalid": 0}

    reward_weights_parsed = tuple(float(x) for x in str(args.reward_weights).split(","))
    if len(reward_weights_parsed) != 3:
        raise ValueError(f"--reward-weights must have exactly 3 comma-separated values, got: {args.reward_weights!r}")
    reward_weights_normalized = tuple(w / sum(reward_weights_parsed) for w in reward_weights_parsed)
    logger.info(
        f"Reward weights (docking, sa, qed) = {reward_weights_parsed} (normalized: {reward_weights_normalized})"
    )
    with open(args.output_dir / "reward_weights.json", "w") as f:
        json.dump(
            {
                "docking_weight": reward_weights_parsed[0],
                "sa_weight": reward_weights_parsed[1],
                "qed_weight": reward_weights_parsed[2],
                "docking_weight_normalized": reward_weights_normalized[0],
                "sa_weight_normalized": reward_weights_normalized[1],
                "qed_weight_normalized": reward_weights_normalized[2],
            },
            f,
            indent=2,
        )

    docking_oracle = create_docking_oracle_zscore(
        args.target,
        args.device,
        tokenizer,
        oracle_cache,
        train_fingerprints,
        stats_holder,
        zscore_eps=float(args.zscore_eps),
        seed=seed,
        validity_counts=validity_counts,
        reward_weights=reward_weights_parsed,
    )
    logger.info("Starting oracle-guided optimization loop (z-score oracle)...")
    hits_at_last_training = 0

    iteration = 0
    training_round = 0

    while oracle_queries_count < args.oracle_budget:
        iteration += 1
        logger.info(f"\n=== Iteration {iteration} ===")
        logger.info(f"Oracle queries: {oracle_queries_count} / {args.oracle_budget}")
        logger.info(f"Hit molecules: {len(hit_molecules)}, Novel hit molecules: {len(novel_hit_molecules)}")
        logger.info(f"Hits since last training: {len(hit_molecules) - hits_at_last_training} / {args.hit_threshold}")
        if stats_holder["stats"] is not None:
            s = stats_holder["stats"]
            assert s is not None
            logger.info(
                "Z-score stats: "
                f"n={s['n']} docking(mean={s['docking_mean']:.3f}, std={s['docking_std']:.3f}) "
                f"sa(mean={s['sa_mean']:.3f}, std={s['sa_std']:.3f}) "
                f"qed(mean={s['qed_mean']:.3f}, std={s['qed_std']:.3f})"
            )

        remaining_budget = int(args.oracle_budget) - int(oracle_queries_count)
        if remaining_budget <= 0:
            break

        model.eval()
        cache_before_sampling = set(oracle_cache.keys())
        logger.info(f"Starting Gumbeldore sampling (beam_width={args.beam_width}, num_rounds={args.num_rounds})...")

        sampled_solutions, _sampled_scores, _ = sample_new_solutions(
            tokenizer=tokenizer,
            model=model,
            advantage_fn=lambda x: x,
            oracle=docking_oracle,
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

        new_molecules_added = 0
        for smi in sampled_solutions:
            mol = Chem.MolFromSmiles(smi)
            canonical = Chem.MolToSmiles(mol) if mol is not None else None
            if canonical is None:
                continue
            if canonical not in oracle_cache:
                continue
            if canonical not in cumulative_molecules_set:
                cumulative_molecules_set.add(canonical)
                cumulative_molecules.append(canonical)

                docking, sa, qed, max_sim = oracle_cache[canonical]
                is_hit = docking < threshold and qed > 0.5 and sa < 5.0
                if is_hit and canonical not in hit_molecules:
                    hit_molecules.append(canonical)
                    if max_sim <= 0.4 and canonical not in novel_hit_molecules:
                        novel_hit_molecules.append(canonical)

                if canonical not in cache_before_sampling:
                    oracle_queries_count += 1
                new_molecules_added += 1

        logger.info(f"Added {new_molecules_added} new molecules (cumulative: {len(cumulative_molecules)})")
        logger.info(f"Hit molecules: {len(hit_molecules)}, Novel hit molecules: {len(novel_hit_molecules)}")

        # Recompute z-score stats ONLY over the budgeted (kept) molecules so far.
        budgeted_smiles = [smi for smi in cumulative_molecules[: int(args.oracle_budget)] if smi in oracle_cache]
        stats_holder["stats"] = compute_zscore_stats_for_smiles(
            smiles_list=budgeted_smiles,
            oracle_cache=oracle_cache,
            eps=float(args.zscore_eps),
        )

        # Persist current z-score stats (if any) for reproducibility/debugging.
        if stats_holder["stats"] is not None:
            stats_path = args.output_dir / "zscore_stats.json"
            with open(stats_path, "w") as f:
                json.dump(stats_holder["stats"], f, indent=2)

        # Train on hit molecules when we have N more hits since last training
        new_hits = len(hit_molecules) - hits_at_last_training
        if new_hits >= args.hit_threshold:
            training_round += 1
            logger.info(f"Found {new_hits} new hit molecules since last training. Training round {training_round}...")

            model = load_model(
                args.model_config,
                args.model_ckpt,
                args.device,
                config_dump_dir=args.output_dir,
            )
            train_on_hit_molecules(
                model=model,
                hit_molecules=hit_molecules,
                tokenizer=tokenizer,
                args=args,
            )

            set_seed(seed, deterministic=True)
            os.environ.setdefault("PYTHONHASHSEED", str(seed))
            os.environ["HYFORMER_GLOBAL_SEED"] = str(seed)
            rng = np.random.default_rng(seed)

            hits_at_last_training = len(hit_molecules)

    # Trim cumulative molecules to exactly match oracle budget if exceeded
    if len(cumulative_molecules) > args.oracle_budget:
        logger.info(
            f"Trimming cumulative molecules from {len(cumulative_molecules)} "
            f"to {args.oracle_budget} to match oracle budget"
        )
        cumulative_molecules = cumulative_molecules[: args.oracle_budget]
        cumulative_molecules_set = set(cumulative_molecules)
        hit_molecules = [smi for smi in hit_molecules if smi in cumulative_molecules_set]
        novel_hit_molecules = [smi for smi in novel_hit_molecules if smi in cumulative_molecules_set]
        logger.info(
            f"After trimming: {len(hit_molecules)} hit molecules, {len(novel_hit_molecules)} novel hit molecules"
        )

    logger.info("\n=== Final Results ===")
    logger.info(f"Total molecules: {len(cumulative_molecules)}")
    logger.info(f"Hit molecules: {len(hit_molecules)}")
    logger.info(f"Novel hit molecules: {len(novel_hit_molecules)}")
    logger.info(f"Total oracle queries: {oracle_queries_count}")

    n_decoded = validity_counts["n_decoded"]
    n_invalid = validity_counts["n_invalid"]
    invalid_rate = n_invalid / n_decoded if n_decoded else float("nan")
    logger.info(f"Decoded candidates: {n_decoded}, invalid: {n_invalid} (invalid_rate={invalid_rate:.4f})")
    with open(args.output_dir / "generation_validity_stats.json", "w") as f:
        json.dump(
            {
                "n_decoded": n_decoded,
                "n_invalid": n_invalid,
                "invalid_rate": invalid_rate,
                "n_hits": len(hit_molecules),
                "n_novel_hits": len(novel_hit_molecules),
            },
            f,
            indent=2,
        )

    solutions = cumulative_molecules
    objective_values = [
        [
            oracle_cache.get(smi, (0.0, 10.0, 0.0, 0.0))[0],  # docking
            oracle_cache.get(smi, (0.0, 10.0, 0.0, 0.0))[1],  # sa
            oracle_cache.get(smi, (0.0, 10.0, 0.0, 0.0))[2],  # qed
            oracle_cache.get(smi, (0.0, 10.0, 0.0, 0.0))[3],  # tanimoto similarity
        ]
        for smi in solutions
    ]
    save_solutions(solutions, objective_values, out_dir=args.output_dir)

    if measure_memory:
        torch.cuda.synchronize()
        peak_allocated_gb = torch.cuda.max_memory_allocated() / 1e9
        peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
        logger.info(
            f"Peak GPU memory: allocated={peak_allocated_gb:.2f} GB, reserved={peak_reserved_gb:.2f} GB "
            f"(device={torch.cuda.get_device_name(0)})"
        )
        with open(args.output_dir / "peak_memory_stats.json", "w") as f:
            json.dump(
                {
                    "peak_allocated_gb": peak_allocated_gb,
                    "peak_reserved_gb": peak_reserved_gb,
                    "gpu_name": torch.cuda.get_device_name(0),
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    os.environ["QUICKVINA2_GPU_BINARY"] = (
        "/home/aih/serra.korkmaz/projects/Vina-GPU-2.1/QuickVina2-GPU-2.1/QuickVina2-GPU-2-1"
    )
    if os.path.exists("/dev/shm"):
        os.environ["TMPDIR"] = "/dev/shm"
    else:
        os.environ["TMPDIR"] = "/tmp"
    main()
