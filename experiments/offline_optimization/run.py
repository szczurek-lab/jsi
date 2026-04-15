"""Offline optimization script for Joint Self-Improvement.

Run offline optimization for
- N: number of self-improvement rounds
- B: batch size for each self-improvement round
- oracle-budget: number of solutions to sample from the oracle
"""

from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from tqdm import tqdm

# Ensure experiments package is importable
if (project_root := Path(__file__).parent.parent.parent) not in [
    Path(p) for p in sys.path
]:
    sys.path.insert(0, str(project_root))

from experiments.helpers import (
    create_dataloader,
    load_model,
    load_tokenizer,
    load_trainer,
)
from experiments.offline_optimization.helpers import (
    calculate_model_log_probs,
    load_docking_datasets,
    free_memory,
)
from experiments.offline_optimization.optimization_metrics import (
    calculate_optimization_metrics,
    calculate_regression_metrics,
)
from experiments.offline_optimization.oracle import oracle_call
from experiments.offline_optimization.sample import sample_solutions
from experiments.offline_optimization.solutions import SampledSolutions
from joint_improvement.generators.utils.linear_scheduler import LinearScheduler
from joint_improvement.utils import SequenceDataLoader, set_seed
from joint_improvement.utils.chemistry.docking import DOCKING_THRESHOLDS


def build_parser() -> argparse.ArgumentParser:
    """Build command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Offline optimization script for Joint Self-Improvement.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to save optimization results.",
    )
    parser.add_argument(
        "--offline-dataset-config",
        type=Path,
        required=True,
        help="Path to SequenceDatasetConfig JSON file for offline dataset.",
    )
    parser.add_argument(
        "--pretrain-dataset-config",
        type=Path,
        required=False,
        help="Path to SequenceDatasetConfig JSON file for pretraining dataset.",
        default=None,
    )
    parser.add_argument(
        "--test-dataset-config",
        type=Path,
        required=True,
        help="Path to SequenceDatasetConfig JSON file for test dataset.",
    )
    parser.add_argument(
        "--tokenizer-config",
        type=Path,
        required=True,
        help="Path to tokenizer directory containing tokenizer_config.json and vocabulary file.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Path to model configuration JSON file.",
    )
    parser.add_argument(
        "--model-ckpt",
        type=Path,
        required=False,
        default=None,
        help="Path to model checkpoint to load. If not provided, defaults to None.",
    )
    parser.add_argument(
        "--trainer-config",
        type=Path,
        required=True,
        help="Path to optimization configuration JSON file.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to optimize on (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0).",
    )
    parser.add_argument(
        "--target",
        type=str,
        required=True,
        help="Target to optimize for.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of workers to use for parallel processing (default: 4).",
    )
    parser.add_argument(
        "--num-self-improvement-rounds",
        type=int,
        default=10,
        help="Number of self-improvement rounds (default: 10).",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=10,
        help="Number of rounds to sample from the model (default: 10).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for each self-improvement round (default: 64).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Maximum sequence length for tokenization (default: 128).",
    )
    parser.add_argument(
        "--oracle-budget",
        type=int,
        default=3000,
        help="Budget for the oracle calls (default: 100).",
    )
    parser.add_argument(
        "--augmentation-rounds",
        type=int,
        default=0,
        help="Number of augmentation rounds (default: 0).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature for sampling new solutions (default: 1.0).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
        help="Top-k for sampling new solutions (default: 25).",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=16,
        help="Beam width for sampling new solutions (default: 16).",
    )
    parser.add_argument(
        "--advantage-constant",
        type=float,
        default=1.0,
        help="Advantage constant for sampling new solutions (default: 1.0).",
    )
    parser.add_argument(
        "--normalize-advantage-value",
        type=bool,
        default=True,
        help="Normalize advantage value for sampling new solutions (default: True).",
    )
    parser.add_argument(
        "--min-nucleus-top-p",
        type=float,
        default=1.0,
        help="Minimum nucleus top-p for sampling new solutions (default: 1.0).",
    )
    parser.add_argument(
        "--safety-margin",
        type=float,
        default=0.01,
        help="Safety margin for sampling new solutions (default: 0.01).",
    )
    parser.add_argument(
        "--run-until-batch-size",
        action="store_true",
        default=False,
        help=(
            "Keep running SBS calls until exactly --batch-size unique valid hits are "
            "collected. Without this flag the sampler runs exactly --batch-size SBS "
            "calls and may return fewer solutions."
        ),
    )
    return parser


def main() -> None:
    """Performs offline self-improvement optimization."""

    ###
    # Initialize experiment
    ###
    parser = build_parser()
    args = parser.parse_args()

    set_seed(args.seed, deterministic=True)
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Accumulate solutions across self-improvement rounds
    accumulated = SampledSolutions.empty()

    # Set thresholds
    docking_score_threshold = DOCKING_THRESHOLDS[args.target]
    sa_score_threshold = 5
    qed_score_threshold = 0.5

    # Safety margin
    safety_margin = args.safety_margin
    
    ###
    # Initialize datasets, tokenizer and model
    ###
    datasets = load_docking_datasets(
        offline_dataset_config_path=args.offline_dataset_config,
        pretrain_dataset_config_path=args.pretrain_dataset_config,
        test_dataset_config_path=args.test_dataset_config,
        config_dump_dir=args.output_dir,
    )
    args.oracle_budget = args.oracle_budget - len(datasets["offline"])
    logger.info(
        f"Loaded {len(datasets['offline'])} solutions from offline dataset. Oracle budget updated to: {args.oracle_budget}"
    )

    tokenizer = load_tokenizer(args.tokenizer_config, config_dump_dir=args.output_dir)

    model = load_model(
        args.model_config,
        args.model_ckpt,
        args.device,
        config_dump_dir=args.output_dir,
    )

    ###
    # Self-improvement optimization rounds:
    ###
    for optimization_round in tqdm(
        range(args.num_self_improvement_rounds),
        desc="Self-improvement optimization rounds",
    ):

        ###
        # 1. Jointly update the model using the offline dataset
        ###
        trainer = load_trainer(
            args.trainer_config,
            model,
            args.device,
            args.output_dir,
            config_dump_dir=args.output_dir,
        )

        train_loaders: dict[str, SequenceDataLoader] = {}
        val_loaders: dict[str, SequenceDataLoader] = {}

        for task_name in trainer.config.tasks.keys():
            train_loaders[task_name] = create_dataloader(
                dataset=(
                    datasets["pretrain"]
                    if task_name == "generation" and datasets["pretrain"] is not None
                    else datasets["offline"]
                ),
                tokenizer=tokenizer,
                task_name=task_name,
                batch_size=trainer.config.batch_size,
                num_workers=args.num_workers,
                device=args.device,
                shuffle=True,
            )
            val_loaders[task_name] = create_dataloader(
                dataset=datasets["test"],
                tokenizer=tokenizer,
                task_name=task_name,
                batch_size=trainer.config.batch_size,
                num_workers=args.num_workers,
                device=args.device,
                shuffle=False,
            )
        trainer.train(train_loaders=train_loaders, val_loaders=val_loaders)

        outputs = trainer.test(dataloader=val_loaders["prediction"])
        y_true = outputs["true"].detach().cpu().numpy()
        y_pred = outputs["predicted"].detach().cpu().numpy()
        for target_transform in datasets["test"].target_transforms:
            y_true = target_transform.inverse_transform(y_true)
            y_pred = target_transform.inverse_transform(y_pred)
        regression_metrics = calculate_regression_metrics(
            y_pred,
            y_true,
            out_dir=args.output_dir,
            optimization_round=optimization_round,
        )
        logger.info(
            f"Self-improvement round {optimization_round} regression metrics: {regression_metrics}"
        )
        free_memory(trainer)

        ###
        # 2. Sample new solutions from the model
        ###
        advantage_constant = LinearScheduler(min_value=0.25, max_value=args.advantage_constant, max_rounds=args.num_rounds)
        model.eval()
        sampled = sample_solutions(
            tokenizer=tokenizer,
            model=model,
            device=args.device,
            num_samples=args.batch_size,
            max_sequence_length=args.max_length,
            temperature=args.temperature,
            top_k=args.top_k,
            beam_width=args.beam_width,
            num_rounds=args.num_rounds,
            advantage_constant=advantage_constant,
            normalize_advantage_value=args.normalize_advantage_value,
            min_nucleus_top_p=args.min_nucleus_top_p,
            target_transforms=datasets["offline"].target_transforms,
            rng=rng,
            docking_score_threshold=docking_score_threshold,
            sa_score_threshold=sa_score_threshold,
            qed_score_threshold=qed_score_threshold,
            safety_margin=safety_margin,
            run_until_batch_size=args.run_until_batch_size,
        )
        accumulated.extend(sampled)

        ###
        # 3. Augment the offline dataset with new solutions
        ###
        datasets["offline"].append(
            sequences=sampled.smiles, targets=sampled.predicted_scores
        )
        logger.info(
            f"Augmented offline dataset with {len(sampled)} solutions"
        )

    ###
    # Compute reference log-probs from the sampling model
    ###
    logger.info(f"Sampled {len(accumulated)} solutions")
    if len(accumulated) == 0:
        logger.warning("No solutions were collected. Exiting.")
        return

    model.eval()
    accumulated.log_prob_ref = calculate_model_log_probs(
        accumulated.smiles, tokenizer, model, args.device
    )

    ###
    # Evaluate final solutions
    ###
    if len(accumulated) > args.oracle_budget:
        top_indices = np.argsort(accumulated.reward)[::-1][: args.oracle_budget]
        accumulated = accumulated.select(top_indices)

    accumulated.true_scores = np.asarray(
        oracle_call(accumulated.smiles, target=args.target, device=args.device),
        dtype=np.float64,
    )

    optimization_metrics = calculate_optimization_metrics(
        accumulated.smiles,
        accumulated.true_scores,
        docking_score_threshold,
        out_dir=args.output_dir,
    )
    logger.info(f"Optimization metrics for offline optimization: {optimization_metrics}")

    accumulated.save(args.output_dir / "solutions.json")


if __name__ == "__main__":
    os.environ["QUICKVINA2_GPU_BINARY"] = (
        "/lustre/groups/aih/adam.izdebski/Vina-GPU-2.1/QuickVina2-GPU-2.1/QuickVina2-GPU-2-1"
    )
    if os.path.exists("/dev/shm"):
        os.environ["TMPDIR"] = "/dev/shm"
        print("Using /dev/shm (RAM disk) for temporary files to reduce Lustre I/O")
    else:
        os.environ["TMPDIR"] = "/tmp"
        print("Using /tmp for temporary files to reduce Lustre I/O")
    main()
