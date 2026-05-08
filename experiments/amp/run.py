# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

project_root = Path("/home/aih/serra.korkmaz/projects/joint-improvement")
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.amp.helpers import save_solutions
from experiments.amp.sample import oracle_fn, sample_solutions
from experiments.helpers import (
    load_model,
    load_tokenizer,
)
from joint_improvement.utils import set_seed
from joint_improvement.utils.data.target_transforms import ZScoreScaler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Gumbeldore for AMP MIC prediction.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to save the results.",
    )
    parser.add_argument(
        "--finetuning-dataset-config",
        type=Path,
        required=True,
        help="Path to the finetuning dataset configuration.",
    )
    parser.add_argument(
        "--tokenizer-config",
        type=Path,
        required=True,
        help="Path to the tokenizer configuration.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Path to the model configuration.",
    )
    parser.add_argument(
        "--model-ckpt",
        type=Path,
        required=True,
        help="Path to the model checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run the model on.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of workers to use for parallel processing.",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=10,
        help="Number of rounds to sample from the model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size to use for the model.",
    )
    parser.add_argument(
        "--best-k",
        type=int,
        default=1,
        help="How many best (lowest-MIC) peptides to keep per Gumbeldore call (default: 1).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=50,
        help="Maximum sequence length for tokenization.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Temperature for sampling from the model.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
        help="Top-k for sampling from the model.",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=16,
        help="Beam width for sampling from the model.",
    )
    parser.add_argument(
        "--advantage-constant",
        type=float,
        default=1.0,
        help="Advantage constant for sampling from the model.",
    )
    parser.add_argument(
        "--min-nucleus-top-p",
        type=float,
        default=1.0,
        help="Minimum nucleus top-p for sampling from the model.",
    )
    parser.add_argument(
        "--normalize-advantage-value",
        type=bool,
        default=True,
        help="Normalize advantage value for sampling from the model.",
    )
    parser.add_argument(
        "--oracle-mode",
        type=str,
        default="mic",
        choices=["mic", "combined"],
        help="Which oracle objective to use during sampling.",
    )
    parser.add_argument(
        "--diversity-max-refs",
        type=int,
        default=256,
        help="Max number of already-selected sequences to compare against for diversity.",
    )
    parser.add_argument(
        "--diversity-sample-refs",
        type=int,
        default=128,
        help="Randomly sample this many refs from the selected set for diversity (set 0 to disable).",
    )
    return parser


def main() -> None:
    """Run Gumbeldore for AMP MIC prediction."""
    parser = build_parser()
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed, deterministic=True)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    solutions: list[str] = []
    scores: list[float] = []

    # MIC finetune dataset config contains z-score stats (mean/std).
    # We need them to inverse-transform model outputs to original MIC units.
    with args.finetuning_dataset_config.open("r", encoding="utf-8") as f:
        ds_cfg = json.load(f)
    target_transforms = ds_cfg.get("target_transforms") or []
    zscore = next((t for t in target_transforms if t.get("type") == "zscore"), None)
    if zscore is None:
        raise ValueError(
            "Expected --finetuning-dataset-config to include a zscore target_transform (keys: type/mean/std)."
        )
    target_mean = float(zscore["mean"])
    target_std = float(zscore["std"])

    tokenizer = load_tokenizer(args.tokenizer_config, config_dump_dir=args.output_dir)
    model = load_model(
        args.model_config,
        args.model_ckpt,
        args.device,
        config_dump_dir=args.output_dir,
    )
    model.eval()

    mic_scaler = ZScoreScaler(target_mean, target_std)
    _sampled_solutions, _sampled_scores = sample_solutions(
        tokenizer=tokenizer,
        model=model,
        advantage_fn=lambda x: x,
        oracle_fn=oracle_fn,
        device=device,
        num_samples=args.batch_size,
        max_sequence_length=args.max_length,
        best_k=args.best_k,
        temperature=args.temperature,
        top_k=args.top_k,
        beam_width=args.beam_width,
        num_rounds=args.num_rounds,
        advantage_constant=args.advantage_constant,
        normalize_advantage_value=args.normalize_advantage_value,
        min_nucleus_top_p=args.min_nucleus_top_p,
        target_transforms=[mic_scaler],
        rng=rng,
        oracle_mode=args.oracle_mode,
        diversity_max_refs=args.diversity_max_refs,
        diversity_sample_refs=(None if args.diversity_sample_refs == 0 else args.diversity_sample_refs),
    )

    # Extend solutions with tuples of (peptide, predicted_MIC).
    for solution, score in zip(_sampled_solutions, _sampled_scores, strict=True):
        if solution not in solutions:
            solutions.append(solution)
            scores.append(float(score))
            # Incremental checkpoint: write partial results after each new peptide.
            objective_values = [[float(s)] for s in scores]
            save_solutions(
                peptides=solutions,
                objective_values=objective_values,
                out_dir=args.output_dir,
            )

    # Final write (idempotent).
    objective_values = [[float(s)] for s in scores]
    save_solutions(peptides=solutions, objective_values=objective_values, out_dir=args.output_dir)


if __name__ == "__main__":
    main()
