"""Sample solutions for Joint Self-Improvement.

1. Fine-tunes the model on the offline dataset.
2. Calls model.generate num_solutions times and saves all returned candidates
   in the same SampledSolutions format used by the offline optimization script.

HPs (beam_width, advantage_constant, num_rounds) are looked up from
HP_DICT based on --target; all other settings come from argparse.
"""

from __future__ import annotations

import os
import argparse
import sys
from functools import partial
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

from experiments.helpers import create_dataloader, load_model, load_tokenizer, load_trainer
from experiments.offline_optimization.helpers import (
    calculate_model_log_probs,
    calculate_model_predictions,
    free_memory,
    load_docking_datasets,
)
from experiments.offline_optimization.reward import reward_call, reward_fn
from experiments.offline_optimization.solutions import SampledSolutions
from joint_improvement.generators.utils.linear_scheduler import LinearScheduler
from joint_improvement.utils import SequenceDataLoader, set_seed
from joint_improvement.utils.chemistry.docking import DOCKING_THRESHOLDS


HP_DICT = {
    "parp1": {"beam_width": 128, "advantage_constant": 0.25, "num_rounds": 10},
    "fa7":   {"beam_width": 128, "advantage_constant": 0.50, "num_rounds": 10},
    "5ht1b": {"beam_width":  16, "advantage_constant": 1.00, "num_rounds":  8},
    "braf":  {"beam_width": 128, "advantage_constant": 1.00, "num_rounds":  8},
    "jak2":  {"beam_width": 128, "advantage_constant": 0.50, "num_rounds":  8},
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sample solutions for Joint Self-Improvement.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offline-dataset-config", type=Path, required=True,
        help="Training dataset; also used to infer target transforms (Z-score mean/std).")
    parser.add_argument("--pretrain-dataset-config", type=Path, required=False, default=None,
        help="Pretraining dataset used for the generation task (optional).")
    parser.add_argument("--test-dataset-config", type=Path, required=True)
    parser.add_argument("--trainer-config", type=Path, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--tokenizer-config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--model-ckpt", type=Path, required=False, default=None)
    parser.add_argument("--device", type=str,
        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", type=str, required=True,
        choices=list(HP_DICT.keys()))
    parser.add_argument("--num-solutions", type=int, required=True,
        help="Number of model.generate calls; all candidates from each call are saved.")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--normalize-advantage-value", type=bool, default=True)
    parser.add_argument("--min-nucleus-top-p", type=float, default=1.0)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    set_seed(args.seed, deterministic=True)
    rng = np.random.RandomState(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Per-target HPs
    hps = HP_DICT[args.target]
    beam_width: int = hps["beam_width"]
    advantage_constant: float = hps["advantage_constant"]
    num_rounds: int = hps["num_rounds"]

    ###
    # Load datasets, tokenizer, model
    ###
    datasets = load_docking_datasets(
        offline_dataset_config_path=args.offline_dataset_config,
        pretrain_dataset_config_path=args.pretrain_dataset_config,
        test_dataset_config_path=args.test_dataset_config,
    )
    target_transforms = datasets["offline"].target_transforms
    test_dataset = datasets["test"]

    tokenizer = load_tokenizer(args.tokenizer_config)
    model = load_model(args.model_config, args.model_ckpt, args.device)

    ###
    # Fine-tune the model on the offline dataset
    ###
    trainer = load_trainer(args.trainer_config, model, args.device, args.output_dir)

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
            dataset=test_dataset,
            tokenizer=tokenizer,
            task_name=task_name,
            batch_size=trainer.config.batch_size,
            num_workers=args.num_workers,
            device=args.device,
            shuffle=False,
        )
    trainer.train(train_loaders=train_loaders, val_loaders=val_loaders)
    free_memory(trainer)
    model.eval()

    ###
    # Sample using model.generate
    ###
    prefix_input_ids = (
        torch.tensor([tokenizer.task_token_ids["lm"], tokenizer.bos_token_id])
        .unsqueeze(0)
        .to(args.device)
    )
    reward = partial(reward_fn, model=model, device=args.device)

    logger.info(
        f"Sampling {args.num_solutions} generate calls for target={args.target} "
        f"(beam_width={beam_width}, advantage_constant={advantage_constant}, "
        f"num_rounds={num_rounds})"
    )

    all_smiles: list[str] = []
    all_predicted_scores: list[np.ndarray] = []
    all_log_prob: list[float] = []
    all_round_idx: list[int] = []
    all_reward: list[float] = []

    for _ in tqdm(range(args.num_solutions), desc="Sampling"):
        samples, info = model.generate(
            prefix_input_ids=prefix_input_ids,
            max_sequence_length=args.max_length - len(prefix_input_ids[0]),
            advantage_fn=lambda x: x,
            eos_token_id=tokenizer.eos_token_id,
            oracle_fn=reward,
            temperature=args.temperature,
            top_k=args.top_k,
            beam_width=beam_width,
            num_rounds=num_rounds,
            advantage_constant=advantage_constant,
            normalize_advantage_value=args.normalize_advantage_value,
            min_nucleus_top_p=args.min_nucleus_top_p,
            rng=rng,
            return_full_info=True,
        )

        smiles = tokenizer.batch_decode(samples)

        predictions_z = calculate_model_predictions(
            smiles, tokenizer, model, args.device, target_transforms=None
        )
        predictions = predictions_z.detach().cpu().numpy().copy()
        for transform in target_transforms:
            predictions = transform.inverse_transform(predictions)

        scores = reward_call(predictions_z.to(args.device))

        all_smiles.extend(smiles)
        all_predicted_scores.append(predictions)
        all_log_prob.extend(info["log_prob"])
        all_round_idx.extend(info["round_idx"])
        all_reward.extend(scores.detach().cpu().tolist())

    solutions = SampledSolutions(
        smiles=all_smiles,
        predicted_scores=np.concatenate(all_predicted_scores, axis=0),
        log_prob=np.asarray(all_log_prob, dtype=np.float64),
        round_idx=np.asarray(all_round_idx, dtype=np.int64),
        reward=np.asarray(all_reward, dtype=np.float64),
    )
    logger.info(f"Collected {len(solutions)} total candidates.")

    solutions.log_prob_ref = calculate_model_log_probs(
        solutions.smiles, tokenizer, model, args.device
    )

    out_path = args.output_dir / "solutions.json"
    solutions.save(out_path)
    logger.info(f"Saved solutions to {out_path}")


if __name__ == "__main__":
    os.environ["QUICKVINA2_GPU_BINARY"] = (
        "/lustre/groups/aih/adam.izdebski/Vina-GPU-2.1/QuickVina2-GPU-2.1/QuickVina2-GPU-2-1"
    )
    os.environ["TMPDIR"] = "/dev/shm" if os.path.exists("/dev/shm") else "/tmp"
    main()
