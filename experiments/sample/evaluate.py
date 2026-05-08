"""Evaluate sampled solutions with true oracle scores.

Loads all solutions.json files under a results directory, computes true
docking scores, SA, and QED for each molecule, and writes the scores back
into the same file as true_ds / true_sa / true_qed fields.

Usage
-----
python experiments/sample/evaluate.py \
    --results-dir results/neurips_2026/zinc250k/docking/sample \
    --device gpu
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from loguru import logger

if (project_root := Path(__file__).parent.parent.parent) not in [
    Path(p) for p in sys.path
]:
    sys.path.insert(0, str(project_root))

import numpy as np

from experiments.offline_optimization.oracle import oracle_call
from experiments.offline_optimization.solutions import SampledSolutions


TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score sampled solutions with the true oracle (docking, SA, QED).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Root directory containing {target}/seed_{seed}/solutions.json files.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="gpu",
        help="Device for docking calculations: 'gpu' or 'cpu' (default: gpu).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=TARGETS,
        choices=TARGETS,
        help="Targets to evaluate (default: all).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(range(10)),
        help="Seeds to evaluate (default: 0-9).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=False,
        help="Skip solutions.json files that already have true_ds populated.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    for target in args.targets:
        for seed in args.seeds:
            solutions_path = args.results_dir / target / f"seed_{seed}" / "solutions.json"

            if not solutions_path.exists():
                logger.warning(f"Not found, skipping: {solutions_path}")
                continue

            solutions = SampledSolutions.load(solutions_path)

            if args.skip_existing and solutions.true_scores is not None:
                logger.info(f"Already scored, skipping: {solutions_path}")
                continue

            if len(solutions) == 0:
                logger.warning(f"Empty solutions file, skipping: {solutions_path}")
                continue

            logger.info(
                f"Scoring {len(solutions)} molecules for target={target} seed={seed}"
            )

            solutions.true_scores = np.asarray(
                oracle_call(solutions.smiles, target=target, device=args.device),
                dtype=np.float64,
            )

            solutions.save(solutions_path)
            logger.info(f"Saved scored solutions to {solutions_path}")


if __name__ == "__main__":
    os.environ["QUICKVINA2_GPU_BINARY"] = (
        "/lustre/groups/aih/adam.izdebski/Vina-GPU-2.1/QuickVina2-GPU-2.1/QuickVina2-GPU-2-1"
    )
    os.environ["TMPDIR"] = "/dev/shm" if os.path.exists("/dev/shm") else "/tmp"
    main()
