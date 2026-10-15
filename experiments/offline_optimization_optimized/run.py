"""Wall-clock optimised entry point for offline optimization.

The experiment itself is :mod:`experiments.offline_optimization.run` — this
module imports that ``main`` and runs it, rebinding two names so the optimised
sampler and inference helpers are used. Nothing about the experiment logic,
argument handling or output format is restated here, so it cannot drift from the
reference.

What changes, and what it means for reproducibility
---------------------------------------------------
Bit-identical to the reference:

- ``num_workers=0`` in the inference helpers, which otherwise spawn a
  four-process pool per call.
- One RDKit parse per SMILES in the validity test instead of two.
- Search states held on the CPU instead of on the device.

Identical to float32 associativity — the same values computed in a different
batch composition:

- Leaf rewards evaluated in one batch per round instead of one forward per leaf.
- Inference padded to the batch maximum instead of a fixed 128, in larger batches.

All ``num_rounds`` rounds are sampled and every candidate is scored, exactly as
in the reference.

Nothing here changes what the algorithm computes, but the float32 differences
propagate: a near-tie in the beam or at a threshold can resolve the other way,
and from there the searches diverge. Expect results close to a reference run but
not identical to it, so report metrics and timings together, from the same runs.

Peak GPU memory for the run is written to ``memory_metrics.json`` in the output
directory.

Environment variables
---------------------
``DISABLE_ADVANTAGE_SCHEDULE=1``
    Hold ``advantage_constant`` at its configured value instead of ramping it
    from 0.25 over the SBS rounds. This is a change of method, off by default:
    it exists to match the ``offline_optimization_rejection`` and
    ``offline_optimization_no_joint_ft`` arms, which pass the constant straight
    through, so the three are comparable in the rebuttal.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from loguru import logger

# Ensure experiments package is importable
if (project_root := Path(__file__).parent.parent.parent) not in [Path(p) for p in sys.path]:
    sys.path.insert(0, str(project_root))

import experiments.offline_optimization.run as reference_run
from experiments.offline_optimization_optimized.inference import calculate_model_log_probs
from experiments.offline_optimization_optimized.sample import sample_solutions

reference_run.sample_solutions = sample_solutions
reference_run.calculate_model_log_probs = calculate_model_log_probs


def _constant_advantage(min_value: float, max_value: float, max_rounds: int) -> float:  # noqa: ARG001
    """Stand in for ``LinearScheduler``, returning a constant every round."""
    return float(max_value)


if os.environ.get("DISABLE_ADVANTAGE_SCHEDULE") == "1":
    reference_run.LinearScheduler = _constant_advantage

main = reference_run.main


def measure_peak_memory(fn, *args, **kwargs):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    result = fn(*args, **kwargs)

    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated() / 1e9  # GB
    peak_reserved = torch.cuda.max_memory_reserved() / 1e9    # GB

    return result, {"peak_allocated_gb": peak_allocated, "peak_reserved_gb": peak_reserved}


def _run_with_memory_profile() -> None:
    """Run the experiment and record peak GPU memory alongside the other artefacts.

    The peak covers the whole run. ``free_memory`` calls ``empty_cache`` between
    phases but does not reset the peak counters, so the figure is the maximum over
    fine-tuning and sampling together — in practice the optimiser states during
    fine-tuning, not the search.
    """
    if not torch.cuda.is_available():
        main()
        return

    _, memory_metrics = measure_peak_memory(main)
    logger.info(f"Peak GPU memory: {memory_metrics}")

    output_dir = reference_run.build_parser().parse_args().output_dir
    (output_dir / "memory_metrics.json").write_text(json.dumps(memory_metrics, indent=2))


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
    _run_with_memory_profile()
