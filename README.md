# Sample Efficient Generative Molecular Optimization with Joint Self-Improvement

[![arXiv](https://img.shields.io/badge/arXiv-2602.10984-b31b1b.svg)](https://arxiv.org/abs/2602.10984)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/) <!-- TODO: link to the NeurIPS page -->
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Official implementation of *Sample Efficient Generative Molecular Optimization with Joint Self-Improvement*.

## Abstract
Generative molecular optimization aims to design molecules with properties sur-
passing those of existing compounds. However, evaluating candidate molecules is
expensive, so sample efficiency, i.e., generating optimized molecules within a fixed
evaluation budget, is essential. Moreover, in the offline setting, where a surrogate
model approximates candidate evaluation, sample inefficiency compounds with
surrogate error, further limiting performance. To address these challenges, we intro-
duce JOINT SELF-IMPROVEMENT (JSI), a framework for sample-efficient online
and offline molecular optimization. JSI combines (i) a joint generative-predictive
model trained via a joint likelihood-based loss, which aligns molecule genera-
tion and surrogate modeling, and (ii) inference-time self-improvement, which
iteratively biases the generative component of the joint model toward higher-
scoring molecules using direct objective evaluations in the online setting and the
predictive component in the offline setting. Experiments across docking score
optimization, in both online and offline settings, as well as antimicrobial peptide
optimization, demonstrate that JSI outperforms state-of-the-art methods under
limited evaluation budgets.

<!-- TODO: add the main figure from the paper, e.g. <img src="assets/overview.png" alt="JSI overview" width="700"> -->

## Installation

To install the project environment using [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html), run the following from the repository root:

```bash
# install core requirements only
./scripts/setup_env.sh
```
```bash
# custom environment location
./scripts/setup_env.sh --prefix /custom/path/to/env
```
```bash
# extra dependencies, e.g. notebooks and GPU docking
./scripts/setup_env.sh --extra notebook --extra docking-gpu
```

> [!NOTE]
> A C compiler (gcc or clang) is required for `torch.compile`. Install it with `sudo apt-get install build-essential` on Ubuntu/Debian or `xcode-select --install` on macOS.

The setup script creates a conda environment from `environment.yml`, installs PyTorch, installs the project with the requested extras, and verifies the installation.

### Additional dependencies

Install additional dependencies with `--extra NAME` in the script, or `pip install -e ".[NAME]"` manually. With pip, combine them with commas: `".[notebook,dev]"`.

| Extra | Adds | Platforms |
| --- | --- | --- |
| *(default)* | Core requirements and RDKit | Linux, Apple Silicon |
| `docking-cpu` | `openbabel-wheel` for docking scores on CPU | Linux only |
| `docking-gpu` | `openbabel-wheel` and Boost, plus a manual QuickVina2-GPU build | Linux with NVIDIA GPU only |
| `peptides` | Placeholder, nothing yet | Linux, Apple Silicon |
| `notebook` | `ipykernel`, `matplotlib` for running notebooks | Linux, Apple Silicon |
| `dev` | `ruff`, `pre-commit`, `nbstripout` | Linux, Apple Silicon |


### Docking (GPU)

Install with the `docking-gpu` extra, using the script:

```bash
./scripts/setup_env.sh --extra docking-gpu
```

Next, clone and build the upstream project (follow their README for your system):
```bash
git clone https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1.git
```

You should end up with a QuickVina2-GPU executable. Export the QuickVina2-GPU binary path and call `calculate_docking`:
```bash
export QUICKVINA2_GPU_BINARY=/full/path/to/QuickVina2-GPU-2-1
python -c "from jsi.utils.chemistry.docking import calculate_docking; print(calculate_docking('CCO', target='braf', device='gpu'))"
```

### Development

Install the `dev` extra and enable the pre-commit hooks once:

```bash
pip install -e ".[dev]"
pre-commit install
```

The hooks then run on every `git commit`. They run `ruff` (lint with autofix) and `ruff-format` on `src/jsi/`, and `nbstripout` on notebooks (empty cells are dropped, outputs are kept).

To run them manually:

```bash
pre-commit run --all-files   # all files
pre-commit run               # only staged files
```


## Experiments

Each folder in `experiments/` has a `run.py` entry point. Run `python experiments/<folder>/run.py --help` for its arguments.

| Paper result | Folder | Command |
| --- | --- | --- |
| Pretraining | `experiments/train` | TODO |
| Offline optimization | `experiments/offline_optimization` | TODO |
| Offline optimization, without joint model | `experiments/offline_optimization_no_joint` | TODO |
| Offline optimization, rejection sampling | `experiments/offline_optimization_rejection` | TODO |
| Online optimization | `experiments/online_optimization` | TODO |
| Conditional sampling | `experiments/conditional_sampling` | TODO |
| Antimicrobial peptides | `experiments/amp` | TODO |

Pretrained checkpoints: TODO.

## Citation

```bibtex
@article{korkmaz2026jsi,
  title         = {Sample Efficient Generative Molecular Optimization with Joint Self-Improvement},
  author        = {Korkmaz, Serra and Izdebski, Adam and TODO},
  journal       = {arXiv preprint arXiv:2602.10984},
  year          = {2026},
  eprint        = {2602.10984},
  archivePrefix = {arXiv}
}
```

## License

BSD-3-Clause. See [LICENSE](LICENSE).
