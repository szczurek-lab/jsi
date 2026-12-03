# Sample Efficient Generative Molecular Optimization with Joint Self-Improvement

[![arXiv](https://img.shields.io/badge/arXiv-2602.10984-b31b1b.svg)](https://arxiv.org/abs/2602.10984)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://openreview.net/pdf?id=y7uiomPrHK)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Official implementation of *Sample Efficient Generative Molecular Optimization with Joint Self-Improvement*.

## Abstract
Generative molecular optimization aims to design molecules with properties surpassing those of existing compounds. However, evaluating candidate molecules is expensive, so sample efficiency, i.e., generating optimized molecules within a fixed evaluation budget, is essential. Moreover, in the offline setting, where a surrogate model approximates candidate evaluation, sample inefficiency compounds with surrogate error, further limiting performance. 

To address these challenges, we introduce **Joint Self-Improvement (JSI)**, a framework for sample-efficient online and offline molecular optimization. JSI combines (i) a joint generative-predictive model trained via a joint likelihood-based loss, which aligns molecule generation and surrogate modeling, and (ii) inference-time self-improvement, which iteratively biases the generative component of the joint model toward higher-scoring molecules using direct objective evaluations in the online setting and the predictive component in the offline setting. 

Experiments across docking score optimization, in both online and offline settings, as well as antimicrobial peptide optimization, demonstrate that JSI outperforms state-of-the-art methods under limited evaluation budgets.

<p align="center">
  <img src="assets/jsi_overview.png" alt="Joint Self-Improvement (JSI)" width="900">
</p>

## Installation

Install the project environment using [mamba](https://mamba.readthedocs.io/en/latest/installation.html):

```bash
# install core requirements only
./setup_env.sh
```
```bash
# custom environment location
./setup_env.sh --prefix /custom/path/to/env
```
```bash
# extra dependencies, e.g. notebooks and GPU docking
./setup_env.sh --extra notebook --extra docking-gpu
```


#### Additional steps for `docking-GPU`

To use `docking-gpu`, additionally clone and build the upstream project (follow their README):
```bash
git clone https://github.com/DeltaGroupNJUPT/Vina-GPU-2.1.git
```

You should end up with a QuickVina2-GPU executable. Export the QuickVina2-GPU binary path and call `calculate_docking`:
```bash
export QUICKVINA2_GPU_BINARY=/full/path/to/QuickVina2-GPU-2-1
python -c "from jsi.utils.chemistry.docking import calculate_docking; print(calculate_docking('CCO', target='braf', device='gpu'))"
```


> [!NOTE]
> A C compiler (gcc or clang) is required for `torch.compile`. Install it with `sudo apt-get install build-essential` on Ubuntu/Debian or `xcode-select --install` on macOS.

The setup script creates a conda environment from `environment.yml`, installs PyTorch (auto-detecting CPU, CUDA GPU, or Apple MPS), installs the project with the requested extras, and verifies the installation.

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


## Experiments

We use [Hyformer](https://openreview.net/forum?id=jnzCOLyGOA) [1]  as the backbone for JSI, pretrained on ZINC250K. The pretrained checkpoint and data are available on [Hugging Face](https://huggingface.co/SzczurekLab/jsi).


The `run.py` scripts take the QuickVina2-GPU binary path with `--quickvina2-gpu-binary` (default: the `QUICKVINA2_GPU_BINARY` environment variable).


### Online molecular optimization

To reproduce the results in Table 1 of the paper for a given target protein for the online molecular optimization (`parp1`, `fa7`, `5ht1b`, `braf` or `jak2`) and seed (`1337-1346`), run:

`--train-dataset-path` is required: set it to the ZINC250K training set (a `.npz` file with a `sequence` array of SMILES).

```bash
SEED=1337
TARGET_PROTEIN=braf
ORACLE_BUDGET=3000
REWARD_WEIGHTS=1,1,1  

# Best hyperparameters (see table below)
BEAM_WIDTH=16
ADVANTAGE_CONSTANT=1.75
NUM_ROUNDS=12
HIT_THRESHOLD=15


python experiments/online_optimization/run.py \
    --output-dir results/online_optimization/${TARGET_PROTEIN}/seed_${SEED} \
    --tokenizer-config configs/tokenizers/smiles/zinc250k \
    --model-config configs/hyformer/docking.json \
    --model-ckpt /path/to/pretrained/checkpoint \
    --trainer-config configs/trainers/online_optimization/finetune.json \
    --train-dataset-path /path/to/zinc250k/train.npz \
    --target ${TARGET_PROTEIN} \
    --seed ${SEED} \
    --oracle-budget ${ORACLE_BUDGET} \
    --reward-weights ${REWARD_WEIGHTS} \
    --beam-width ${BEAM_WIDTH} \
    --num-rounds ${NUM_ROUNDS} \
    --advantage-constant ${ADVANTAGE_CONSTANT} \
    --hit-threshold ${HIT_THRESHOLD} \
    --quickvina2-gpu-binary /full/path/to/QuickVina2-GPU-2-1
```

Hyperparameters used across the online optimization experiment:

| Hyperparameter | parp1 | fa7 | 5ht1b | braf | jak2 |
| --- | --- | --- | --- | --- | --- |
| Beam width $K$ | 16 | 16 | 32 | 16 | 16 |
| Number of rounds $N_\textrm{rounds}$ | 10 | 14 | 10 | 12 | 10 |
| Step size $\sigma$ | 1.5 | 1.5 | 0.75 | 1.75 | 1.5 |
| Hit threshold (new hits before fine-tuning) | 10 | 4 | 10 | 15 | 15 |

The run writes its results to `--output-dir`: `solutions.json` lists the evaluated molecules with their docking score, SA and QED.


### Offline molecular optimization

To reproduce the results in Table 3 of the paper for a given target protein (`parp1`, `fa7`, `5ht1b`, `braf` or `jak2`) and seed (`0`–`9`), run:

```bash
SEED=0
TARGET_PROTEIN=braf
ORACLE_BUDGET=3000

# Best hyperparameters (see table below)
BEAM_WIDTH=128
ADVANTAGE_CONSTANT=1.0
NUM_ROUNDS=8

# Other sampling parameters (temperature, top-k, ...) keep their script defaults, see --help

python experiments/offline_optimization/run.py \
    --output-dir results/offline_optimization/${TARGET_PROTEIN}/seed_${SEED} \
    --offline-dataset-config configs/datasets/zinc250k/docking/${TARGET_PROTEIN}/seed_${SEED}/train_dataset_config.json \
    --pretrain-dataset-config configs/datasets/zinc250k/unsupervised/train_dataset_config.json \
    --test-dataset-config configs/datasets/zinc250k/docking/${TARGET_PROTEIN}/seed_${SEED}/test_dataset_config.json \
    --tokenizer-config configs/tokenizers/smiles/zinc250k \
    --model-config configs/hyformer/docking.json \
    --model-ckpt /path/to/pretrained/checkpoint \
    --trainer-config configs/trainers/offline_molecular_optimization/finetune.json \
    --target ${TARGET_PROTEIN} \
    --seed ${SEED} \
    --oracle-budget ${ORACLE_BUDGET} \
    --beam-width ${BEAM_WIDTH} \
    --num-rounds ${NUM_ROUNDS} \
    --advantage-constant ${ADVANTAGE_CONSTANT} \
    --quickvina2-gpu-binary /full/path/to/QuickVina2-GPU-2-1
```

Hyperparameters used across the offline optimization experiment:

| Hyperparameter | parp1 | fa7 | 5ht1b | braf | jak2 |
| --- | --- | --- | --- | --- | --- |
| Beam width $K$ | 128 | 128 | 16 | 128 | 128 |
| Number of rounds $N_\textrm{rounds}$ | 10 | 10 | 8 | 8 | 8 |
| Step size $\sigma$ | 0.25 | 0.5 | 1.0 | 1.0 | 0.5 |

> [!NOTE]
> Reproduced results may differ from those reported, owing to hardware differences (e.g., GPU architecture, CUDA and driver versions) affecting both sampling and docking score computation.


## Citation

```bibtex
@inproceedings{korkmaz2026jsi,
  title     = {Sample Efficient Generative Molecular Optimization with Joint Self-Improvement},
  author    = {Korkmaz, Serra and Izdebski, Adam and Pirnay, Jonathan and M{\o}ller-Larsen, Rasmus and Kmicikiewicz, Michal and Gawade, Pankhil and Pavlov, Maksim and Grimm, Dominik G. and Szczurek, Ewa},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=y7uiomPrHK}
}
```

## References

1. A. Izdebski, J. Olszewski, P. Gawade, K. Koras, S. Korkmaz, V. Rauscher, J. M. Tomczak, and E. Szczurek. Synergistic benefits of joint molecule generation and property prediction. *Transactions on Machine Learning Research*, 2026. [OpenReview](https://openreview.net/forum?id=jnzCOLyGOA).


## Contributing

If something does not work as expected, please [open an issue](https://github.com/szczurek-lab/jsi/issues).

## License

BSD-3-Clause. See [LICENSE](LICENSE).
