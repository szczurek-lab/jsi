# Sample Efficient Generative Molecular Optimization with Joint Self-Improvement

[![arXiv](https://img.shields.io/badge/arXiv-2602.10984-b31b1b.svg)](https://arxiv.org/abs/2602.10984)
[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/) <!-- TODO: link to the NeurIPS page -->
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Official implementation of *Sample Efficient Generative Molecular Optimization with Joint Self-Improvement*.

## Abstract
Generative molecular optimization aims to design molecules with properties surpassing those of existing compounds. However, evaluating candidate molecules is expensive, so sample efficiency, i.e., generating optimized molecules within a fixed evaluation budget, is essential. Moreover, in the offline setting, where a surrogate model approximates candidate evaluation, sample inefficiency compounds with surrogate error, further limiting performance. 

To address these challenges, we introduce **Joint Self-Improvement (JSI)**, a framework for sample-efficient online and offline molecular optimization. JSI combines (i) a joint generative-predictive model trained via a joint likelihood-based loss, which aligns molecule generation and surrogate modeling, and (ii) inference-time self-improvement, which iteratively biases the generative component of the joint model toward higher-scoring molecules using direct objective evaluations in the online setting and the predictive component in the offline setting. 

Experiments across docking score optimization, in both online and offline settings, as well as antimicrobial peptide optimization, demonstrate that JSI outperforms state-of-the-art methods under limited evaluation budgets.

<!-- TODO: add the main figure from the paper, e.g. <img src="assets/overview.png" alt="JSI overview" width="700"> -->

## Installation

Install the project environment using [mamba](https://mamba.readthedocs.io/en/latest/installation.html):

```bash
# install core requirements only
setup_env.sh
```
```bash
# custom environment location
setup_env.sh --prefix /custom/path/to/env
```
```bash
# extra dependencies, e.g. notebooks and GPU docking
setup_env.sh --extra notebook --extra docking-gpu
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

Pretrained checkpoints: TODO. We use Hyformer [21] as the backbone for JSI, pretrained on ZINC250K [57].


### Online molecular optimization

To reproduce the results for a given target protein for the online molecular optimization (`parp1`, `fa7`, `5ht1b`, `braf` or `jak2`) and seed (`0`–`9`), run:

```bash
SEED=0
TARGET_PROTEIN=braf
ORACLE_BUDGET=3000
REWARD_WEIGHTS=1,1,1  

# Best hyperparameters (see table below)
BEAM_WIDTH=16
ADVANTAGE_CONSTANT=1.75
NUM_ROUNDS=12
HIT_THRESHOLD=15

# Fixed parameters TODO: hide and make default in the final script
TEMPERATURE=0.9
TOP_K=0
MAX_LENGTH=128
NORMALIZE_ADVANTAGE_VALUE=True
MIN_NUCLEUS_TOP_P=1.0
FINETUNE_AUGMENTATIONS=5
NUM_WORKERS=1

export QUICKVINA2_GPU_BINARY=/full/path/to/QuickVina2-GPU-2-1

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
    --temperature ${TEMPERATURE} \
    --top-k ${TOP_K} \
    --max-length ${MAX_LENGTH} \
    --normalize-advantage-value ${NORMALIZE_ADVANTAGE_VALUE} \
    --min-nucleus-top-p ${MIN_NUCLEUS_TOP_P} \
    --finetune-augmentations ${FINETUNE_AUGMENTATIONS} \
    --num-workers ${NUM_WORKERS}
```

Hyperparameters used across the online optimization experiment:

| Hyperparameter | parp1 | fa7 | 5ht1b | braf | jak2 |
| --- | --- | --- | --- | --- | --- |
| Beam width $K$ | 16 | 16 | 32 | 16 | 16 |
| Number of rounds $N_\textrm{rounds}$ | 10 | 14 | 10 | 12 | 10 |
| Step size $\sigma$ | 1.5 | 1.5 | 0.75 | 1.75 | 1.5 |
| Hit threshold (new hits before fine-tuning) | 10 | 4 | 10 | 15 | 15 |

The run writes its results to `--output-dir`: `solutions.json` lists the evaluated molecules with their docking score, SA, QED and Tanimoto similarity to the training set, and `generation_validity_stats.json` holds the invalid rate and the number of hits and novel hits. 

> [!NOTE]
> Reproduced results may differ from those reported, owing to hardware differences (e.g., GPU architecture, CUDA and driver versions) affecting both sampling and docking score computation. 


### Offline molecular optimization

Docking score optimization in the offline setting, evaluated by hit ratio (%, ↑). We report the mean and standard deviation (in parentheses) over 10 random seeds, each paired with a distinct offline dataset, and mark the best method in **bold**. The oracle budget is 3000 evaluations, of which 1500 are used to construct the offline dataset.

| Method | parp1 | fa7 | 5ht1b | braf | jak2 |
| --- | --- | --- | --- | --- | --- |
| GraphGA | 29.631 (20.478) | 0.913 (0.942) | 73.875 (4.945) | 3.340 (4.056) | 28.912 (14.910) | 0.689 (0.057) |
| REINVENT | 2.686 (0.612) | 0.813 (0.252) | 19.653 (0.937) | 0.693 (0.204) | 4.020 (0.616) |
| SATURN | 6.319 (0.845) | 0.733 (0.270) | 32.287 (1.687) | 1.927 (0.353) | 7.667 (1.279) |
| GeneticGFN | 8.893 (1.532) | 0.767 (0.252) | 56.910 (2.730) | 2.760 (0.907) | 10.693 (1.927) |
| RaM | 38.373 (5.196) | 5.712 (5.382) | 62.932 (9.472) | 10.732 (4.771) | 33.189 (7.850) |
| **JSI (ours)** | **45.628 (11.653)** | **5.831 (2.040)** | **76.940 (4.442)** | **21.637 (4.607)** | **42.001 (4.344)** |

 
To reproduce the above results for a given target protein (`parp1`, `fa7`, `5ht1b`, `braf` or `jak2`) and seed (`0`–`9`), run:

```bash
SEED=0
TARGET_PROTEIN=braf
ORACLE_BUDGET=3000

# Best hyperparameters (see table below)
BEAM_WIDTH=128
ADVANTAGE_CONSTANT=1.0
NUM_ROUNDS=8

# Fixed sampling parameters TODO: hide and make default in the final script
TEMPERATURE=0.9
TOP_K=0
NUM_SELF_IMPROVEMENT_ROUNDS=1
NORMALIZE_ADVANTAGE_VALUE=True
MIN_NUCLEUS_TOP_P=1.0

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
    --temperature ${TEMPERATURE} \
    --top-k ${TOP_K} \
    --num-self-improvement-rounds ${NUM_SELF_IMPROVEMENT_ROUNDS} \
    --normalize-advantage-value ${NORMALIZE_ADVANTAGE_VALUE} \
    --min-nucleus-top-p ${MIN_NUCLEUS_TOP_P}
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

## License

BSD-3-Clause. See [LICENSE](LICENSE).
