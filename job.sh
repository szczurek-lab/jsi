#!/bin/bash -x
#SBATCH --account=hai_1287
#SBATCH --nodes=1
#SBATCH --partition=booster
#SBATCH --gres=gpu:1
#SBATCH --output=job.out
#SBATCH --time=1:00:00

source ~/miniforge3/etc/profile.d/conda.sh
conda activate /p/scratch/hai_1287/hyformer

# 2. Install NVCC compiler into your Conda environment via pip
pip install nvidia-cuda-nvcc-cu12

# 3. Set CUDA_HOME to point to your Conda environment's bin folder
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH

# 4. Verify nvcc is now available
nvcc --version
# sh scratch/train.sh
#nvidia-smi
export TORCH_CUDA_ARCH_LIST="8.0"

# 3. Limit CPU compilation jobs to 4 cores (prevents Out-Of-Memory build kills)
export MAX_JOBS=4


# 4. Install ninja and flash-attn
pip install ninja
pip install flash-attn --no-build-isolation
