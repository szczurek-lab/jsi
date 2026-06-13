#!/bin/bash -x
#SBATCH --account=hai_1287
#SBATCH --nodes=4
#SBATCH --partition=booster
#SBATCH --gres=gpu:4
#SBATCH --output=job.out
#SBATCH --time=08:00:00

source ~/miniforge3/etc/profile.d/conda.sh
conda activate /p/scratch/hai_1287/hyformer
sh scratch/train.sh

