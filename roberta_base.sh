#!/bin/bash
#SBATCH --account=hai_1287
#SBATCH --job-name=fact-tox21
#SBATCH --partition=booster
#SBATCH --nodes=2
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=logs/fact_%j.out
#SBATCH --error=logs/fact_%j.err

# --- 1. Environment Setup ---
source ~/miniforge3/etc/profile.d/conda.sh
conda activate /p/scratch/hai_1287/hyformer

# Create log directory if it doesn't exist
mkdir -p logs

rm -f optuna_study.db

echo "Job started on $(date)"
echo "Running across $SLURM_NTASKS tasks on 8 GPUs..."

# 2. Run the script distributed across all allocated GPUs using srun
srun python fact.py

echo "Job finished on $(date)"
