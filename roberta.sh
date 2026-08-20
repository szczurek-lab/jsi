#!/bin/bash
#SBATCH --account=hai_1287
#SBATCH --job-name=roberta-pretrain
#SBATCH --partition=booster
#SBATCH --nodes=2                   # 2 Nodes = 8 GPUs total
#SBATCH --gres=gpu:4                # 4 x NVIDIA A100 GPUs per node
#SBATCH --ntasks-per-node=1         # 1 launcher task per node
#SBATCH --cpus-per-task=32          # 32 CPU cores per task
#SBATCH --output=job_%j.out
#SBATCH --error=job_%j.err
#SBATCH --time=24:00:00

# --- 1. Environment Setup ---
source ~/miniforge3/etc/profile.d/conda.sh
conda activate /p/scratch/hai_1287/hyformer

export PYTHONUNBUFFERED=1
export TORCH_CPP_LOG_LEVEL=ERROR

# --- 2. Network & Socket Fixes ---
export GLOO_FORCE_IPV4=1

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500

export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# --- 3. Offline Mode & Threading Optimizations ---
export WANDB_MODE=offline

export GPUS_PER_NODE=4
export NUM_PROCESSES=$((SLURM_NNODES * GPUS_PER_NODE))
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK / GPUS_PER_NODE))

# --- 4. Execute Training via Accelerate ---
# Note: Note the backslash in \$SLURM_NODEID inside srun bash -c
srun bash -c "accelerate launch \
    --num_machines $SLURM_NNODES \
    --num_processes $NUM_PROCESSES \
    --machine_rank \$SLURM_NODEID \
    --main_process_ip $MASTER_ADDR \
    --main_process_port $MASTER_PORT \
    --dynamo_backend no \
    --mixed_precision bf16 \
    roberta.py"
