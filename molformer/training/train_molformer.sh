#!/bin/bash
#SBATCH --job-name=molformer_train
#SBATCH --output=molformer_%j.out
#SBATCH --error=molformer_%j.err
#SBATCH --partition=booster
#SBATCH --account=hai_1287
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=32

# 1. Activate your conda environment
source ~/miniforge3/etc/profile.d/conda.sh
conda activate /p/scratch/hai_1287/MolTran_CUDA11 

export NCCL_IB_DISABLE=1

srun python train_custom_light.py \
        --device cuda \
        --n_batch 256 \
        --n_head 12 \
        --n_layer 12 \
        --n_embd 768 \
        --max_len 490 \
        --d_dropout 0.2 \
        --lr_start 3e-5 \
        --lr_multiplier 32 \
        --n_workers 24 \
        --max_epochs 50 \
        --gpus 4 \
        --num_nodes 1 \
        --accelerator ddp \
        --num_feats 32 \
        --root_dir . \
        --checkpoint_every 1000 \
        --grad_acc 1 \
        --eval_every 1000 \
        --rotate \
        #--debug \
        --model_arch 'BERT__both_rotate' \
        | tee $HOSTNAME.$(date +%F_%R).log

#python make_vocab.py

#python create_vocab.py
