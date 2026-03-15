#!/bin/bash
#SBATCH --job-name=torch-mgpu-test
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:10:00

set -euo pipefail

# Optional: load cluster modules here.
# module load cuda/12.1

# Activate your environment before running.
source ~/miniconda3/etc/profile.d/conda.sh
conda activate posttrain 

echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "GPUs on node:"
nvidia-smi -L || true

# Slurm sets SLURM_GPUS_ON_NODE on many clusters. Fallback to 4 if unavailable.
GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-4}"

torchrun \
  --standalone \
  --nnodes=1 \
  --nproc_per_node="${GPUS_PER_NODE}" \
  train.py
