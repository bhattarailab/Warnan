#!/bin/bash
#SBATCH --job-name=nepali-gemma4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh

GPUS_PER_NODE=${GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    exec torchrun --standalone --nnodes=1 --nproc_per_node="${GPUS_PER_NODE}" train.py "$@"
fi

MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

echo "job ${SLURM_JOB_ID} | nodes ${SLURM_NNODES} | gpus/node ${GPUS_PER_NODE} | master ${MASTER_ADDR}:${MASTER_PORT}"
echo "args: $*"

srun --ntasks-per-node=1 --gpu-bind=none \
    torchrun \
    --nnodes="${SLURM_NNODES}" \
    --nproc_per_node="${GPUS_PER_NODE}" \
    --rdzv_id="${SLURM_JOB_ID}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    train.py "$@"
