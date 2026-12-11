#!/bin/bash
#SBATCH --job-name=nepali-pretokenize
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=2s00G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh

python -m nepalilm.pretokenize --preprocessing_num_workers "${SLURM_CPUS_PER_TASK:-32}" "$@"
