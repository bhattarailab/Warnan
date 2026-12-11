#!/bin/bash
#SBATCH --job-name=nepali-dedup
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source scripts/env.sh

python -m nepalilm.dedup --workers "${SLURM_CPUS_PER_TASK:-0}" "$@"
