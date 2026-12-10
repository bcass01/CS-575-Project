#!/bin/bash
#SBATCH --job-name=hybrid600
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PYTHONHOME PYTHONPATH
: "${TINKER_API_KEY:?Export the key for the distilled checkpoint before submitting}"
export GRPO_APPTAINER_IMAGE="${GRPO_APPTAINER_IMAGE:-/usr/xtmp/$USER/grpo-containers/python311.sif}"
test -r "$GRPO_APPTAINER_IMAGE"
exec .venv/bin/python -u -m training.hybrid_distill "${1:-hybrid}"
