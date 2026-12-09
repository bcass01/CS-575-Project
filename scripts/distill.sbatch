#!/bin/bash
#SBATCH --job-name=distill
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PYTHONHOME PYTHONPATH
source .venv/bin/activate
: "${TINKER_API_KEY:?Export the Tinker key for the step-500 state before submitting}"
export GRPO_APPTAINER_IMAGE="${GRPO_APPTAINER_IMAGE:-/usr/xtmp/$USER/grpo-containers/python311.sif}"
test -r "$GRPO_APPTAINER_IMAGE"
mode=${1:-smoke}
if [[ "$mode" != train1500 ]]; then
  trap '' USR1
  exec python -m training.distill "$mode"
fi

# Schedule a successor only as this allocation approaches its wall limit.
continuations=${2:-3}
continue_run() {
  if (( continuations > 0 )) && [[ ! -f runs/distill-train1500-c750-m375-i375/results.json ]]; then
    sbatch --dependency="afterany:$SLURM_JOB_ID" scripts/distill.sbatch "$mode" "$((continuations - 1))"
  fi
}
trap continue_run USR1
python -u -m training.distill "$mode" &
runner=$!
while true; do
  status=0
  wait "$runner" || status=$?
  if (( status != 138 )) || ! kill -0 "$runner" 2>/dev/null; then
    exit "$status"
  fi
done
