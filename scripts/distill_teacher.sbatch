#!/bin/bash -l
#SBATCH --job-name=teacher-distill
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=teacher-distill-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source .venv-grpo/bin/activate
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Export your key before submitting}"
export TINKER_API_KEY
command -v apptainer >/dev/null || module load apptainer
digest=$(python -c 'from training.grpo_rewards import IMAGE; print(IMAGE.split("@sha256:")[1])')
export GRPO_APPTAINER_IMAGE="${GRPO_APPTAINER_IMAGE:-$PWD/runs/python-$digest.sif}"
[[ -r "$GRPO_APPTAINER_IMAGE" ]] || { echo "Missing grader image: $GRPO_APPTAINER_IMAGE"; exit 1; }
run=runs/teacher-distill
mkdir -p "$run"
exec 9>"$run/.job.lock"
flock -n 9 || { echo "Another distillation job is active"; exit 1; }
python -u -m training.distill_teacher
if [[ ! -s "$run/extension_results-0071.json" ]]; then
    bash scripts/evaluate_grpo_steps.sh "$run" 71
fi
python - "$run/extension_results-0071.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    results = json.load(f)
for task, key in (("ifeval", "google/IFEval/final_acc"), ("math500", "math500/accuracy"), ("mbpp", "mbpp/accuracy")):
    print(f"{task}: {results[task]['metrics'][key]:.2%}")
PY
