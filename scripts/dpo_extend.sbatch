#!/bin/bash
#SBATCH --job-name=offline-ext
#SBATCH --partition=compsci
#SBATCH --array=0-1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=pref-ext-%A_%a.out
set -eu
cd "$SLURM_SUBMIT_DIR"
source .venv-grpo/bin/activate
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Export your key before submitting}"
export TINKER_API_KEY
modes=(dpo winners)
mode=${modes[$SLURM_ARRAY_TASK_ID]}
python -m unittest discover -s tests -p test_offline_dpo.py
python -u -m training.offline_preferences "$mode" --epochs 5

run="runs/preference-$mode"

for step in 142 213 355; do
    tag=$(printf '%04d' "$step")
    if [ -s "$run/extension_results-$tag.json" ]; then
        echo "Skipping existing evaluation: $step"
    else
        bash scripts/evaluate_grpo_steps.sh "$run" "$step"
    fi
done
