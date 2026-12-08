#!/bin/bash
#SBATCH --job-name=offline-pref
#SBATCH --partition=compsci
#SBATCH --array=0-1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --output=pref-%A_%a.out
set -eu
cd "$SLURM_SUBMIT_DIR"
source .venv-grpo/bin/activate
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Export your key before submitting}"
export TINKER_API_KEY
modes=(dpo winners)
mode=${modes[$SLURM_ARRAY_TASK_ID]}
python -m unittest discover -s tests -p test_offline_dpo.py
python -u -m training.offline_preferences "$mode"
run="runs/preference-$mode"
steps=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["steps"])' "$run/checkpoint.json")
bash scripts/evaluate_grpo_steps.sh "$run" "$steps"
