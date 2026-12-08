#!/bin/bash -l
#SBATCH --partition=compsci
#SBATCH --job-name=grpo-pilot
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=08:00:00

set -eu
cd "$SLURM_SUBMIT_DIR"
source .venv-grpo/bin/activate
python -m training.grpo --help | grep -q -- '--prompts-per-task' || { echo "Experimental trainer or dependencies missing"; exit 1; }
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Load your Tinker key before submitting or use the project .env}"
export TINKER_API_KEY
command -v apptainer >/dev/null || module load apptainer
if [[ -z ${GRPO_APPTAINER_IMAGE:-} ]]; then
    image=$(python -c 'from training.grpo_rewards import IMAGE; print(IMAGE)')
    export GRPO_APPTAINER_IMAGE="$PWD/runs/python-${image##*@sha256:}.sif"
    if [[ ! -f "$GRPO_APPTAINER_IMAGE" ]]; then
        tmp="$GRPO_APPTAINER_IMAGE.$SLURM_JOB_ID.sif"
        trap 'rm -f "$tmp"' EXIT
        apptainer pull "$tmp" "docker://docker.io/library/python@${image#*@}"
        mv "$tmp" "$GRPO_APPTAINER_IMAGE"
    fi
fi
python -c 'from training.grpo_rewards import code_reward; assert code_reward("def inc(x): return x+1", ["assert inc(1)==2", "assert inc(1)==3"]) == 0.5'
if [[ ! -d runs/sft-bernie ]]; then
    python -u -m training.sft --run-dir runs/sft-bernie || exit 1
fi
python -u -m training.grpo --sft runs/sft-bernie/checkpoint.json --steps 10 --run-dir runs/grpo-bernie-pilot
