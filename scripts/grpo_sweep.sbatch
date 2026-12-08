#!/bin/bash -l
#SBATCH --job-name=grpo-sweep
#SBATCH --partition=compsci
#SBATCH --array=0-3%2
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=grpo-sweep-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this file with sbatch from the project root}"
source .venv-grpo/bin/activate
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Export your Tinker API key before submitting}"
export TINKER_API_KEY
command -v apptainer >/dev/null || module load apptainer
digest=$(python -c 'from training.grpo_rewards import IMAGE; print(IMAGE.split("@sha256:")[1])')
export GRPO_APPTAINER_IMAGE="${GRPO_APPTAINER_IMAGE:-$PWD/runs/python-$digest.sif}"
[[ -r "$GRPO_APPTAINER_IMAGE" ]] || { echo "Missing pilot grader image: $GRPO_APPTAINER_IMAGE"; exit 1; }

target=${1:-150}
case "$target" in 50|150|300|500) ;; *) echo "Choose cumulative target 50, 150, 300, or 500"; exit 2;; esac
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) run=runs/grpo-control; prompts=1; replacements=0; min_ops=0 ;;
  1) run=runs/grpo-batch-only; prompts=4; replacements=0; min_ops=0 ;;
  2) run=runs/grpo-bernie-pilot; prompts=4; replacements=2; min_ops=0 ;;
  3) run=runs/grpo-harder-math; prompts=4; replacements=2; min_ops=3 ;;
  *) exit 2 ;;
esac
# Split long runs at common measured endpoints. Resubmission skips published work.
for step in 50 150 300 500; do
    (( step <= target )) || break
    tag=$(printf '%04d' "$step")
    manifest="$run/step-$tag.json"
    if ! python - "$manifest" "$step" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    sys.exit(1)
d = json.loads(p.read_text())
sys.exit(0 if d.get("published") and d.get("steps") == int(sys.argv[2]) and d.get("checkpoint_path") else 1)
PY
    then
        python -u -m training.grpo --sft runs/sft-bernie/checkpoint.json \
          --run-dir "$run" --steps "$step" --prompts-per-task "$prompts" \
          --replacements "$replacements" --math-min-ops "$min_ops"
    fi
    result="$run/extension_results-$tag.json"
    if [[ ! -s "$result" ]]; then
        bash scripts/evaluate_grpo_steps.sh "$run" "$step"
    fi
    python - "$run" "$step" "$result" <<'PY'
import json, sys
from pathlib import Path
run, step, result = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
data = json.loads(result.read_text())
manifest = json.loads((run / f"step-{step:04}.json").read_text())
assert data["checkpoint_path"] == manifest["checkpoint_path"]
tokens = 0
for i in range(1, step + 1):
    tasks = json.loads((run / "diagnostics" / f"{i:04}.json").read_text())["tasks"]
    tokens += sum(stats["sampled_tokens"] for stats in tasks.values())
print(f"{run.name} step {step}, cumulative student tokens {tokens:,}")
for task, key in [("ifeval","google/IFEval/final_acc"), ("math500","math500/accuracy"), ("mbpp","mbpp/accuracy")]:
    print(f"  {task}: {data[task]['metrics'][key]:.2%}")
PY
done
