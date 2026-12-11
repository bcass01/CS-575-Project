#!/bin/bash -l
#SBATCH --job-name=hybrid355-grpo
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=hybrid355-grpo-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
source .venv-grpo/bin/activate
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Export your Tinker key before submitting}"
export TINKER_API_KEY
command -v apptainer >/dev/null || module load apptainer
digest=$(python -c 'from training.grpo_rewards import IMAGE; print(IMAGE.split("@sha256:")[1])')
export GRPO_APPTAINER_IMAGE="${GRPO_APPTAINER_IMAGE:-$PWD/runs/python-$digest.sif}"
[[ -r "$GRPO_APPTAINER_IMAGE" ]] || { echo "Missing code grader image: $GRPO_APPTAINER_IMAGE"; exit 1; }

out=runs/hybrid-fresh355-grpo-control
mkdir -p "$out"

python - "$out" <<'PY'
import json
import sys
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text())

out = Path(sys.argv[1])
base = read("runs/sft-bernie/checkpoint.json")
parent = read("runs/hybrid-extension-fresh/step-0355.json")
if parent["steps"] != 355 or not parent["published"]:
    raise ValueError("Expected the published step-355 parent")
for key, kind in [("training_state", "weights"), ("checkpoint_path", "sampler_weights")]:
    if not parent[key].endswith(f"/{kind}/hybrid-fresh-355"):
        raise ValueError(f"Unexpected parent {key}: {parent[key]}")
if any(parent[k] != base[k] for k in ("renderer_name", "base_model")):
    raise ValueError("Parent and SFT data preparation settings disagree")
manifest = {k: base[k] for k in ("datasets", "seed", "max_length")}
if any(v["split"] != "train" for v in manifest["datasets"].values()):
    raise ValueError("Expected training splits")
manifest.update({k: parent[k] for k in ("training_state", "checkpoint_path", "published",
                                         "renderer_name", "base_model", "steps")})
dest = out / "hybrid-parent.json"
if dest.exists() and read(dest) != manifest:
    raise ValueError("Run directory already has a different parent")
if not dest.exists():
    if (out / "checkpoint.json").exists() or (out / "config.json").exists():
        raise ValueError("Existing run in directory without parent metadata")
    dest.write_text(json.dumps(manifest, indent=2) + "\n")
print("GRPO starting weights:", manifest["training_state"], flush=True)
PY

python -u -m training.grpo --sft "$out/hybrid-parent.json" --run-dir "$out" \
    --steps 500 --prompts-per-task 1 --replacements 0 --math-min-ops 0 \
    --math-tokens 1024 --code-tokens 1024
bash scripts/evaluate_grpo_steps.sh "$out" 500
