#!/bin/bash
#SBATCH --job-name=hybrid-sft
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=hybrid-sft-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv-grpo/bin/activate
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Export your Tinker key before submitting}"
export TINKER_API_KEY

run=runs/hybrid-winner-instruction
mkdir -p "$run"
exec 9>"$run/.job.lock"
flock -n 9 || { echo "Another hybrid job is active"; exit 1; }

python -u - <<'PY'
from collections import Counter
from pathlib import Path
import hashlib
import json
import tinker
from training import distill_teacher as d

raw = d.SOURCE.read_bytes()
if hashlib.sha256(raw).hexdigest() != d.HASH:
    raise ValueError("Frozen preference dataset changed")
prefs = json.loads(raw)
sft = d.read(Path("runs/sft-bernie/checkpoint.json"))
if (prefs["sft_state"], prefs["reference"]) != (sft["training_state"], sft["checkpoint_path"]):
    raise ValueError("Dataset and SFT checkpoint differ")

teacher_dir = Path("runs/teacher-distill")
teacher = d.read(teacher_dir / "teacher_answers.json")
if d.fingerprint(teacher) != d.read(teacher_dir / "training_input.json")["hash"]:
    raise ValueError("Teacher answers differ from the completed distillation run")

pairs = prefs["pairs"]
def key(row):
    return row["task"], row["prompt_id"]

if len(teacher) != 563 or [key(r) for r in teacher] != [key(r) for r in pairs]:
    raise ValueError("Expected the same 563 prompts in the original training order")

rows = []
for row, pair in zip(teacher, pairs, strict=True):
    answer = pair["chosen"] if row["task"] == "instruction" else row["teacher_answer"]
    if not answer.strip():
        raise ValueError(f"Empty answer for {key(row)}")
    rows.append({**row, "teacher_answer": answer})

counts = Counter(r["task"] for r in rows)
print("Hybrid training examples:", dict(counts), flush=True)
d.ROOT = Path("runs/hybrid-winner-instruction")
d.pin(d.ROOT / "config.json", {
    "instruction": "student winner", "math": "teacher", "code": "teacher",
    "sft_state": sft["training_state"], "preference_sha256": d.HASH,
    "batch_size": d.BATCH, "learning_rate": d.LR, "seed": d.SEED, "epochs": 1,
})
d.train(tinker.ServiceClient(), rows, sft)
PY

if [[ ! -s "$run/extension_results-0071.json" ]]; then
    bash scripts/evaluate_grpo_steps.sh "$run" 71
fi
