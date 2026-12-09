#!/bin/bash
#SBATCH --job-name=hybrid-epoch2
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=hybrid-epoch2-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv-grpo/bin/activate
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Export your Tinker key before submitting}"
export TINKER_API_KEY

run=runs/hybrid-winner-instruction-epoch2
mkdir -p "$run"
exec 9>"$run/.job.lock"
flock -n 9 || { echo "Another hybrid extension is active"; exit 1; }

python -u - <<'PY'
import hashlib
import json
import random
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer
from training import distill_teacher as d

parent = Path("runs/hybrid-winner-instruction")
out = Path("runs/hybrid-winner-instruction-epoch2")
base = d.read(parent / "step-0071.json")
assert base["steps"] == 71 and base["published"] and "/weights/" in base["training_state"]

raw = d.SOURCE.read_bytes()
if hashlib.sha256(raw).hexdigest() != d.HASH:
    raise ValueError("Frozen preference dataset changed")
pairs = json.loads(raw)["pairs"]
teachers = d.read(Path("runs/teacher-distill/teacher_answers.json"))

rows = []
for teacher, pair in zip(teachers, pairs, strict=True):
    if (teacher["task"], teacher["prompt_id"]) != (pair["task"], pair["prompt_id"]):
        raise ValueError("Teacher and preference prompt IDs differ")
    answer = pair["chosen"] if teacher["task"] == "instruction" else teacher["teacher_answer"]
    rows.append({**teacher, "teacher_answer": answer})

fingerprint = d.fingerprint(rows)
if len(rows) != 563 or fingerprint != d.read(parent / "training_input.json")["hash"]:
    raise ValueError("Epoch-two examples differ from the original hybrid training input")

seed = d.SEED + 1
d.pin(out / "config.json", dict(parent_state=base["training_state"], data_hash=fingerprint,
                                 seed=seed, batch_size=d.BATCH, lr=d.LR, target_step=142))
random.Random(seed).shuffle(rows)
renderer = renderers.get_renderer(base["renderer_name"], get_tokenizer(base["base_model"]))
ck = out / "checkpoint.json"
record = d.read(ck) if ck.exists() else base

if record["steps"] < 142 or not record.get("published"):
    service = tinker.ServiceClient()
    client = service.create_training_client_from_state_with_optimizer(record["training_state"]).result()
    for step in range(record["steps"] + 1, 143):
        start = (step - 72) * d.BATCH
        batch = rows[start:start + d.BATCH]
        datums = [d.encode(row, "teacher_answer", renderer)[0] for row in batch]
        client.forward_backward(datums, "cross_entropy").result()
        client.optim_step(tinker.AdamParams(learning_rate=d.LR, eps=1e-8)).result()
        print(f"Hybrid step {step}/142", flush=True)
        if step in (107, 142):
            state = client.save_state(f"hybrid-{step}", ttl_seconds=None).result().path
            record = dict(base_model=base["base_model"], renderer_name=base["renderer_name"],
                          steps=step, training_state=state, published=False)
            d.write_json(ck, record)

    if "checkpoint_path" not in record:
        record["checkpoint_path"] = client.save_weights_for_sampler(
            "hybrid-0142", ttl_seconds=None).result().path
        d.write_json(ck, record)
    try:
        service.create_rest_client().publish_checkpoint_from_tinker_path(
            record["checkpoint_path"]).result()
    except tinker.ConflictError:
        pass
    record["published"] = True
    d.write_json(ck, record)

d.write_json(out / "step-0142.json", record)
PY

if [[ ! -s "$run/extension_results-0142.json" ]]; then
    bash scripts/evaluate_grpo_steps.sh "$run" 142
fi
