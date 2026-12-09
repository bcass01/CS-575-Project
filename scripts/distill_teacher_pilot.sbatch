#!/bin/bash
#SBATCH --job-name=teacher-pilot
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:45:00
#SBATCH --output=teacher-pilot-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source .venv-grpo/bin/activate
if [[ -z ${TINKER_API_KEY:-} && -f .env ]]; then source .env; fi
: "${TINKER_API_KEY:?Export your Tinker key before submitting}"
export TINKER_API_KEY

python -u - <<'PY'
import hashlib
import json
import os
import random
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from training.grpo_data import messages
from training.grpo_rewards import JUDGE, JUDGE_RENDERER

source = Path("runs/preference-data/pairs.json")
raw = source.read_bytes()
digest = hashlib.sha256(raw).hexdigest()
if digest != "55676bea3898ca32e52a12fa1ee85381bb587cd70d1296ae22e84d0d877eca43":
    raise ValueError("Preference data differs from the frozen DPO dataset.")

rows = json.loads(raw)["pairs"]
rng = random.Random(73)
selected = []
for task in ("instruction", "math", "code"):
    candidates = sorted(
        (row for row in rows if row["task"] == task),
        key=lambda row: row["prompt_id"],
    )
    selected.extend(rng.sample(candidates, 2))

out = Path("runs/teacher-pilot") / os.environ["SLURM_JOB_ID"]
out.mkdir(parents=True, exist_ok=False)
renderer = renderers.get_renderer(JUDGE_RENDERER, get_tokenizer(JUDGE))
service = tinker.ServiceClient()
teacher = service.create_sampling_client(base_model=JUDGE).result()

print(f"Teacher: {JUDGE} | renderer: {JUDGE_RENDERER} | output: {out}")
with (out / "responses.jsonl").open("x") as f:
    for index, row in enumerate(selected):
        chat = messages(row["task"], row["problem"])
        prompt = renderer.build_generation_prompt(chat)
        seed = 73 + index
        params = tinker.SamplingParams(
            max_tokens=2048, temperature=0.0, top_p=1.0, seed=seed,
            stop=renderer.get_stop_sequences(),
        )
        seq = teacher.sample(prompt, 1, params).result().sequences[0]
        message, _ = renderer.parse_response(seq.tokens)
        answer = renderers.get_text_content(message)
        record = {
            "task": row["task"], "prompt_id": row["prompt_id"],
            "prompt": chat[-1]["content"], "teacher_answer": answer,
            "student_winner": row["chosen"], "teacher": JUDGE,
            "renderer": JUDGE_RENDERER, "source_sha256": digest,
            "tokens": len(seq.tokens), "at_limit": len(seq.tokens) >= 2048,
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        print(f"{index + 1}/6 {row['task']} | {len(seq.tokens)} tokens | "
              f"at_limit={record['at_limit']} | nonempty={bool(answer.strip())}")
PY
