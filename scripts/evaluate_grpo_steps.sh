#!/usr/bin/env bash
set -eu
run_dir=${1:-runs/grpo-batched}
shift || true
if [ "$#" -eq 0 ]; then set -- 150 300 500; fi
for step in "$@"; do
    tag=$(printf '%04d' "$step")
    path=$(python -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["published"]; print(d["checkpoint_path"])' "$run_dir/step-$tag.json")
    result="$run_dir/extension_results-$tag.json"
    temp=$(mktemp "$run_dir/.evaluation-$tag-XXXXXX")
    trap 'rm -f "$temp"' EXIT
    python -m evaluation.eval_all --checkpoint_path "$path" --output_path "$temp"
    python - "$temp" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
for task, count, key in [('ifeval',541,'google/IFEval/final_acc'),('math500',500,'math500/accuracy'),('mbpp',257,'mbpp/accuracy')]:
    rows = data[task]['samples']
    if len(rows) != count or len({row['id'] for row in rows}) != count or not 0 <= data[task]['metrics'][key] <= 1:
        raise ValueError(f'Incomplete evaluation for {task}')
PY
    mv "$temp" "$result"
done
