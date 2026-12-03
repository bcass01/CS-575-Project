#!/usr/bin/env bash
# Run from the repository root, with the venv and Tinker credentials active.
set -euo pipefail
run_dir=${1:?Usage: bash scripts/share_sft.sh RUN_DIR RELEASE_TAG}
tag=${2:?Missing GitHub Release tag}
manifest="$run_dir/checkpoint.json"
results="$run_dir/sft_results.json"

assets=("$manifest")
if [[ -f "$results" ]]; then
  assets+=("$results")
fi
state=$(python - "${assets[@]}" <<'PY'
import json
import sys
from pathlib import Path

checkpoint = json.loads(Path(sys.argv[1]).read_text())
if len(sys.argv) == 3:
    results = json.loads(Path(sys.argv[2]).read_text())
    counts = {"ifeval": 541, "math500": 500, "mbpp": 257}
    if results["checkpoint_path"] != checkpoint["checkpoint_path"]:
        sys.exit("The evaluation belongs to a different checkpoint.")
    for task, count in counts.items():
        result = results.get(task, {})
        if len(result.get("samples", [])) != count:
            detail = result.get("error", "missing samples")
            sys.exit(f"Incomplete {task} evaluation ({detail}). Retry it before sharing the scores.")
print(checkpoint["training_state"])
PY
)

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tinker checkpoint download "$state" --output "$work/export"
tar -czf "$work/sft-weights.tar.gz" -C "$work/export" .
gh release create "$tag" --target "$(git rev-parse HEAD)" --title "$tag" \
  --notes "Multi-task SFT adapter for Qwen/Qwen3.5-9B-Base. See checkpoint.json for the Tinker path and training settings." \
  "$work/sft-weights.tar.gz" "${assets[@]}"
