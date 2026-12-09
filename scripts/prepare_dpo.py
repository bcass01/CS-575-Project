"""Freeze one preference pair per distinct training prompt from the four GRPO sweeps."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

RUNS = ("grpo-control", "grpo-batch-only", "grpo-bernie-pilot", "grpo-harder-math")
TASKS = ("instruction", "math", "code")


def read(path):
    return json.loads(path.read_text())


def pair(entry, skill):
    answers, rewards = entry["answers"], entry["rewards"]
    capped = entry["at_limit"]
    if not len(answers) == len(rewards) == len(capped) == 4:
        raise ValueError("Expected four aligned rollouts")
    for reward in rewards:
        if not isinstance(reward, (float, int)) or not math.isfinite(reward) or not 0 <= reward <= 1:
            raise ValueError(f"Invalid reward: {reward!r}")
    ok = [i for i in range(4) if answers[i].strip() and not capped[i]]
    if len(ok) < 2:
        return None
    hi = max(ok, key=rewards.__getitem__)
    lo = min(ok, key=rewards.__getitem__)
    if rewards[hi] - rewards[lo] < 0.5 or (skill != "instruction" and rewards[hi] != 1):
        return None
    if answers[hi].strip() == answers[lo].strip():
        return None
    return dict(chosen=answers[hi], rejected=answers[lo], high=rewards[hi], low=rewards[lo])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--out", type=Path, default=Path("runs/preference-data/pairs.json"))
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} already exists; use a new --out for a different snapshot")
    sft = read(Path("runs/sft-bernie/checkpoint.json"))
    selected, seen = {}, {k: set() for k in TASKS}
    for name in RUNS:
        run = Path("runs") / name
        if read(run / "config.json")["reference"] != sft["checkpoint_path"]:
            raise ValueError(f"{run}: wrong SFT reference")
        pool = read(run / "prompts.json")
        index = {k: {x["id"]: x for x in pool[k]["examples"]} for k in TASKS}
        for step in range(1, args.steps + 1):
            log = read(run / "logs" / f"{step:04}.json")
            if log["step"] != step:
                raise ValueError(f"{run}: step mismatch at {step}")
            for task in TASKS:
                for entry in log["attempts"][task]:
                    pid = entry["prompt_id"]
                    problem = index[task][pid]
                    seen[task].add(pid)
                    candidate = pair(entry, task)
                    if candidate is None:
                        continue
                    key = (task, pid)
                    gap = candidate["high"] - candidate["low"]
                    if key in selected and gap <= selected[key]["high"] - selected[key]["low"]:
                        continue
                    selected[key] = dict(task=task, prompt_id=pid, problem=problem,
                                         run=name, step=step, **candidate)
    counts = Counter(r["task"] for r in selected.values())
    for task in TASKS:
        print(f"{task}: {counts[task]} unique usable / {len(seen[task])} unique attempted prompts")
    if any(counts[t] == 0 for t in TASKS):
        raise ValueError("Missing a task; inspect the audit before training")
    data = dict(sft_state=sft["training_state"], reference=sft["checkpoint_path"],
                steps_per_source=args.steps, pairs=[selected[k] for k in sorted(selected)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False, mode="w") as tmp:
        json.dump(data, tmp, ensure_ascii=False)
    try:
        os.link(tmp.name, args.out)
    finally:
        os.unlink(tmp.name)
    print(f"Frozen {len(selected)} pairs: {args.out}; sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
