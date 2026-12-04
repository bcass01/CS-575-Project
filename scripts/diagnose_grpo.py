"""Audit saved GRPO rewards. Run from the project root with python -m scripts.diagnose_grpo."""
import argparse
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path


def bucket(rewards):
    if min(rewards) != max(rewards):
        return "mixed"
    return {0: "zero", 1: "perfect"}.get(rewards[0], "partial")


def summary(records):
    print("Steps        Task           Groups   All 0   All 1   Tied partial   Mixed")
    for start, end in [(1, 150), (151, 300), (301, 500), (1, 500)]:
        period = [r for r in records if start <= r["step"] <= end]
        if not period:
            continue
        for task in ("instruction", "math", "code"):
            counts = Counter()
            for record in period:
                rewards = record["groups"][task]["rewards"]
                if len(rewards) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in rewards):
                    raise ValueError(f"Invalid {task} rewards at step {record['step']}")
                counts[bucket(rewards)] += 1
            print(f"{start:3}-{end:<3}      {task:12} {len(period):6} {counts['zero']:7}"
                  f" {counts['perfect']:7} {counts['partial']:14} {counts['mixed']:7}"
                  f" ({counts['mixed'] / len(period):.0%})")


def audit_code(records, pool, sample_size, seed):
    from training.grpo_rewards import code_reward, python_source

    by_id = {p["id"]: p for p in pool["code"]["examples"]}
    eligible = [r for r in records if len(by_id[r["groups"]["code"]["prompt_id"]]["tests"]) >= 2]
    rng = random.Random(seed)
    counts = Counter()
    for r in rng.sample(eligible, min(sample_size, len(eligible))):
        group = r["groups"]["code"]
        tests = by_id[group["prompt_id"]]["tests"]
        subset = rng.sample(tests, len(tests) // 2)
        full = group["rewards"]
        half = [code_reward(python_source(a), subset) for a in group["answers"]]
        counts["groups"] += 1
        if len(half) != 4:
            raise ValueError(f"Missing answers at step {r['step']}")
        for h, f in zip(half, full):
            counts["subset perfect"] += h == 1
            counts["lost perfect"] += h == 1 and f < 1
        for i, j in itertools.combinations(range(4), 2):
            counts["subset ties"] += half[i] == half[j]
            counts["ties broken"] += half[i] == half[j] and full[i] != full[j]
            counts["strict reversals"] += (half[i]-half[j]) * (full[i]-full[j]) < 0
    print(f"Test coverage probe: {counts['groups']} sampled groups of {len(eligible)} eligible; seed {seed}")
    print(f"Subset-perfect answers failing the full suite: {counts['lost perfect']}/{counts['subset perfect']}")
    print(f"Subset-tied answer pairs separated by the full suite: {counts['ties broken']}/{counts['subset ties']}")
    print(f"Strict ranking reversals: {counts['strict reversals']}/{6 * counts['groups']} total pairs")

    # Independent, spec-derived checks for four known OpenCodeInstruct smoke prompts.
    # Expected values are computed with simple oracles on newly chosen valid inputs.
    cases = {
        "dde457d62": [([-9, None, 0, -12, -9],), ([0, None, 0, None],)],
        "54a938805": [("0700-12-31",), ("0701-01-01",)],
        "f49de1315": [([10**9, 1, 0, 0, 1],), ([9, 9, 9, 9],)],
        "d78330322": [("12.30.401-rc.1+z",), ("0.10.20+local.1",)],
    }
    oracles = {
        "dde457d62": lambda xs: min((x for x in xs if x is not None and x != 0), default=None),
        "54a938805": lambda date: (int(date[:4]) + 99) // 100,
        "f49de1315": lambda xs: xs.index(min(xs)),
        "d78330322": lambda v: [int(n) for n in v.split("+")[0].split("-")[0].split(".")],
    }
    probes = lost = perfect = broken = tied = 0
    for r in records:
        group = r["groups"]["code"]
        prefix = group["prompt_id"][:9]
        if prefix not in cases:
            continue
        problem = by_id[group["prompt_id"]]
        name = problem["interface"]
        tests = [f"assert {name}(*{args!r}) == {oracles[prefix](*args)!r}" for args in cases[prefix]]
        old = group["rewards"]
        extra = [code_reward(python_source(a), tests) for a in group["answers"]]
        probes += 1
        perfect += old.count(1)
        lost += sum(a == 1 and b < 1 for a, b in zip(old, extra))
        for i, j in itertools.combinations(range(4), 2):
            tied += old[i] == old[j]
            broken += old[i] == old[j] and extra[i] != extra[j]
    print(f"Fresh edge cases: {probes} smoke prompts, two new assertions each")
    print(f"Originally perfect answers failing new cases: {lost}/{perfect}")
    print(f"Original tied pairs separated by new cases: {broken}/{tied}")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/grpo"))
    parser.add_argument("--code-sample", type=int, default=0)
    args = parser.parse_args()
    records = [json.loads(p.read_text()) for p in sorted((args.run / "logs").glob("*.json"))]
    if not records:
        parser.error("No step logs found")
    steps = [r["step"] for r in records]
    if len(set(steps)) != len(steps) or min(steps) < 1 or max(steps) > 500:
        parser.error("Expected unique steps in the range 1–500")
    print(f"Loaded {len(records)}/500 steps (first {min(steps)}, last {max(steps)})")
    summary(records)
    if args.code_sample:
        if args.code_sample < 0:
            parser.error("--code-sample must be nonnegative")
        audit_code(records, json.loads((args.run / "prompts.json").read_text()), args.code_sample, 73)


if __name__ == "__main__":
    main()
