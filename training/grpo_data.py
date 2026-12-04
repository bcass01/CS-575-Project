"""Select fresh training prompts in reproducible order and cache their verified rewards."""

import ast
import hashlib
import itertools
import json
import re

from datasets import load_dataset

from training.data import SOURCES, benchmark_phrases, sft_examples, windows, words
from training.grpo_rewards import code_reward, python_source


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def prompt_id(tokens):
    return hashlib.sha256(" ".join(tokens).encode()).hexdigest()


def code_problem(row):
    if str(row["average_test_score"]) not in {"1", "1.0"}:
        return None
    try:
        tests = json.loads(row["unit_tests"])
        if not isinstance(tests, list) or not 1 <= len(tests) <= 16:
            return None
        if not all(isinstance(t, str) and any(isinstance(node, ast.Assert)
                   for node in ast.walk(ast.parse(t.strip()))) for t in tests):
            return None
        source = python_source(row["output"])
        functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    except (ValueError, TypeError, SyntaxError):
        return None
    if not functions:
        return None
    names = [f.name for f in functions if any(re.search(rf"\b{re.escape(f.name)}\s*\(", t) for t in tests)]
    if not names:
        return None
    return {"prompt": row["input"], "interface": ", ".join(names), "tests": tests}


def problem_from_row(skill, row):
    if skill == "code":
        return code_problem(row)
    if skill == "instruction":
        labels = row["constraints"]
        if labels and all(isinstance(c, str) and c.strip() for c in labels):
            return {"prompt": row["prompt"], "constraints": labels}
        return None
    return {"prompt": row["question"], "gold": row["answer"].rsplit("####", 1)[1].strip()}


def prepare_pool(run, count, sft, renderer, seed, math_min_ops=0, math_max_ops=None):
    path = run / "prompts.json"
    pool = json.loads(path.read_text()) if path.exists() else {
        k: {"offset": 0, "examples": []} for k in SOURCES
    }
    if all(len(part["examples"]) >= count for part in pool.values()):
        return pool
    blocked = benchmark_phrases()
    excluded = run / "sft-prompt-hashes.json"
    if not excluded.exists():
        counts = {source["count"] for source in sft["datasets"].values()}
        if len(counts) != 1:
            raise ValueError("Expected the balanced project SFT baseline")
        examples = sft_examples(renderer, counts.pop(), sft["seed"], sft["max_length"], blocked)
        write_json(excluded, sorted(prompt_id(prompt) for prompt, _ in examples))
    seen = set(json.loads(excluded.read_text()))
    seen.update(p["id"] for part in pool.values() for p in part["examples"])
    for skill, (dataset, config, revision) in SOURCES.items():
        part = pool[skill]
        if len(part["examples"]) >= count:
            continue
        rows = load_dataset(dataset, config, split="train", revision=revision, streaming=True)
        stream = rows.shuffle(seed=seed, buffer_size=1024)
        for row in itertools.islice(stream, part["offset"], None):
            part["offset"] += 1
            if skill == "math":
                # GSM8K annotates intermediate calculations with <<...>>.
                operations = row["answer"].partition("####")[0].count("<<")
                if operations < math_min_ops or (math_max_ops is not None and operations > math_max_ops):
                    continue
            problem = problem_from_row(skill, row)
            if not problem or not problem["prompt"].strip():
                continue
            pid = prompt_id(words(problem["prompt"]))
            tokens = words(json.dumps(list(problem.values()), ensure_ascii=False) + " " + problem["prompt"])
            if pid in seen or any(not phrases.isdisjoint(windows(tokens, n)) for n, phrases in blocked.items()):
                continue
            if renderer.build_generation_prompt(messages(skill, problem)).length > 2048:
                continue
            if skill == "code" and code_reward(python_source(row["output"]), problem["tests"]) != 1:
                continue
            problem["id"] = pid
            part["examples"].append(problem)
            seen.add(pid)
            if len(part["examples"]) % 10 == 0:
                write_json(path, pool)
            if len(part["examples"]) == count:
                break
        if len(part["examples"]) < count:
            raise ValueError(f"Insufficient eligible {skill} training examples")
        write_json(path, pool)
        print(f"{skill}: {count} prompts ready", flush=True)
    return pool


def messages(skill, problem):
    prompt = problem["prompt"]
    if skill == "math":
        prompt += "\nPut the final numeric result on its own line as ANSWER: <number>."
    elif skill == "code":
        prompt += f"\nImplement the Python interface {problem['interface']}. Return a Python code block."
    return [{"role": "user", "content": prompt}]
