"""Verified teacher demonstrations for the step-500 GRPO student."""
import argparse
import ast
import fcntl
import json
import math
import random
import re
from pathlib import Path

import tinker
from datasets import load_dataset
from tinker_cookbook import renderers
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.train_and_publish import MODEL, train_batches
from training.data import SOURCES, benchmark_phrases, windows, words
from training.grpo_data import messages, problem_from_row, prompt_id, write_json
from training.grpo_rewards import JUDGE, JUDGE_RENDERER, MalformedJudgeGrade, code_reward, instruction_reward, math_reward, python_source

SEED = 89
LR = 1e-5
BATCH = 16
GRPO = Path("runs/grpo")
GUIDE = {
    "math": "Show a concise worked solution, including the decisive calculation.",
    "code": "Return one Python code block implementing the exact requested interface.",
    "instruction": "Give only the requested response and follow every constraint.",
}
EDGE_GUIDE = (
    "Suggest two distinct NEW edge cases within the stated input domain. "
    "Return only a JSON array of two objects with args (positional JSON list) and "
    "expected (JSON return value). Use only deterministic examples with unambiguous results."
)


def read(path):
    return json.loads(path.read_text())


def cached(path, compute):
    if not path.exists():
        write_json(path, compute())
    return read(path)


def sample(client, renderer, turns, limit=2048):
    params = tinker.SamplingParams(temperature=0, max_tokens=limit, seed=SEED,
                                   stop=renderer.get_stop_sequences())
    seq = client.sample(renderer.build_generation_prompt(turns), 1, params).result().sequences[0]
    if seq.stop_reason == "length" or len(seq.tokens) >= limit:
        return ""
    return renderers.get_text_content(renderer.parse_response(seq.tokens)[0]).strip()


def signature(source, name):
    """Compare public calling conventions, ignoring annotations and function bodies."""
    try:
        funcs = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(funcs) != 1:
            return None
        args = funcs[0].args
        for arg in ast.walk(args):
            if isinstance(arg, ast.arg):
                arg.annotation = None
        return ast.dump(args)
    except (SyntaxError, ValueError):
        return None


def edge_tests(text, name, originals):
    """Turn literal JSON data into assertions; execute only inside the existing sandbox."""
    try:
        cases = json.loads(text)
        if not isinstance(cases, list) or len(cases) != 2:
            return []
        seen = set()
        for statement in originals:
            for call in ast.walk(ast.parse(statement.strip())):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == name:
                    try:
                        seen.add(repr([ast.literal_eval(a) for a in call.args]))
                    except (ValueError, TypeError):
                        pass
        tests = []
        for case in cases:
            args = case["args"]
            if not isinstance(args, list) or repr(args) in seen:
                return []
            seen.add(repr(args))
            tests.append(f"assert {name}(*{args!r}) == {case['expected']!r}")
        return tests
    except (ValueError, KeyError, TypeError, SyntaxError):
        return []


def partition(pid):
    bucket = int(pid[:8], 16) % 10
    return {0: "smoke", 1: "pilot", 2: "validation"}.get(bucket, "train")


def candidates(skill, split, excluded, blocked):
    dataset, config, revision = SOURCES[skill]
    rows = load_dataset(dataset, config, revision=revision, split="train", streaming=True)
    seen = set(excluded)
    for row in rows.shuffle(seed=SEED, buffer_size=1024):
        p = problem_from_row(skill, row)
        if not p:
            continue
        pid = prompt_id(words(p["prompt"]))
        if pid in seen or partition(pid) != split:
            continue
        seen.add(pid)
        if skill == "code":
            name = p["interface"]
            if not name.isidentifier():
                continue
            source = python_source(row["output"])
            sig = signature(source, name)
            if sig is None:
                continue
            func = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
            p.update(reference=source, signature=sig)
            p["prompt"] += f"\nRequired signature: def {name}({ast.unparse(func.args)})."
        tokens = words(json.dumps(p, ensure_ascii=False))
        if any(not phrases.isdisjoint(windows(tokens, n)) for n, phrases in blocked.items()):
            continue
        yield dict(p, id=pid)


def exact_counts_ok(prompt, answer):
    # Direct checks for explicit numeric phrasings. The rubric judge covers other constraints.
    for pattern, count in [
        (r"\bexactly (\d+) words(?=[.!;]|$)", len(answer.split())),
        (r"\bexactly (\d+) bullet points\b", len(re.findall(r"(?m)^\s*[-*•]\s+\S", answer))),
    ]:
        if any(count != int(n) for n in re.findall(pattern, prompt, flags=re.I)):
            return False
    return True


def correct_code(answer, p):
    src = python_source(answer)
    return (signature(src, p["interface"]) == p["signature"]
            and code_reward(src, p["tests"] + p["edge_tests"]) == 1)


def run(mode, out):
    parent = read(GRPO / "step-0500.json")
    if parent["base_model"] != MODEL or parent["steps"] != 500 or not parent["published"]:
        raise ValueError("Expected the published step-500 GRPO manifest")
    settings = dict(mode=mode, parent=parent, teacher=JUDGE, teacher_renderer=JUDGE_RENDERER,
                    sources={k: list(v) for k, v in SOURCES.items()}, seed=SEED, lr=LR, batch=BATCH)
    if mode == "train1500":
        settings["examples"] = {"code": 750, "math": 375, "instruction": 375}
        settings["extra_code_screens"] = 500
    if cached(out / "config.json", lambda: settings) != settings:
        raise ValueError("Run configuration changed; use a fresh run directory")
    if (out / "results.json").exists():
        print(read(out / "results.json"))
        return
    pool = read(GRPO / "prompts.json")
    if any(len(pool[k]["examples"]) < 500 for k in SOURCES):
        raise ValueError("Run from the cluster checkout containing the complete GRPO prompt cache")
    excluded = set(read(GRPO / "sft-prompt-hashes.json"))
    excluded.update(p["id"] for task in pool.values() for p in task["examples"])
    blocked = benchmark_phrases()
    service = tinker.ServiceClient()
    teacher = service.create_sampling_client(base_model=JUDGE).result()
    student = service.create_sampling_client(model_path=parent["checkpoint_path"]).result()
    tr = renderers.get_renderer(JUDGE_RENDERER, get_tokenizer(JUDGE))
    sr = renderers.get_renderer(parent["renderer_name"], get_tokenizer(MODEL))
    audit = out / "audit"
    audit.mkdir(exist_ok=True)

    def collect(skill, split, count, compare=False):
        selected = []
        prioritize = mode == "train1500" and split == "train" and skill == "code"
        extra_screens = 0
        attempts = 0
        print(f"Preparing {count} verified {split}/{skill} examples", flush=True)
        for p in candidates(skill, split, excluded, blocked):
            turns = messages(skill, p)
            if sr.build_generation_prompt(turns).length > 2048:
                continue

            attempts += 1
            if attempts > max(12, 5 * count):
                break

            def evaluate():
                if skill == "code":
                    edge_prompt = json.dumps({"problem": p["prompt"], "existing_tests": p["tests"]})
                    text = sample(teacher, tr, [{"role": "system", "content": EDGE_GUIDE},
                                               {"role": "user", "content": edge_prompt}], 768)
                    extra = edge_tests(text, p["interface"], p["tests"])
                    if not extra or code_reward(p["reference"], p["tests"] + extra) != 1:
                        return {"accepted": False, "reason": "reference or edge cases failed"}
                    p["edge_tests"] = extra
                entry = {"problem": p, "messages": turns}
                if compare or prioritize:
                    answer = sample(student, sr, turns)
                    entry.update(student_answer=answer, student_pass=correct_code(answer, p))
                if prioritize and len(selected) >= count and entry["student_pass"]:
                    return dict(entry, accepted=False)
                if split == "validation":
                    return dict(entry, accepted=True)
                target = sample(teacher, tr, [{"role": "system", "content": GUIDE[skill]}, *turns])
                if skill == "code":
                    passed = correct_code(target, p)
                    if passed:
                        target = f"```python\n{python_source(target).strip()}\n```"
                elif skill == "math":
                    passed = bool(target.partition("ANSWER:")[0].strip()) and math_reward(target, p["gold"]) == 1
                else:
                    try:
                        score, verdict = instruction_reward(teacher, tr, p, target)
                    except MalformedJudgeGrade:
                        return dict(entry, target=target, accepted=False, reason="malformed judge grade")
                    entry["verdict"] = verdict
                    passed = score == 1 and exact_counts_ok(p["prompt"], target)
                output_tokens = words(target)
                if any(not phrases.isdisjoint(windows(output_tokens, n)) for n, phrases in blocked.items()):
                    return dict(entry, accepted=False, reason="benchmark overlap")
                entry.update(target=target, teacher_pass=bool(passed))
                return dict(entry, accepted=bool(passed) or split == "pilot")

            record = cached(audit / f"{split}-{skill}-{p['id']}.json", evaluate)
            if prioritize and len(selected) >= count and "student_pass" in record:
                extra_screens += 1
            if record["accepted"]:
                selected.append(record)
                if len(selected) == count and not prioritize:
                    return selected
                if len(selected) == 1 or len(selected) % 10 == 0:
                    print(f"{split}/{skill}: accepted {len(selected)}/{count} from {attempts}", flush=True)
            if prioritize and extra_screens >= settings["extra_code_screens"]:
                break
        if prioritize and len(selected) >= count:
            # Stable ordering gives teacher-verified student misses first priority.
            chosen = sorted(selected, key=lambda row: row["student_pass"])[:count]
            selection = {"selected": count, "student_misses": sum(not r["student_pass"] for r in chosen),
                         "extra_screens": extra_screens, "prompt_ids": [r["problem"]["id"] for r in chosen]}
            write_json(out / "code-selection.json", selection)
            print(f"Selected {count} code targets including {selection['student_misses']} student misses", flush=True)
            return chosen
        raise RuntimeError(f"{split}/{skill}: collected {len(selected)}/{count}; review {audit}")

    if mode == "pilot":
        pairs = collect("code", "pilot", 50, compare=True)
        result = {"prompts": len(pairs), "teacher_pass": sum(r["teacher_pass"] for r in pairs),
                  "student_pass": sum(r["student_pass"] for r in pairs),
                  "teacher_only": sum(r["teacher_pass"] and not r["student_pass"] for r in pairs),
                  "student_only": sum(r["student_pass"] and not r["teacher_pass"] for r in pairs)}
    else:
        smoke = mode == "smoke"
        # Reserve validation BEFORE generating any training targets, including in smoke mode.
        validation = collect("code", "validation", 1 if smoke else 100, compare=True)
        quotas = {"code": 1, "math": 1, "instruction": 1} if smoke else {"code": 200, "math": 50, "instruction": 50}
        if mode == "train1500":
            quotas = settings["examples"]
        split = "smoke" if smoke else "train"
        examples = [r for skill, count in quotas.items() for r in collect(skill, split, count)]
        random.Random(SEED).shuffle(examples)
        def fit():
            n = math.ceil(len(examples) / BATCH)
            progress = out / "progress.json"
            if progress.exists():
                state = read(progress)
                start = state["steps"]
                client = service.create_training_client_from_state_with_optimizer(state["training_state"]).result()
            else:
                start = 0
                client = service.create_training_client_from_state(parent["training_state"]).result()

            def batches(first, last):
                for i in range(first * BATCH, last * BATCH, BATCH):
                    yield [conversation_to_datum(r["messages"] + [{"role": "assistant", "content": r["target"]}],
                                                 sr, max_length=None) for r in examples[i:i+BATCH]]

            for first in range(start, n, 20):
                last = min(first + 20, n)
                train_batches(client, batches(first, last), last - first, LR)
                if last < n:
                    saved = client.save_state(f"distill-{mode}-{last}", ttl_seconds=None).result().path
                    write_json(progress, {"steps": last, "training_state": saved})
                    print(f"Saved distillation update {last}/{n}", flush=True)
            return {"steps": n, "examples": quotas, "base_model": MODEL, "renderer_name": parent["renderer_name"],
                    "training_state": client.save_state(f"distill-{mode}", ttl_seconds=None).result().path,
                    "checkpoint_path": client.save_weights_for_sampler(f"distill-{mode}", ttl_seconds=None).result().path}
        ckpt = cached(out / "checkpoint.json", fit)
        if not ckpt.get("published"):
            service.create_rest_client().publish_checkpoint_from_tinker_path(ckpt["checkpoint_path"]).result()
            ckpt["published"] = True
            write_json(out / "checkpoint.json", ckpt)
        new = service.create_sampling_client(model_path=ckpt["checkpoint_path"]).result()
        after = []
        for row in validation:
            def assess():
                answer = sample(new, sr, row["messages"])
                return {"answer": answer, "pass": correct_code(answer, row["problem"])}
            after.append(cached(audit / f"post-{row['problem']['id']}.json", assess)["pass"])
        result = dict(ckpt, validation_count=len(after), before=sum(r["student_pass"] for r in validation),
                      after=sum(after))
    write_json(out / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "pilot", "train", "train1500"])
    args = parser.parse_args()
    out = Path("runs") / f"distill-{args.mode}"
    if args.mode == "train1500":
        out = Path("runs/distill-train1500-c750-m375-i375")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.mode, out)


if __name__ == "__main__":
    main()
