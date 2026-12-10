"""Continue the distilled student on fresh verified teacher and student demonstrations."""
import argparse
import fcntl
import hashlib
import json
import math
import random
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.train_and_publish import train_batches
from training.data import benchmark_phrases, windows, words
from training.distill import (BATCH, EDGE_GUIDE, GRPO, GUIDE, LR, SEED, cached, candidates,
                             correct_code, edge_tests, exact_counts_ok, read, sample)
from training.grpo_data import messages, write_json
from training.grpo_rewards import (JUDGE, JUDGE_RENDERER, MalformedJudgeGrade, code_reward,
                                   instruction_reward, math_reward, python_source)
from training.math_code_pilot import DISTILL, parent

ROOT = Path("runs/distill-hybrid600")
QUOTAS = {"code": 300, "math": 150, "instruction": 150}
EPOCHS = 3
CODE500_ROOT = Path("runs/distill-hybrid500-c350-m75-i75")
CODE500_QUOTAS = {"code": 350, "math": 75, "instruction": 75}


def exclusions():
    ids = set(read(GRPO / "sft-prompt-hashes.json"))
    pool = read(GRPO / "prompts.json")
    for skill in QUOTAS:
        if len(pool[skill]["examples"]) < 500:
            raise ValueError("Use Duke's full GRPO cache")
        ids.update(p["id"] for p in pool[skill]["examples"])
    audits = list((DISTILL / "audit").glob("train-*.json"))
    if len(audits) < 1500:
        raise ValueError("Missing the original distillation audit")
    ids.update(p.stem.rsplit("-", 1)[-1] for p in audits)
    pilot = read(Path("runs/grpo-math-code-pilot/prompts.json"))
    for skill in ("code", "math"):
        ids.update(p["id"] for p in pilot[skill]["examples"])
    # candidates(..., "train") already excludes the smoke, pilot and validation partitions.
    return ids


def demonstration(skill, p, teacher, student, tr, sr, blocked):
    turns = messages(skill, p)
    def clean(answer):
        tokens = words(answer)
        return bool(answer.strip()) and all(phrases.isdisjoint(windows(tokens, n)) for n, phrases in blocked.items())

    if skill == "code":
        request = json.dumps({"problem": p["prompt"], "existing_tests": p["tests"]})
        proposed = sample(teacher, tr, [{"role": "system", "content": EDGE_GUIDE},
                                       {"role": "user", "content": request}], 768)
        p["edge_tests"] = edge_tests(proposed, p["interface"], p["tests"])
        if not p["edge_tests"] or code_reward(p["reference"], p["tests"] + p["edge_tests"]) != 1:
            return None

    teacher_turns = [{"role": "system", "content": GUIDE[skill]}, *turns]
    target = sample(teacher, tr, teacher_turns)
    if not clean(target):
        return None
    row = dict(id=p["id"], task=skill, messages=turns, source="teacher")
    if skill == "instruction":
        def grade(answer):
            if not clean(answer) or not exact_counts_ok(p["prompt"], answer):
                return 0
            return instruction_reward(teacher, tr, p, answer)[0]

        student_answer = sample(student, sr, turns)
        try:
            ts, ss = grade(target), grade(student_answer)
            if max(ts, ss) < 1:
                return None
            if ss >= ts:
                row.update(source="student", student_target=student_answer)
            if ts < 1:
                # Same-prompt control needs a verified teacher target as well.
                target = sample(teacher, tr, teacher_turns + [
                    {"role": "assistant", "content": target},
                    {"role": "user", "content": "Revise your answer to satisfy every original constraint."}])
                if grade(target) < 1:
                    return None
        except MalformedJudgeGrade:
            return None
        row.update(teacher_score=ts, student_score=ss)
    else:
        def correct(answer):
            if skill == "code":
                return correct_code(answer, p)
            return bool(answer) and math_reward(answer, p["gold"]) == 1
        if not correct(target):
            return None
        if skill == "math" and not target.partition("ANSWER:")[0].strip():
            return None
        row["correction"] = not correct(sample(student, sr, turns))
        if skill == "code":
            target = f"```python\n{python_source(target).strip()}\n```"
    return dict(row, teacher_target=target)


def collect(service, sr, initial, root, quotas, continuation):
    excluded = exclusions()
    if continuation:
        excluded.update(row["id"] for row in read(ROOT / "examples.json"))
        excluded.update(p.stem.rsplit("-", 1)[-1] for p in (ROOT / "audit").glob("*.json"))
    blocked = benchmark_phrases()
    tr = renderers.get_renderer(JUDGE_RENDERER, get_tokenizer(JUDGE))
    teacher = service.create_sampling_client(base_model=JUDGE).result()
    student = service.create_sampling_client(model_path=initial["checkpoint_path"]).result()
    audit = root / "audit"
    audit.mkdir(exist_ok=True)
    selected = []
    for skill, count in quotas.items():
        rows = []
        attempts = 0
        for p in candidates(skill, "train", excluded, blocked):
            if sr.build_generation_prompt(messages(skill, p)).length > 2048:
                continue
            row = cached(audit / f"{skill}-{p['id']}.json",
                         lambda: demonstration(skill, p, teacher, student, tr, sr, blocked))
            attempts += 1
            if row:
                rows.append(row)
            if attempts % 25 == 0:
                print(f"{skill}: {len(rows)} verified from {attempts} candidates", flush=True)
            # Search beyond the quota for student misses, with a bounded screening cost.
            if len(rows) >= (count if skill == "instruction" else 2 * count) or attempts >= 5 * count:
                break
        if len(rows) < count:
            raise ValueError(f"Insufficient verified {skill} targets: {len(rows)}/{count}")
        rows.sort(key=lambda r: r.get("correction", False), reverse=True)
        chosen = rows[:count]
        excluded.update(r["id"] for r in chosen)
        selected.extend(chosen)
    return selected


def run(arm):
    continuation = arm == "code500"
    root, quotas, epochs = ROOT, QUOTAS, EPOCHS
    if continuation:
        root, quotas, epochs = CODE500_ROOT, CODE500_QUOTAS, 1
        initial = read(ROOT / "hybrid" / "step-0114.json")
        if initial["steps"] != 114 or not initial["published"]:
            raise ValueError("Expected the published hybrid step-114 checkpoint")
        source = dict(parent=initial, examples=quotas, epochs=epochs)
        if cached(root / "source.json", lambda: source) != source:
            raise ValueError("Continuation inputs changed")
    else:
        initial = parent()
    sr = renderers.get_renderer(initial["renderer_name"], get_tokenizer(initial["base_model"]))
    service = tinker.ServiceClient()
    rows = cached(root / "examples.json", lambda: collect(service, sr, initial, root, quotas, continuation))
    out = root / arm
    out.mkdir(exist_ok=True)
    settings = dict(arm=arm, parent=initial, teacher=JUDGE, examples=quotas, epochs=epochs,
                    batch=BATCH, lr=LR, seed=SEED,
                    data_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                    corrections={s: sum(r.get("correction", False) for r in rows if r["task"] == s)
                                 for s in ("code", "math")},
                    student_instruction_winners=sum(r["source"] == "student" for r in rows))
    if cached(out / "config.json", lambda: settings) != settings:
        raise ValueError("Run configuration changed")
    if (out / "results.json").exists():
        print(read(out / "results.json"))
        return
    latest = out / "checkpoint.json"
    state = read(latest) if latest.exists() else None
    client = (service.create_training_client_from_state_with_optimizer(state["training_state"]) if state
              else service.create_training_client_from_state(initial["training_state"])).result()
    per_epoch = math.ceil(len(rows) / BATCH)
    for epoch in range(1, epochs + 1):
        end = epoch * per_epoch
        manifest = out / f"step-{end:04}.json"
        if manifest.exists() and read(manifest)["published"]:
            continue
        order = rows.copy()
        random.Random(SEED + epoch).shuffle(order)
        start = state["steps"] if state else 0
        if start < end:
            def batches():
                for step in range(start, end):
                    offset = (step % per_epoch) * BATCH
                    batch = []
                    for r in order[offset:offset+BATCH]:
                        target = r["teacher_target"] if arm == "teacher" else r.get("student_target", r["teacher_target"])
                        batch.append(conversation_to_datum(r["messages"] + [{"role": "assistant", "content": target}],
                                                           sr, max_length=None))
                    yield batch
            train_batches(client, batches(), end-start, LR)
            name = f"{arm}-{end:04}"
            state = dict(base_model=initial["base_model"], renderer_name=initial["renderer_name"], steps=end,
                         training_state=client.save_state(name, ttl_seconds=None).result().path,
                         checkpoint_path=client.save_weights_for_sampler(name, ttl_seconds=None).result().path,
                         published=False)
            write_json(latest, state)
        try:
            service.create_rest_client().publish_checkpoint_from_tinker_path(state["checkpoint_path"]).result()
        except tinker.ConflictError:
            pass
        state["published"] = True
        write_json(latest, state)
        write_json(manifest, state)
        print(f"Published step {end}: {state['checkpoint_path']}", flush=True)
    write_json(out / "results.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("hybrid", "teacher", "code500"))
    args = parser.parse_args()
    root = CODE500_ROOT if args.arm == "code500" else ROOT
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.arm)
