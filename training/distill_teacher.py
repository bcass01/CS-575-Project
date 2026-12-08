"""One matched epoch of teacher-response distillation on the frozen preference prompts."""
import fcntl
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from training.grpo_data import messages, write_json
from training.grpo_rewards import JUDGE, JUDGE_RENDERER, code_reward, math_reward, python_source
from training.offline_preferences import encode

ROOT = Path("runs/teacher-distill")
SOURCE = Path("runs/preference-data/pairs.json")
HASH = "55676bea3898ca32e52a12fa1ee85381bb587cd70d1296ae22e84d0d877eca43"
BATCH = 8
SEED = 73
LR = 1e-5
LIMITS = (2048, 4096, 8192)


def read(path):
    return json.loads(path.read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pin(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Experiment inputs changed: {path}")
    write_json(path, value)


def freeze(service, rows):
    renderer = renderers.get_renderer(JUDGE_RENDERER, get_tokenizer(JUDGE))
    teacher = service.create_sampling_client(base_model=JUDGE).result()
    frozen = []
    scores = defaultdict(list)
    tokens = Counter()
    flags = Counter()
    for index, row in enumerate(rows, 1):
        task, problem = row["task"], row["problem"]
        folder = ROOT / "answers" / task / row["prompt_id"]
        folder.mkdir(parents=True, exist_ok=True)
        for limit in LIMITS:
            path = folder / f"{limit}.json"
            if path.exists():
                record = read(path)
            else:
                prompt = renderer.build_generation_prompt(messages(task, problem))
                params = tinker.SamplingParams(max_tokens=limit, temperature=0, top_p=1,
                                               seed=SEED + index, stop=renderer.get_stop_sequences())
                seq = teacher.sample(prompt, 1, params).result().sequences[0]
                answer = renderers.get_text_content(renderer.parse_response(seq.tokens)[0])
                record = dict(answer=answer, tokens=len(seq.tokens),
                              at_limit=len(seq.tokens) >= limit or getattr(seq, "stop_reason", "") == "length")
                write_json(path, record)
            if record["answer"].strip() and not record["at_limit"]:
                break
            flags[task] += 1
        else:
            raise ValueError(f"No complete teacher answer after {LIMITS}: {folder}")
        answer = record["answer"]
        if task in ("math", "code"):
            score_path = folder / "score.json"
            if not score_path.exists():
                score = (math_reward(answer, problem["gold"]) if task == "math"
                         else code_reward(python_source(answer), problem["tests"]))
                write_json(score_path, score)
            scores[task].append(read(score_path))
        frozen.append(dict(task=task, prompt_id=row["prompt_id"], problem=problem,
                           teacher_answer=answer))
        tokens[task] += record["tokens"]
        print(f"Teacher data {index}/{len(rows)} | {task} | {record['tokens']} tokens", flush=True)
    summary = dict(examples=dict(Counter(r["task"] for r in rows)), teacher_tokens=dict(tokens),
                   incomplete_attempts=dict(flags),
                   mean_training_reward={task: sum(values)/len(values) for task, values in scores.items()})
    write_json(ROOT / "teacher_diagnostics.json", summary)
    print(json.dumps(summary, indent=2))
    return frozen


def train(service, rows, sft):
    pin(ROOT / "training_input.json", dict(hash=fingerprint(rows), count=len(rows)))
    random.Random(SEED).shuffle(rows)
    renderer = renderers.get_renderer(sft["renderer_name"], get_tokenizer(sft["base_model"]))
    path = ROOT / "checkpoint.json"
    record = read(path) if path.exists() else {}
    steps = (len(rows) + BATCH - 1) // BATCH
    if not record.get("published"):
        if record:
            client = service.create_training_client_from_state_with_optimizer(record["training_state"]).result()
        else:
            client = service.create_training_client_from_state(sft["training_state"]).result()
        for step in range(record.get("steps", 0) + 1, steps + 1):
            batch = rows[(step-1)*BATCH:step*BATCH]
            datums = [encode(row, "teacher_answer", renderer)[0] for row in batch]
            client.forward_backward(datums, "cross_entropy").result()
            client.optim_step(tinker.AdamParams(learning_rate=LR, eps=1e-8)).result()
            print(f"Distillation step {step}/{steps}", flush=True)
            if step in (36, steps):
                state = client.save_state(f"teacher-{step}", ttl_seconds=None).result().path
                record = dict(base_model=sft["base_model"], renderer_name=sft["renderer_name"],
                              steps=step, training_state=state, published=False)
                write_json(path, record)
        if "checkpoint_path" not in record:
            record["checkpoint_path"] = client.save_weights_for_sampler("teacher-0071", ttl_seconds=None).result().path
            write_json(path, record)
        try:
            service.create_rest_client().publish_checkpoint_from_tinker_path(record["checkpoint_path"]).result()
        except tinker.ConflictError:
            pass
        record["published"] = True
        write_json(path, record)
    write_json(ROOT / f"step-{steps:04}.json", record)


def main():
    raw = SOURCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASH:
        raise ValueError("Unexpected preference dataset")
    data = json.loads(raw)
    sft = read(Path("runs/sft-bernie/checkpoint.json"))
    if (data["sft_state"], data["reference"]) != (sft["training_state"], sft["checkpoint_path"]):
        raise ValueError("Preference dataset and SFT checkpoint differ")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pin(ROOT / "config.json", dict(dataset=HASH, sft_state=data["sft_state"], teacher=JUDGE,
            teacher_renderer=JUDGE_RENDERER, temperature=0, token_limits=list(LIMITS), seed=SEED,
            batch_size=BATCH, learning_rate=LR, epochs=1))
        service = tinker.ServiceClient()
        dataset = ROOT / "teacher_answers.json"
        if not dataset.exists():
            write_json(dataset, freeze(service, data["pairs"]))
        train(service, read(dataset), sft)


if __name__ == "__main__":
    main()
