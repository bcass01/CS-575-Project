"""Train one GRPO policy on three single-turn tasks using hosted Tinker."""

import argparse
import fcntl
import json
import math
import time
from pathlib import Path

import numpy as np
import tinker
import torch
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.train_and_publish import MODEL
from training.data import SOURCES
from training.grpo_data import messages, prepare_pool, write_json
from training.grpo_rewards import (
    IMAGE, JUDGE, JUDGE_RENDERER, RUBRIC, code_reward, instruction_reward, math_reward, python_source,
)
from training.vendor.verl_grpo import compute_grpo_outcome_advantage

GROUP = 4
SEED = 73
MAX_TOKENS = 1024
LR = 1e-5
BETA = 0.001
CLIP = 0.2


def collect(step, pool, policy, reference, judge, renderer, judge_renderer, slots=None):
    pending = {}
    for i, (slot, skill, index) in enumerate(slots or [(s, s, step - 1) for s in SOURCES]):
        problem = pool[skill]["examples"][index]
        prompt = renderer.build_generation_prompt(messages(skill, problem))
        # A single seed with num_samples=4 can duplicate the same completion.
        # Submit individual draws concurrently with independent, repeatable seeds.
        futures = []
        for j in range(GROUP):
            seed = SEED + (len(SOURCES) * step + i) * GROUP + j
            params = tinker.SamplingParams(max_tokens=MAX_TOKENS, temperature=1, top_p=1,
                                           seed=seed, stop=renderer.get_stop_sequences())
            futures.append(policy.sample(prompt, 1, params))
        pending[slot] = (skill, problem, prompt, futures)

    samples, audit = [], {}
    for slot, (skill, problem, prompt, futures) in pending.items():
        group = [f.result().sequences[0] for f in futures]
        rewards, judgments, answers = [], [], []
        for seq in group:
            if not seq.tokens or seq.logprobs is None or len(seq.tokens) != len(seq.logprobs):
                raise ValueError("Sampler omitted tokens or behavior-policy log probabilities")
            if not np.isfinite(seq.logprobs).all():
                raise ValueError("Non-finite behavior-policy log probabilities")
            full = prompt.to_ints() + list(seq.tokens)
            ref = reference.compute_logprobs(tinker.ModelInput.from_ints(full),
                                             prompt_logprobs_last_n=len(seq.tokens))
            answer = renderers.get_text_content(renderer.parse_response(seq.tokens)[0])
            if skill == "math":
                reward = math_reward(answer, problem["gold"])
            elif skill == "code":
                reward = code_reward(python_source(answer), problem["tests"])
            else:
                reward, judgment = instruction_reward(judge, judge_renderer, problem, answer)
                judgments.append(judgment)
            rewards.append(reward)
            answers.append(answer)
            samples.append((full, seq.logprobs, ref, reward))
        audit[slot] = {"prompt_id": problem["id"], "rewards": rewards, "answers": answers}
        if judgments:
            audit[slot]["judge_verdicts"] = judgments
    return samples, audit


def update(client, samples):
    # The upstream estimator accepts token rewards. One terminal score per answer
    # is sufficient here; we broadcast its scalar advantage onto response tokens below.
    scores = torch.tensor([s[3] for s in samples], dtype=torch.float32).reshape(-1, 1)
    groups = np.repeat(np.arange(len(samples) // GROUP), GROUP)
    advantages, _ = compute_grpo_outcome_advantage(scores, torch.ones_like(scores), groups)
    token_count = sum(len(old) for _, old, _, _ in samples)
    policy_data, kl_data = [], []
    for (full, old, ref_future, _), advantage in zip(samples, advantages.flatten(), strict=True):
        ref = ref_future.result()[-len(old):]
        if len(ref) != len(old) or any(v is None or not math.isfinite(v) for v in ref):
            raise ValueError("Missing frozen SFT reference log probabilities")
        prefix = len(full) - len(old) - 1
        inputs = tinker.ModelInput.from_ints(full[:-1])
        targets = full[1:]
        policy_data.append(tinker.Datum(model_input=inputs, loss_fn_inputs={
            "target_tokens": targets, "logprobs": [0.0] * prefix + list(old),
            "advantages": [0.0] * prefix + [advantage.item() / token_count] * len(old),
        }))
        kl_data.append(tinker.Datum(model_input=inputs, loss_fn_inputs={
            "target_tokens": targets, "reference": torch.tensor(ref, dtype=torch.float32),
        }))

    def kl_loss(data, current):
        terms = []
        for datum, logp in zip(data, current, strict=True):
            ref = datum.loss_fn_inputs["reference"].to_torch()
            delta = (ref - logp[-len(ref):]).clamp(-20, 20)
            terms.append((delta.expm1() - delta).clamp(max=10).sum())
        mean_kl = torch.stack(terms).sum() / token_count
        return BETA * mean_kl, {"reference_kl": mean_kl.item()}

    # Both backward passes accumulate into the same optimizer update. Tinker's
    # PPO loss sums over tokens, hence the shared response-token denominator.
    clip = {"clip_low_threshold": 1 - CLIP, "clip_high_threshold": 1 + CLIP}
    policy = client.forward_backward(policy_data, "ppo", clip).result()
    reference = client.forward_backward_custom(kl_data, kl_loss).result()
    optimizer = client.optim_step(tinker.AdamParams(learning_rate=LR, eps=1e-8)).result()
    return token_count, {"ppo": policy.metrics, "kl": reference.metrics, "optimizer": optimizer.metrics}


def persist(run, record):
    write_json(run / f"step-{record['steps']:04}.json", record)
    write_json(run / "checkpoint.json", record)


def publish(run, record, client, service):
    name = f"grpo-{record['steps']:04}"
    if "checkpoint_path" not in record:
        record["checkpoint_path"] = client.save_weights_for_sampler(name, ttl_seconds=None).result().path
        persist(run, record)
    try:
        service.create_rest_client().publish_checkpoint_from_tinker_path(record["checkpoint_path"]).result()
    except tinker.ConflictError:  # Already published, e.g. interrupted after the remote call.
        pass
    record["published"] = True
    persist(run, record)
    print(f"Published step {record['steps']}: {record['checkpoint_path']}", flush=True)


def train(args):
    run = args.run_dir
    sft = json.loads(args.sft.read_text())
    if sft["base_model"] != MODEL or not sft["published"]:
        raise ValueError("Expected a published Qwen project SFT checkpoint")
    config = {
        "base_model": MODEL, "renderer_name": sft["renderer_name"], "sft_state": sft["training_state"],
        "reference": sft["checkpoint_path"], "judge": JUDGE, "judge_renderer": JUDGE_RENDERER,
        "rubric": RUBRIC, "code_image": IMAGE, "group_size": GROUP, "seed": SEED,
        "independent_rollout_seeds": True, "lr": LR, "clip": CLIP, "kl_coef": BETA, "max_new_tokens": MAX_TOKENS,
        "sources": sft["datasets"], "sft_seed": sft["seed"], "sft_max_length": sft["max_length"],
    }
    if args.math_code_pilot:
        from training import math_code_pilot as pilot
        sft = pilot.parent()
        config.update(sft_state=sft["training_state"], reference=sft["checkpoint_path"],
                      judge=None, judge_renderer=None, rubric=None, prompts_per_update={"code": 2, "math": 1})
    config_path = run / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run configuration changed. Choose a fresh --run-dir.")
    write_json(config_path, config)
    latest = run / "checkpoint.json"
    record = json.loads(latest.read_text()) if latest.exists() else None
    start = record["steps"] if record else 0
    if start > args.steps:
        raise ValueError(f"Already at step {start}; --steps is the cumulative target")
    if start == args.steps and record["published"] and (not args.math_code_pilot or (run / "validation.json").exists()):
        print(f"Already finished: {record['checkpoint_path']}")
        return
    renderer = renderers.get_renderer(sft["renderer_name"], get_tokenizer(MODEL))
    pool = (pilot.prepare(run, renderer) if args.math_code_pilot
            else prepare_pool(run, args.steps, sft, renderer, SEED))
    if args.prepare_only:
        return
    judge_renderer = None if args.math_code_pilot else renderers.get_renderer(JUDGE_RENDERER, get_tokenizer(JUDGE))
    service = tinker.ServiceClient()
    if record:
        client = service.create_training_client_from_state_with_optimizer(record["training_state"]).result()
        if not record["published"] and record["publish_requested"]:
            publish(run, record, client, service)
    else:
        client = service.create_training_client_from_state(sft["training_state"]).result()
    if start == args.steps:
        if not record["published"]:
            publish(run, record, client, service)
        if args.math_code_pilot and start == 50:
            pilot.validate(run, pool, service, renderer, record, sft)
        return
    reference = service.create_sampling_client(model_path=sft["checkpoint_path"]).result()
    judge = None if args.math_code_pilot else service.create_sampling_client(base_model=JUDGE).result()
    logs = run / "logs"
    logs.mkdir(exist_ok=True)
    for step in range(start + 1, args.steps + 1):
        before = time.monotonic()
        sampler = client.save_weights_and_get_sampling_client().result()
        slots = pilot.slots(step) if args.math_code_pilot else None
        samples, audit = collect(step, pool, sampler, reference, judge, renderer, judge_renderer, slots)
        tokens, metrics = update(client, samples)
        rewards = {k: v["rewards"] for k, v in audit.items()}
        diagnostics = {}
        if args.math_code_pilot:
            mixed = {skill: sum(len(set(rewards[k])) > 1 for k, task, _ in slots if task == skill) / n
                     for skill, n in (("code", 2), ("math", 1))}
            diagnostics["mixed_group_fraction"] = mixed
            print(f"Step {step} mixed group fractions: {mixed}", flush=True)
        write_json(logs / f"{step:04}.json", {
            **diagnostics, "step": step, "groups": audit, "response_tokens": tokens,
            "seconds": time.monotonic() - before, "metrics": metrics,
        })
        distinct = {k: len(set(v["answers"])) for k, v in audit.items()}
        print(f"Step {step}/{args.steps} | rewards {rewards} | distinct answers {distinct} | tokens {tokens}",
              flush=True)
        milestone = step in {10, 150, 300, 500, args.steps}
        if milestone or step % 25 == 0:
            name = f"grpo-{step:04}"
            path = client.save_state(name, ttl_seconds=None).result().path
            record = {"base_model": MODEL, "renderer_name": sft["renderer_name"], "steps": step,
                      "training_state": path, "published": False, "publish_requested": milestone}
            persist(run, record)
            if milestone:
                publish(run, record, client, service)

    if args.math_code_pilot and args.steps == 50:
        pilot.validate(run, pool, service, renderer, record, sft)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10, help="Cumulative optimizer step target")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--sft", type=Path, default=Path("runs/sft/checkpoint.json"))
    parser.add_argument("--prepare-only", action="store_true", help="Prepare prompts without a Tinker call")
    parser.add_argument("--math-code-pilot", action="store_true", help="Continue from the distilled checkpoint")
    args = parser.parse_args()
    if args.run_dir is None:
        args.run_dir = Path("runs/grpo-math-code-pilot" if args.math_code_pilot else "runs/grpo")
    if args.math_code_pilot and args.steps > 50:
        parser.error("The pilot supports at most 50 updates")
    if args.steps < 1:
        parser.error("--steps must be positive")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A GRPO process already owns {args.run_dir}")
        train(args)


if __name__ == "__main__":
    main()
