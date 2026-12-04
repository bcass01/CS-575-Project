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


def collect(step, pool, policy, reference, judge, renderer, judge_renderer,
            skills=None, token_limits=None):
    pending = {}
    for i, skill in enumerate(SOURCES):
        if skills is not None and skill not in skills:
            continue
        limit = token_limits[skill] if token_limits else MAX_TOKENS
        problem = pool[skill]["examples"][step - 1]
        prompt = renderer.build_generation_prompt(messages(skill, problem))
        # A single seed with num_samples=4 can duplicate the same completion.
        # Submit individual draws concurrently with independent, repeatable seeds.
        futures = []
        for j in range(GROUP):
            seed = SEED + (len(SOURCES) * step + i) * GROUP + j
            params = tinker.SamplingParams(max_tokens=limit, temperature=1, top_p=1,
                                           seed=seed, stop=renderer.get_stop_sequences())
            futures.append(policy.sample(prompt, 1, params))
        pending[skill] = (problem, prompt, futures)

    samples, audit = [], {}
    for skill, (problem, prompt, futures) in pending.items():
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
        audit[skill] = {"prompt_id": problem["id"], "rewards": rewards, "answers": answers}
        audit[skill]["lengths"] = [len(seq.tokens) for seq in group]
        audit[skill]["at_limit"] = [n == (token_limits[skill] if token_limits else MAX_TOKENS)
                                    for n in audit[skill]["lengths"]]
        if judgments:
            audit[skill]["judge_verdicts"] = judgments
    return samples, audit


def collect_batch(step, pool, clients, prompts, replacements, limits):
    """Reserve disjoint prompt indices per step so resuming needs no sampler cursor."""
    width = prompts + replacements
    start = (step - 1) * width
    kept = {skill: [] for skill in SOURCES}
    tied = {skill: [] for skill in SOURCES}
    attempts = {skill: [] for skill in SOURCES}
    for offset in range(width):
        active = [skill for skill in SOURCES if len(kept[skill]) < prompts]
        if not active:
            break
        samples, audit = collect(start + offset + 1, pool, *clients,
                                 skills=active, token_limits=limits)
        for index, skill in enumerate(active):
            entry = audit[skill]
            group = samples[index * GROUP:(index + 1) * GROUP]
            attempts[skill].append(entry)
            rewards = entry["rewards"]
            entry["mixed"] = min(rewards) < max(rewards)
            bucket = kept if entry["mixed"] else tied
            bucket[skill].append((group, entry))

    selected = []
    summary = {}
    for skill, entries in attempts.items():
        # Fill remaining slots with the original tied groups for KL regularization.
        chosen = kept[skill] + tied[skill][:prompts - len(kept[skill])]
        for group, entry in chosen:
            entry["used"] = True
            selected.extend(group)
        summary[skill] = {
            "attempted": len(entries), "mixed": len(kept[skill]),
            "all_correct": sum(min(e["rewards"]) == 1 for e in entries),
            "all_zero": sum(max(e["rewards"]) == 0 for e in entries),
            "rollouts": GROUP * len(entries),
            "reward_sum": sum(sum(e["rewards"]) for e in entries),
            "full_credit_rollouts": sum(r == 1 for e in entries for r in e["rewards"]),
            "at_token_limit": sum(sum(e["at_limit"]) for e in entries),
            "sampled_tokens": sum(sum(e["lengths"]) for e in entries),
        }
    return selected, attempts, summary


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
    limits = {"instruction": MAX_TOKENS, "math": args.math_tokens, "code": args.code_tokens}
    config.update(prompts_per_task=args.prompts_per_task, replacements=args.replacements,
                  token_limits=limits, math_min_ops=args.math_min_ops, math_max_ops=args.math_max_ops)
    config_path = run / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run configuration changed. Choose a fresh --run-dir.")
    write_json(config_path, config)
    latest = run / "checkpoint.json"
    record = json.loads(latest.read_text()) if latest.exists() else None
    start = record["steps"] if record else 0
    if start > args.steps:
        raise ValueError(f"Already at step {start}; --steps is the cumulative target")
    if start == args.steps and record["published"]:
        print(f"Already finished: {record['checkpoint_path']}")
        return
    renderer = renderers.get_renderer(sft["renderer_name"], get_tokenizer(MODEL))
    width = args.prompts_per_task + args.replacements
    pool = prepare_pool(run, args.steps * width, sft, renderer, SEED,
                        args.math_min_ops, args.math_max_ops)
    if args.prepare_only:
        return
    judge_renderer = renderers.get_renderer(JUDGE_RENDERER, get_tokenizer(JUDGE))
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
        return
    reference = service.create_sampling_client(model_path=sft["checkpoint_path"]).result()
    judge = service.create_sampling_client(base_model=JUDGE).result()
    logs = run / "logs"
    logs.mkdir(exist_ok=True)
    for step in range(start + 1, args.steps + 1):
        before = time.monotonic()
        sampler = client.save_weights_and_get_sampling_client().result()
        clients = (sampler, reference, judge, renderer, judge_renderer)
        samples, attempts, summary = collect_batch(step, pool, clients, args.prompts_per_task,
                                                   args.replacements, limits)
        tokens, metrics = update(client, samples)
        write_json(logs / f"{step:04}.json", {
            "step": step, "attempts": attempts, "trained_response_tokens": tokens,
            "seconds": time.monotonic() - before, "metrics": metrics,
        })
        # Small portable records contain only counts, including discarded draws.
        diagnostics = run / "diagnostics"
        diagnostics.mkdir(exist_ok=True)
        write_json(diagnostics / f"{step:04}.json", {"step": step, "tasks": summary})
        print(f"Step {step}/{args.steps} | diagnostics {json.dumps(summary)}", flush=True)
        milestone = step in {10, 150, 300, 500, args.steps}
        if milestone or step % 25 == 0:
            name = f"grpo-{step:04}"
            path = client.save_state(name, ttl_seconds=None).result().path
            record = {"base_model": MODEL, "renderer_name": sft["renderer_name"], "steps": step,
                      "training_state": path, "published": False, "publish_requested": milestone}
            persist(run, record)
            if milestone:
                publish(run, record, client, service)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10, help="Cumulative optimizer step target")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/grpo-batched"))
    parser.add_argument("--sft", type=Path, default=Path("runs/sft/checkpoint.json"))
    parser.add_argument("--prepare-only", action="store_true", help="Prepare prompts without a Tinker call")
    parser.add_argument("--prompts-per-task", type=int, default=4)
    parser.add_argument("--replacements", type=int, default=2, help="Extra candidate groups per task per step")
    parser.add_argument("--math-tokens", type=int, default=1024)
    parser.add_argument("--code-tokens", type=int, default=1024)
    parser.add_argument("--math-min-ops", type=int, default=0)
    parser.add_argument("--math-max-ops", type=int, default=None)
    args = parser.parse_args()
    if min(args.prompts_per_task, args.math_tokens, args.code_tokens) < 1:
        parser.error("Batch size and token limits must be positive")
    if min(args.replacements, args.math_min_ops) < 0 or (
            args.math_max_ops is not None and args.math_max_ops < args.math_min_ops):
        parser.error("Invalid replacement budget or math operation range")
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
