"""Prompt selection and paired validation for GRPO after distillation."""
from pathlib import Path
from statistics import mean

from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from training.data import benchmark_phrases
from training.distill import GRPO, cached, candidates, read, sample
from training.grpo_data import messages, write_json
from training.grpo_rewards import (JUDGE, JUDGE_RENDERER, code_reward, instruction_reward,
                                   math_reward, python_source)

DISTILL = Path("runs/distill-train1500-c750-m375-i375")


def parent():
    checkpoint = read(DISTILL / "checkpoint.json")
    if not checkpoint["published"] or checkpoint["examples"] != {"code": 750, "math": 375, "instruction": 375}:
        raise ValueError("Expected the published 1500-example distilled checkpoint")
    return checkpoint


def slots(step):
    return [("code_1", "code", 2 * step - 2), ("code_2", "code", 2 * step - 1),
            ("math", "math", step - 1)]


def prepare(run, renderer):
    def build():
        excluded = set(read(GRPO / "sft-prompt-hashes.json"))
        for part in read(GRPO / "prompts.json").values():
            if len(part["examples"]) < 500:
                raise ValueError("Use the Duke checkout with the full GRPO cache")
            excluded.update(p["id"] for p in part["examples"])
        audits = list((DISTILL / "audit").glob("train-*.json"))
        if len(audits) < 1500:
            raise ValueError("Missing full distillation audit on Duke")
        excluded.update(path.stem.split("-")[-1] for path in audits)
        excluded.update(path.stem.split("-")[-1] for path in (DISTILL / "audit").glob("validation-*.json"))
        blocked = benchmark_phrases()

        def select(skill, split, count):
            chosen = []
            for p in candidates(skill, split, excluded, blocked):
                if renderer.build_generation_prompt(messages(skill, p)).length > 2048:
                    continue
                if skill == "code" and code_reward(p["reference"], p["tests"]) != 1:
                    continue
                chosen.append(p)
                excluded.add(p["id"])
                if len(chosen) == count:
                    return chosen
            raise ValueError(f"Insufficient fresh {split}/{skill} prompts")

        return {"code": {"examples": select("code", "train", 100)},
                "math": {"examples": select("math", "train", 50)},
                "validation": {s: select(s, "validation", 30) for s in ("code", "math", "instruction")}}
    return cached(run / "prompts.json", build)


def validate(run, pool, service, renderer, final, initial):
    judge = service.create_sampling_client(base_model=JUDGE).result()
    jr = renderers.get_renderer(JUDGE_RENDERER, get_tokenizer(JUDGE))
    summary = {}
    cache = run / "logs" / "validation"
    cache.mkdir(parents=True, exist_ok=True)
    for label, checkpoint in (("before", initial), ("after", final)):
        policy = service.create_sampling_client(model_path=checkpoint["checkpoint_path"]).result()
        summary[label] = {}
        for skill, problems in pool["validation"].items():
            scores = []
            for p in problems:
                def score():
                    answer = sample(policy, renderer, messages(skill, p))
                    if skill == "instruction":
                        return instruction_reward(judge, jr, p, answer)[0]
                    if skill == "math":
                        return math_reward(answer, p["gold"])
                    return float(code_reward(python_source(answer), p["tests"]) == 1)
                scores.append(cached(cache / f"{label}-{skill}-{p['id']}.json", score))
            summary[label][skill] = mean(scores)
    write_json(run / "validation.json", {"prompts_per_task": 30, **summary})
    print("Paired validation:", summary, flush=True)
