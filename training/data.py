"""Build a balanced, reproducible train-only mixture for supervised fine-tuning."""

import random
import re
from collections import defaultdict

from datasets import load_dataset
from tinker_cookbook.supervised.data import conversation_to_datum

# Use the instruction-following component of Tülu directly for clear provenance.
SOURCES = {
    "instruction": ("allenai/tulu-3-sft-personas-instruction-following", "default", "fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e"),
    "math": ("openai/gsm8k", "main", "740312add88f781978c0658806c59bc2815b9866"),
    "code": ("nvidia/OpenCodeInstruct", "train", "8f3ba5bafe4d6e8db46082cf7ae6741bc370604d"),
}


def words(text):
    return re.findall(r"\w+", text.casefold())


def windows(tokens, size):
    return (tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1))


def benchmark_phrases():
    """Read benchmark prompts only to reject training candidates that copy them."""
    index = defaultdict(set)
    for dataset, config, column, revision in [
        ("google/IFEval", "default", "prompt", "966cd89545d6b6acfd7638bc708b98261ca58e84"),
        ("HuggingFaceH4/MATH-500", "default", "problem", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
        ("google-research-datasets/mbpp", "full", "text", "4bb6404fdc6cacfda99d4ac4205087b89d32030c"),
        ("google-research-datasets/mbpp", "sanitized", "prompt", "4bb6404fdc6cacfda99d4ac4205087b89d32030c"),
    ]:
        for split in load_dataset(dataset, config, revision=revision).values():
            for text in split[column]:
                tokens = words(text)
                size = min(13, len(tokens))
                if size:
                    index[size].update(windows(tokens, size))
    return index


def conversation(skill, row):
    if skill == "instruction":
        return row["messages"]
    if skill == "math":
        question = row["question"]
        reasoning, answer = row["answer"].rsplit("####", 1)
        response = re.sub(r"<<[^>]*>>", "", reasoning).strip() + "\nANSWER: " + answer.strip()
    else:
        question, response = row["input"], row["output"]
        if not response or "```python" not in response.lower():
            return []
    return [{"role": "user", "content": question}, {"role": "assistant", "content": response}]


def sft_examples(renderer, per_task, seed, max_length, blocked):
    seen = set()
    for skill, (dataset, config, revision) in SOURCES.items():
        rows = load_dataset(dataset, config, split="train", revision=revision, streaming=True)
        kept = 0
        for row in rows.shuffle(seed=seed, buffer_size=1024):
            messages = conversation(skill, row)
            if not messages or not all(m["content"] and m["content"].strip() for m in messages):
                continue
            prompt = tuple(words(" ".join(m["content"] for m in messages if m["role"] == "user")))
            if not prompt or prompt in seen:
                continue
            tokens = words(" ".join(m["content"] for m in messages))
            if any(not phrases.isdisjoint(windows(tokens, n)) for n, phrases in blocked.items()):
                continue
            datum = conversation_to_datum(messages, renderer, max_length=None)
            if datum.model_input.length > max_length or not any(datum.loss_fn_inputs["weights"].data):
                continue
            seen.add(prompt)
            yield prompt, datum
            kept += 1
            if kept == per_task:
                break
        if kept < per_task:
            raise ValueError(f"Found {kept} eligible {skill} examples, requested {per_task}")
        print(f"{skill}: {kept} examples", flush=True)


def prepare(renderer, per_task, seed, max_length):
    examples = sft_examples(renderer, per_task, seed, max_length, benchmark_phrases())
    data = [datum for _, datum in examples]
    random.Random(seed).shuffle(data)
    return data
