"""Matched multi-epoch DPO and winner-only SFT."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random

import tinker
import torch
from tinker_cookbook import renderers
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

from training.grpo_data import messages, write_json


def encode(row, field, renderer):
    chat = messages(row["task"], row["problem"]) + [{"role": "assistant", "content": row[field]}]
    datum = conversation_to_datum(chat, renderer, max_length=None, reduction="none")
    targets = datum.loss_fn_inputs["target_tokens"].data
    mask = datum.loss_fn_inputs["weights"].data
    tokens = datum.model_input.to_ints()
    if not tokens or len(tokens) != len(targets) or len(tokens) != len(mask) or not any(mask):
        raise ValueError(f"Invalid response mask for {row['prompt_id']}")
    if list(tokens[1:]) != list(targets[:-1]) or any(w not in (0, 1) for w in mask):
        raise ValueError("Unexpected target shift or nonbinary assistant mask")
    return datum, tokens + [targets[-1]], mask


def dpo_loss(current, masks, refs, beta):
    scores = []
    for logp, weights, ref in zip(current, masks, refs, strict=True):
        # Subtract before summing to limit cancellation for long responses.
        active = torch.as_tensor(weights, dtype=torch.bool, device=logp.device)
        reference = torch.as_tensor(ref, dtype=logp.dtype, device=logp.device)
        scores.append((logp[active] - reference).sum())
    advantages = torch.stack(scores)
    logits = beta * (advantages[::2] - advantages[1::2])
    loss = -torch.nn.functional.logsigmoid(logits).mean()
    return loss, {"dpo_loss": loss.item(), "mean_margin": logits.mean().item()}


def train(args, run):
    raw = args.data.read_bytes()
    data = json.loads(raw)
    sft = json.loads(Path("runs/sft-bernie/checkpoint.json").read_text())
    if (data["sft_state"], data["reference"]) != (sft["training_state"], sft["checkpoint_path"]):
        raise ValueError("Dataset lineage differs from current SFT checkpoint")
    rows = list(data["pairs"])
    config = dict(mode=args.mode, dataset_sha256=hashlib.sha256(raw).hexdigest(),
                  reference=sft["checkpoint_path"], sft_state=sft["training_state"],
                  seed=73, batch_size=8, lr=1e-5, beta=0.1, pairs=len(rows))
    cfg = run / "config.json"
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError("Run config changed. Choose a new --run-dir")
    write_json(cfg, config)
    ck = run / "checkpoint.json"
    record = json.loads(ck.read_text()) if ck.exists() else {}
    steps_per_epoch = math.ceil(len(rows) / config["batch_size"])
    steps = steps_per_epoch * args.epochs
    completed = record.get("steps", 0)

    if completed > steps:
        raise ValueError("Requested epochs precede current checkpoint")

    if completed == steps and record.get("published"):
        write_json(run / f"step-{steps:04}.json", record)
        print("Already published:", record["checkpoint_path"])
        return
    renderer = renderers.get_renderer(sft["renderer_name"], get_tokenizer(sft["base_model"]))
    service = tinker.ServiceClient()
    if record:
        client = service.create_training_client_from_state_with_optimizer(record["training_state"]).result()
    else:
        client = service.create_training_client_from_state(sft["training_state"]).result()
    reference = (service.create_sampling_client(model_path=sft["checkpoint_path"]).result()
                 if args.mode == "dpo" else None)
    def publish(record):
        step = record["steps"]

        if not record.get("checkpoint_path"):
            record["checkpoint_path"] = (
                client.save_weights_for_sampler(
                    f"{args.mode}-{step}", ttl_seconds=None
                ).result().path
            )
            write_json(ck, record)

        if not record.get("published"):
            try:
                service.create_rest_client().publish_checkpoint_from_tinker_path(
                    record["checkpoint_path"]
                ).result()
            except tinker.ConflictError:
                pass

        record["published"] = True
        write_json(ck, record)
        write_json(run / f"step-{step:04}.json", record)
        print("Published:", record["checkpoint_path"], flush=True)

    # Recover an interrupted publication before further training.
    if (
        completed > 0
        and completed % steps_per_epoch == 0
        and not record.get("published")
    ):
        publish(record)

    current_epoch = None

    for step in range(completed + 1, steps + 1):
        epoch = (step - 1) // steps_per_epoch
        batch_index = (step - 1) % steps_per_epoch

        if epoch != current_epoch:
            epoch_rows = list(rows)
            random.Random(config["seed"] + epoch).shuffle(epoch_rows)
            current_epoch = epoch
            print(f"Starting epoch {epoch + 1}", flush=True)

        size = config["batch_size"]
        batch = epoch_rows[batch_index * size:(batch_index + 1) * size]
        if args.mode == "winners":
            datums = [
                conversation_to_datum(
                    messages(row["task"], row["problem"])
                    + [{"role": "assistant", "content": row["chosen"]}],
                    renderer,
                    max_length=None,
                    reduction="mean",
                )
                for row in batch
            ]
            client.forward_backward(datums, "cross_entropy").result()
        else:
            encoded = [encode(row, side, renderer) for row in batch for side in ("chosen", "rejected")]
            futures = [reference.compute_logprobs(tinker.ModelInput.from_ints(full))
                       for _, full, _ in encoded]
            masks, refs = [], []
            for (_, full, mask), future in zip(encoded, futures, strict=True):
                logps = future.result()
                if len(logps) != len(full):
                    raise ValueError("Unexpected reference sequence length")
                active = [v for v, w in zip(logps[1:], mask, strict=True) if w]
                if any(v is None or not math.isfinite(v) for v in active):
                    raise ValueError("Missing assistant-token reference log probability")
                masks.append(mask)
                refs.append(active)

            def loss_fn(datums, current):
                loss, metrics = dpo_loss(current, masks, refs, config["beta"])
                print(f"DPO batch {step}: {metrics}", flush=True)
                return loss, metrics

            client.forward_backward_custom([d for d, _, _ in encoded], loss_fn).result()
        client.optim_step(tinker.AdamParams(learning_rate=config["lr"], eps=1e-8)).result()
        print(f"{args.mode} step {step}/{steps}", flush=True)
        if step % 10 == 0 or step % steps_per_epoch == 0:
            state = client.save_state(f"{args.mode}-{step}", ttl_seconds=None).result().path
            record = dict(base_model=sft["base_model"], renderer_name=sft["renderer_name"],
                          training_state=state, steps=step, published=False)
            write_json(ck, record)
        if step % steps_per_epoch == 0:
            publish(record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["dpo", "winners"])
    p.add_argument("--data", type=Path, default=Path("runs/preference-data/pairs.json"))
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    run = args.run_dir or Path(f"runs/preference-{args.mode}")
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, run)


if __name__ == "__main__":
    main()
