"""Train and publish the CPS 575 multi-task SFT baseline."""

import argparse
import json
import math
from pathlib import Path

import tinker
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evaluation.train_and_publish import MODEL, train_batches
from training.data import SOURCES, prepare


def save_manifest(run_dir, manifest):
    path = run_dir / "checkpoint.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-task", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/sft"))
    parser.add_argument("--prepare-only", action="store_true", help="Check data without using Tinker")
    args = parser.parse_args()
    if min(args.per_task, args.batch_size, args.rank, args.max_length) < 1 or not (0 < args.lr < math.inf):
        parser.error("Counts, token limit, rank and learning rate must be positive")
    if not args.prepare_only and args.run_dir.exists():
        parser.error(f"{args.run_dir} already exists. Choose a new --run-dir.")

    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    renderer = renderers.get_renderer(renderer_name, get_tokenizer(MODEL))
    data = prepare(renderer, args.per_task, args.seed, args.max_length)
    steps = math.ceil(len(data) / args.batch_size)
    print(f"One epoch: {len(data)} examples, optimizer steps: {steps}", flush=True)
    if args.prepare_only:
        return

    service = tinker.ServiceClient()
    args.run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "base_model": MODEL, "renderer_name": renderer_name,
        "datasets": {
            skill: dict(dataset=dataset, config=config, revision=revision, split="train", count=args.per_task)
            for skill, (dataset, config, revision) in SOURCES.items()
        },
        "steps": steps, "epochs": 1, "rank": args.rank, "lr": args.lr, "seed": args.seed,
        "batch_size": args.batch_size, "max_length": args.max_length, "published": False,
    }
    save_manifest(args.run_dir, manifest)
    client = service.create_lora_training_client(base_model=MODEL, rank=args.rank, seed=args.seed).result()
    batches = (data[i:i + args.batch_size] for i in range(0, len(data), args.batch_size))
    train_batches(client, batches, steps, args.lr)

    manifest["training_state"] = client.save_state("sft", ttl_seconds=None).result().path
    save_manifest(args.run_dir, manifest)
    path = client.save_weights_for_sampler("sft", ttl_seconds=None).result().path
    manifest["checkpoint_path"] = path
    save_manifest(args.run_dir, manifest)
    service.create_rest_client().publish_checkpoint_from_tinker_path(path).result()
    manifest["published"] = True
    save_manifest(args.run_dir, manifest)
    print(f"Published {path}\nCheckpoint manifest: {args.run_dir / 'checkpoint.json'}")


if __name__ == "__main__":
    main()
