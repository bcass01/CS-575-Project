"""Plot training diagnostics and print full benchmark scores. Run from the repo root."""
import argparse
import ast
import re
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

TASKS = {"instruction": "#0072B2", "math": "#D55E00", "code": "#00846B"}
CHECKPOINTS = (150, 300, 500)


def reward_records(directory, transcripts):
    if transcripts:
        pattern = re.compile(r"Step (\d+)/\d+ \| rewards (\{.*?\}) \| distinct answers")
        for path in transcripts:
            with path.open() as stream:
                for line in stream:
                    match = pattern.search(line)
                    if match:
                        yield path, int(match[1]), ast.literal_eval(match[2])
        return
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        yield path, record["step"], {k: v["rewards"] for k, v in record["groups"].items()}


def load_rewards(directory, transcripts=None):
    steps = {}
    for path, step, group in reward_records(directory, transcripts):
        if type(step) is not int or step < 1 or step in steps:
            raise ValueError(f"{path}: invalid or repeated step {step}")
        steps[step] = {}
        for task in TASKS:
            rewards = group[task]
            if len(rewards) != 4 or not all(type(r) in (int, float) and isfinite(r)
                                             and 0 <= r <= 1 for r in rewards):
                raise ValueError(f"{path}: expected four rewards between 0 and 1 for {task}")
            steps[step][task] = sum(rewards), int(min(rewards) < max(rewards)), len(rewards), 1
    return steps


def plot(steps, window, output):
    # A missing step invalidates any window that spans it.
    valid = []
    for end in sorted(steps):
        if all(i in steps for i in range(end - window + 1, end + 1)):
            valid.append(end)
    if not valid:
        raise ValueError(f"Need at least {window} consecutive step logs to plot.")
    fig, axes = plt.subplots(2, sharex=True, figsize=(10, 6), layout="constrained")
    x = range(valid[0], valid[-1] + 1)
    for task, color in TASKS.items():
        for index, ax in enumerate(axes):
            values = {end: sum(steps[i][task][index] for i in range(end-window+1, end+1))
                      / sum(steps[i][task][index+2] for i in range(end-window+1, end+1))
                      for end in valid}
            ax.plot(x, [values.get(i, float("nan")) for i in x], color=color,
                    label=task.capitalize(), marker="." if len(valid) == 1 else None)
    for ax in axes:
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(0, max(steps) + 1)
        ax.grid(axis="y", alpha=0.2)
        for step in CHECKPOINTS:
            if step <= max(steps):
                ax.axvline(step, color="0.45", linestyle="--", linewidth=0.9)
    axes[0].set_title(f"GRPO training rewards and within-prompt variation (trailing {window} steps)")
    axes[0].set_ylabel("Mean reward")
    axes[0].legend(ncol=3, loc="lower left")
    axes[1].set_ylabel("Prompts with mixed rewards")
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[1].set_xlabel("GRPO optimizer step")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def benchmarks(run):
    print("Checkpoint         IFEval    MATH-500      MBPP")
    paths = [("SFT", run.parent / "sft/sft_results.json")]
    paths.extend((str(n), run / f"extension_results-{n:04}.json") for n in CHECKPOINTS)
    settings = None
    for label, path in paths:
        if not path.exists():
            print(f"{label:<15}   unavailable")
            continue
        data = json.loads(path.read_text())
        if settings is None:
            settings = data["settings"]
        if data["settings"] != settings or settings["limit"] is not None:
            raise ValueError(f"{path}: incomplete or different evaluation settings")
        scores = []
        for task, key, count in [("ifeval", "google/IFEval/final_acc", 541),
                                 ("math500", "math500/accuracy", 500),
                                 ("mbpp", "mbpp/accuracy", 257)]:
            rows = data[task]["samples"]
            if len(rows) != count or len({s["id"] for s in rows}) != count:
                raise ValueError(f"{path}: unexpected {task} sample count")
            scores.append(data[task]["metrics"][key])
        print(f"{label:<15}" + "".join(f"{score:10.2%}" for score in scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/grpo"))
    parser.add_argument("--window", type=int, default=25)
    parser.add_argument("--output", type=Path, default=Path("grpo_diagnostics.png"))
    parser.add_argument("--stdout", nargs="+", type=Path, help="Saved trainer output from this run")
    args = parser.parse_args()
    if args.window < 1:
        parser.error("--window must be positive")
    benchmarks(args.run_dir)
    diagnostics = sorted((args.run_dir / "diagnostics").glob("*.json"))
    if diagnostics and not args.stdout:
        steps = {}
        for path in diagnostics:
            record = json.loads(path.read_text())
            steps[record["step"]] = {
                task: (v["reward_sum"], v["mixed"], v["rollouts"], v["attempted"])
                for task, v in record["tasks"].items()
            }
    else:
        steps = load_rewards(args.run_dir / "logs", args.stdout)
    if not steps:
        parser.exit(1, "No reward records found. Supply saved trainer output with --stdout.\n")
    plot(steps, args.window, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
