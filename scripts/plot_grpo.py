"""Plot checkpoint scores and, when provided, per-step GRPO rewards."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/grpo"
TASKS = [
    ("instruction", "IFEval", "ifeval", "google/IFEval/final_acc", "#0072B2"),
    ("math", "MATH-500", "math500", "math500/accuracy", "#D55E00"),
    ("code", "MBPP", "mbpp", "mbpp/accuracy", "#008168"),
]


def chart(title, ylabel):
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    ax.set(title=title, xlabel="GRPO optimizer step", ylabel=ylabel, xlim=(-12, 520))
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", alpha=.22)
    return fig, ax


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rewards", type=Path, help="CSV of mean reward per step and task")
    parser.add_argument("--window", type=int, default=40, help="Trailing reward window in steps (default: 40)")
    args = parser.parse_args()
    if not 1 <= args.window <= 500:
        parser.error("--window must be between 1 and 500")
    steps = [0, 150, 500]
    files = [ROOT / "runs/sft/sft_results.json"] + [
        RUN / f"extension_results-{step:04d}.json" for step in steps[1:]
    ]
    results = [json.loads(path.read_text()) for path in files]
    fig, ax = chart("Benchmark accuracy at evaluated checkpoints", "Accuracy (%)")
    for _, label, key, metric, color in TASKS:
        scores = [result[key]["metrics"][metric] for result in results]
        ax.plot(steps, scores, "o--", label=label, color=color)
        for x, y in zip(steps, scores):
            ax.annotate(f"{y:.2%}", (x, y), xytext=(0, 7 if key != "mbpp" else -14),
                        textcoords="offset points", ha="center", color=color)
    ax.set(xticks=steps, xticklabels=["0 (SFT)", "150", "500"], ylim=(.61, .85))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(ncol=3, loc="lower center", frameon=False)
    fig.savefig(RUN / "checkpoint-scores.png", dpi=180)
    plt.close(fig)
    fig, ax = chart("Benchmark accuracy change from SFT", "Accuracy change (percentage points)")
    ax.axhline(0, color="#454545", linestyle="--", linewidth=1.3)
    for _, label, key, metric, color in TASKS:
        scores = [result[key]["metrics"][metric] for result in results]
        gains = [100 * (score - scores[0]) for score in scores]
        ax.plot(steps, gains, "o-", color=color, label=f"{label} (SFT {scores[0]:.2%})")
        ax.annotate(f"{gains[-1]:+.2f} pp", (500, gains[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=color)
    ax.set(xticks=steps, xticklabels=["0 (SFT baseline)", "150", "500"], xlim=(-12, 580))
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(RUN / "accuracy-change-from-sft.png", dpi=180)
    plt.close(fig)
    if args.rewards is None:
        return

    # The first ten steps may exist only on the machine that ran the smoke test.
    rows = {}
    for path in sorted((RUN / "logs").glob("*.json")):
        record = json.loads(path.read_text())
        rows[record["step"]] = {k: mean(g["rewards"]) for k, g in record["groups"].items()}
    with args.rewards.open() as stream:
        for row in csv.DictReader(stream):
            rows[int(row["step"])] = {k: float(row[k]) for k, *_ in TASKS}
    missing = sorted(set(range(1, 501)) - rows.keys())
    if missing:
        parser.error(f"Missing {len(missing)} steps, starting at {missing[0]}")
    steps = range(args.window, 501)
    fig, ax = chart("Training rewards over 500 GRPO steps", f"Mean reward (trailing {args.window} steps)")
    fig.set_size_inches(11, 5)
    for key, _, _, _, color in TASKS:
        values = [rows[i][key] for i in range(1, 501)]
        rolling = [mean(values[end - args.window:end]) for end in steps]
        ax.plot(steps, rolling, color=color, linewidth=2, label=key.capitalize(),
                marker="o" if args.window == 500 else None)
    ax.set(xlim=(1, 500), ylim=(-0.03, 1.03))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False)
    fig.savefig(RUN / "training-rewards.png", dpi=180)


if __name__ == "__main__":
    main()
