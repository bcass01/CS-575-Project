# CPS 375 / 575 Mini-Project: Multi-Task LLM Fine-Tuning

Fine-tune `Qwen/Qwen3.5-9B-Base` using Tinker to perform well on three tasks simultaneously: **Instruction Following (IFEval)**, **Math Reasoning (MATH-500)**, and **Code Generation (MBPP)**.

For the 375/575 requirements, grading breakdown, deliverables, and policies, see [`PROJECT.md`](PROJECT.md). This README covers installation and running the starter workflow.

## What the starter code provides

The starter script, [`evaluation/train_and_publish.py`](evaluation/train_and_publish.py), provides a minimal working training loop: creating a LoRA training client, preparing examples, updating parameters, and saving and publishing a checkpoint. It uses toy data. The multi-task baseline in [training/sft.py](training/sft.py) reuses its optimizer loop with real training data.

New to Tinker? Start with [`tinker_tutorial.ipynb`](tinker_tutorial.ipynb), a hands-on walkthrough of SFT and RL on Tinker. For reference, see the [Tinker documentation](https://tinker-docs.thinkingmachines.ai/) and the [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker-cookbook), Thinking Machines' open-source library of training recipes (SFT, RL, distillation, and more).

## Setup and workflow

Run the commands below from the repository root, which contains `evaluation/`.

### 1. Set up the environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt

# Save your key once in the project's Git-ignored .env file (hidden prompt).
python -c 'from getpass import getpass; from pathlib import Path; from shlex import quote; import os; os.umask(0o077); key = getpass("Tinker API key: ").strip(); key or exit("No key entered"); Path(".env").write_text("export TINKER_API_KEY=" + quote(key) + "\n")'

# Load the key in each new shell before running scripts or starting Jupyter.
source .env
```

Keep the virtual environment activated when running evaluations: the MBPP scorer executes generated code with the `python` on your `PATH`.

### 2. Check evaluation and toy training

```bash
# Quick evaluation check; not a final submission.
python -m evaluation.eval_all \
    --base_models Qwen/Qwen3.5-9B-Base --limit 5

# Minimal training example on toy data; saves and publishes a checkpoint.
python -m evaluation.train_and_publish
```

The training example writes checkpoint information to `evaluation/checkpoint_info.json`. Use its checkpoint path and matching base model when evaluating. See the [suggested training datasets](PROJECT.md#training-data-and-rules) and [CPS 575 component](PROJECT.md#the-cps-575-component).

### 3. Train and evaluate the SFT baseline

From an activated environment with your Tinker key loaded, run:

```bash
python -m training.sft --prepare-only --per-task 2
python -m training.sft
checkpoint=$(python -c 'import json; print(json.load(open("runs/sft/checkpoint.json"))["checkpoint_path"])')
python -m evaluation.eval_all --checkpoint_path "$checkpoint" --output_path runs/sft/sft_results.json
```

The first command checks the data and tokenizer locally. The second trains one epoch on 1,000 examples per skill (3,000 total, 188 optimizer steps), with batch size 16, LoRA rank 32, learning rate 0.0001 and seed 42. Adjust these with `python -m training.sft --help`. Use a fresh `--run-dir` for each training run.

Training streams pinned train splits from [Tülu's instruction-following subset](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following), [GSM8K](https://huggingface.co/datasets/openai/gsm8k), and [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct). We keep Tülu conversations, format GSM8K solutions with an `ANSWER:` line, and select code answers with Python fences. We shuffle each stream with a 1,024-example buffer, drop duplicate prompts and examples over 2,048 tokens, then shuffle the combined set. Only assistant tokens contribute to loss. A separate exclusion index rejects copied 13-word spans from public benchmark prompts, or the complete prompt when shorter. This lexical check can miss paraphrases.

The trainer saves non-expiring training state and sampler weights on Tinker, publishes the sampler for evaluation, and writes their paths and training settings to `runs/sft/checkpoint.json`. If publishing is interrupted after the sampler is saved, its path is already in that file.

#### Share weights through GitHub

Commit and push the training code before creating the release. The checkpoint owner can run the following from the repository root with the venv active, the Tinker key loaded, and GitHub CLI authenticated with write access:

```bash
bash scripts/share_sft.sh runs/sft sft-v1
```

This exports the adapter from the saved training state and attaches the weights archive, checkpoint manifest, and evaluation JSON (when available) to the release. Use a new tag for each version. Collaborators can download from the repository's **Releases** tab or, from their clone, run:

```bash
gh release download sft-v1 --dir sft-download
tar -xzf sft-download/sft-weights.tar.gz -C sft-download
```

Use the adapter with the original Qwen base model. For evaluation through Tinker, use the published `checkpoint_path` in the manifest.

### 4. Run GRPO from the SFT baseline

Use the same environment and Tinker key as for SFT. The account running GRPO needs access to the SFT **training state** in `runs/sft/checkpoint.json`. Start Docker (Docker Desktop on macOS) and pull the pinned Python image once. The code grader runs with no network, no host mounts, a read-only filesystem and resource limits.

```bash
source .venv/bin/activate
source .env
docker pull "$(python -c 'from training.grpo_rewards import IMAGE; print(IMAGE)')"
python -m training.grpo --prepare-only --steps 10
python -m training.grpo --steps 10
```

Preparation reconstructs the SFT prompt list and excludes it, screens candidates against the public benchmark exclusion index, and selects fresh examples from the same pinned training splits. Every code reference must pass its own tests in the scoring container. The prepared prompts are cached in the run directory. Preparation uses no Tinker training credits.

Each update samples four responses to each of three prompts, one per task. Math-Verify checks the final `ANSWER:` against the GSM8K answer. The code reward is the fraction of the provided assertions passed in isolated Python processes. For instructions, a frozen `Qwen/Qwen3.5-397B-A17B` judges the response against the prompt and numbered constraints. A failed main-task attempt receives zero; otherwise the reward is the fraction of constraints the judge marked passed. Invalid judge JSON is retried, and a persistent grading error stops the update. The rubric is in [grpo_rewards.py](training/grpo_rewards.py).

We reuse the [verl 0.6.1 outcome advantage function](training/vendor/verl_grpo.py), including group standard-deviation normalization. Tinker applies its clipped PPO loss (ratio bounds 0.8–1.2) and a separate differentiable low-variance KL loss against the fixed SFT sampler (coefficient 0.001). Both gradients accumulate before a single Adam update with learning rate 0.00001. Both losses average over generated tokens in the batch. Student sampling uses temperature 1, top-p 1 and up to 1,024 new tokens. See the [verl GRPO recipe](https://verl.readthedocs.io/en/latest/algo/grpo.html).

Inspect `runs/grpo/logs/0010.json` after the smoke test. Check per-task reward variation, the candidate answers and the judge's reasons. Check actual usage in Tinker before increasing the target. Run the following to continue to step 150 and evaluate it alongside the SFT baseline:

```bash
python -m training.grpo --steps 150
checkpoint=$(python -c 'import json; print(json.load(open("runs/grpo/step-0150.json"))["checkpoint_path"])')
python -m evaluation.eval_all --checkpoint_path "$checkpoint" --output_path runs/grpo/extension_results-0150.json
```

If the comparison warrants continuing, run `python -m training.grpo --steps 500`. Targets are cumulative. The same run directory restores the latest saved optimizer state and advances to the next training prompts. Persistent recovery states are saved every 25 updates. Steps 10, 150, 300, 500 and the requested endpoint also get published, non-expiring sampler checkpoints with separate manifests. To evaluate step 500, use the evaluation command above with `0500` in both filenames. Supply the chosen extension manifest and its full evaluation JSON in the code ZIP.

### Optional distillation from GRPO step 500

Run from the cluster checkout with the original step-500 training manifest, GRPO prompt cache,
SFT prompt hashes, Python environment, Apptainer grading image and exported Tinker key.
Create the Slurm log directory once with `mkdir -p logs`. Submit each experiment separately.

| Command | Experiment |
|---|---|
| `sbatch scripts/distill.sbatch smoke` | Validate one demonstration per task, take one supervised update from step 500, publish the smoke checkpoint and score one reserved code prompt before and after. |
| `sbatch scripts/distill.sbatch pilot` | Compare Qwen 397B and the step-500 student on 50 new coding problems with the same tests. Inspect teacher-only and student-only passes before training. |
| `sbatch scripts/distill.sbatch train` | Reserve 100 code problems, generate 200 code, 50 math and 50 instruction demonstrations, train one epoch and compare first-attempt accuracy on the reserved problems. |
| `sbatch scripts/distill.sbatch train1500` | Train from GRPO step 500 on 750 verified code, 375 math and 375 instruction examples. The frozen student attempts each coding prompt first. After collecting 750 verified targets the runner screens up to 500 additional code prompts for student misses, prioritizes verified teacher solutions to misses, and records the selected IDs in `code-selection.json`. One epoch takes 94 updates. Results are in `runs/distill-train1500-c750-m375-i375/`. Near the wall limit this mode queues a successor, up to three times. |

The teacher is `Qwen/Qwen3.5-397B-A17B`. Code targets preserve the public signature and must pass the supplied tests plus two new reference-checked cases. The extra cases use positional JSON arguments and equality-comparable JSON expected values, so the code sample favors functions compatible with those checks. Math targets include a worked answer and are screened against the numeric gold. Inspect the worked steps separately. Instruction targets receive a separate rubric verdict, with direct checks for supported explicit numeric constraints. The verdict stays outside the training target.

All prompts come from the pinned training splits. A hash partition separates the teacher pilot, smoke training, full training and reserved code validation. The loader excludes previous training prompt hashes and applies the project overlap screen. Each training run starts from the GRPO weights with fresh Adam state at learning rate `1e-5`, batch size 16. Capture the config, accepted targets and checks in `runs/distill-<mode>/audit/` and `config.json` when packaging a run. Partial generation is cached. Runs save recovery states every 20 training updates and resume from the latest saved update when resubmitted. The completed runs write `results.json`; the two training modes also write a published, non-expiring `checkpoint.json`. The smoke validation example establishes connectivity and scoring only.

After a successful full run, evaluate the resulting sampler with the existing evaluator and the same settings used for GRPO:

```bash
checkpoint=$(python -c 'import json; print(json.load(open("runs/distill-train/checkpoint.json"))["checkpoint_path"])')
python -m evaluation.eval_all --checkpoint_path "$checkpoint" --output_path runs/distill-train/evaluation.json
```

### 5. Evaluate the final checkpoint

```bash
# Omit --limit to evaluate all samples.
python -m evaluation.eval_all \
    --checkpoint_path "tinker://your-final-checkpoint" \
    --base_model Qwen/Qwen3.5-9B-Base \
    --temperature 0.0 --top_p 1.0 \
    --output_path evaluation/submission.json
```

The default generation settings are temperature 0.0 and top-p 1.0. If you change them, report the settings and use the same settings for your SFT-versus-extension comparison. The maximum generation length is fixed per task (1,024 tokens for IFEval and 4,096 for MATH-500 and MBPP) and is the same for all teams. A full evaluation takes a few minutes and costs about $0.60. Check that all three tasks completed and that their sample counts match the [benchmark table in PROJECT](PROJECT.md#benchmarks-and-thresholds).

For **CPS 575** Option A, evaluate the SFT and extension checkpoints separately, using distinct `--output_path` values such as `evaluation/sft_results.json` and `evaluation/extension_results.json`. Preserve these supporting files even if one of the checkpoints is also your final submission.

## Submit your results

The final evaluation command writes `evaluation/submission.json`. Make sure the checkpoint it names is published and does not expire (see [submission materials](PROJECT.md#1-submissionjson)), then upload that file to the Gradescope autograder assignment. Submit the report PDF and code ZIP according to the [submission requirements](PROJECT.md#submission), including the supporting SFT and extension results required for **CPS 575** Option A.

## File reference

| File | Purpose |
|---|---|
| [`PROJECT.md`](PROJECT.md) | Course-specific requirements, grading, deliverables, and policies |
| [`tinker_tutorial.ipynb`](tinker_tutorial.ipynb) | Hands-on Tinker tutorial: SFT and RL on a toy task |
| [`evaluation/train_and_publish.py`](evaluation/train_and_publish.py) | Toy SFT example; replace the data and adapt the training approach |
| [`evaluation/eval_all.py`](evaluation/eval_all.py) | Evaluate base models or a checkpoint on all three benchmarks |
| [`evaluation/eval_ifeval.py`](evaluation/eval_ifeval.py) | IFEval evaluation |
| [`evaluation/eval_math.py`](evaluation/eval_math.py) | MATH-500 evaluation, zero-shot |
| [`evaluation/math_scorer.py`](evaluation/math_scorer.py) | Answer-equivalence scorer used for MATH-500 |
| [`evaluation/eval_code.py`](evaluation/eval_code.py) | MBPP evaluation with local code execution |
| [`evaluation/run_eval.sh`](evaluation/run_eval.sh) | Shortcut for evaluating a checkpoint |
| [`requirements.txt`](requirements.txt) | Pinned dependencies |

You can also run individual tasks from the handout directory:

```bash
python -m evaluation.eval_ifeval --limit 5
python -m evaluation.eval_math --limit 5
python -m evaluation.eval_code --limit 5
```
