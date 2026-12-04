# Multi-task fine-tuning log

**December 2–3, 2026.** We fine-tuned `Qwen/Qwen3.5-9B-Base` on Tinker to produce one supervised fine-tuning (SFT) checkpoint for instruction following, math reasoning, and Python generation. It cleared all three public benchmark targets.

## Steps taken

1. **Checked the setup.** We evaluated the untouched base model on five examples per task. It scored 35% on IFEval, 0% on MATH-500, and 60% on MBPP. These small samples served as an environment check.
2. **Tested the training workflow.** We ran one LoRA update on a batch of four toy examples, saved the demo checkpoint on Tinker, and evaluated it on all three full benchmarks.
3. **Trained the SFT baseline.** We mixed 1,000 training examples each from Tülu 3 Personas Instruction Following, GSM8K, and OpenCodeInstruct. We removed duplicate prompts, screened for copied benchmark text, and kept examples up to 2,048 tokens. Tinker trained on assistant responses for one epoch (188 updates), with batch size 16, LoRA rank 32, learning rate 0.0001, and seed 42.
4. **Saved and evaluated the checkpoint.** We saved the training state and published non-expiring sampler weights on Tinker. Full evaluation used temperature 0 and top-p 1. After a local logging error interrupted MBPP, we reran that task and verified all 257 scores. The [checkpoint manifest](runs/sft/checkpoint.json) records the Tinker paths and dataset revisions.

## Full benchmark results

| Benchmark | Examples | Toy checkpoint | SFT baseline | Course target |
|---|---:|---:|---:|---:|
| IFEval | 541 | 51.49% | **77.34%** | 58% |
| MATH-500 | 500 | 21.00% | **65.00%** | 45% |
| MBPP | 257 | 67.32% | **71.60%** | 70% |

The evaluation files contain aggregate metrics and individual scores. See the [toy results](evaluation/submission.json) and [SFT results](runs/sft/sft_results.json).

## Reproduce the baseline

From the repository root, activate the Python 3.11 environment and load your `TINKER_API_KEY` as described in the [setup guide](README.md). Use a fresh run directory to preserve the recorded baseline.

```bash
python -m training.sft --prepare-only --per-task 2
python -m training.sft --run-dir runs/sft-repeat
checkpoint=$(python -c 'import json; print(json.load(open("runs/sft-repeat/checkpoint.json"))["checkpoint_path"])')
python -m evaluation.eval_all --checkpoint_path "$checkpoint" --output_path runs/sft-repeat/sft_results.json
```

## GRPO extension verification — December 3, 2026

Prepared 10 fresh training prompts per task and verified the 10 code references against their tests in Docker. An initial Tinker call using one shared sampling seed produced four identical completions per prompt. We archived that run and restarted from SFT with an independent seed per completion.

The corrected run completed one optimizer update and published [its checkpoint](runs/grpo/step-0001.json). Each of the three prompts produced four distinct answers. The instruction judge gave all four answers zero, Math-Verify accepted all four math answers, and the code rewards were 1, 1, 1, 0. Only the code group had a nonzero relative reward signal on this step.

The corrected smoke test continued through step 10. We saved the optimizer state and published the [step-10 checkpoint](runs/grpo/step-0010.json).

## GRPO at steps 150 and 500 — December 3–4, 2026

We resumed the step-10 optimizer state on Tinker and ran 140 more updates to reach step 150. After evaluating that checkpoint on all three public benchmarks, we resumed its saved state for another 350 updates. The Duke Slurm jobs ran the training driver and used Apptainer for code tests. Tinker sampled answers, ran the instruction judge, updated the model, and published both checkpoints.

Each update used one new training prompt per task and four independently sampled answers per prompt. A frozen Qwen 397B judge scored adherence to instruction constraints, Math-Verify checked GSM8K final answers, and code earned the fraction of OpenCodeInstruct unit tests passed. GRPO compared answers within each group of four. The SFT checkpoint served as the fixed reference throughout training. [GRPO configuration](runs/grpo/config.json)

### Full checkpoint comparison

We evaluated all three checkpoints on the same examples at temperature 0 and top-p 1. Changes below are percentage points calculated from unrounded scores.

| Public benchmark | Examples | SFT (step 0) | GRPO step 150 | GRPO step 500 | Step 500 gain over SFT | Course target |
|---|---:|---:|---:|---:|---:|---:|
| IFEval final score | 541 | 77.34% | 79.28% | **80.77%** | +3.43 | 58% |
| MATH-500 accuracy | 500 | 65.00% | 65.80% | **72.20%** | +7.20 | 45% |
| MBPP accuracy | 257 | 71.60% | **72.76%** | 71.60% | 0.00 | 70% |

Step 150 improved all three public scores over SFT. Step 500 had the highest instruction and math scores and cleared every target. It solved 361 math problems, up from 329 at step 150 and 325 at SFT. Code passed 184 problems at SFT, 187 at step 150, and 184 at step 500. These results favor step 500 for the final checkpoint. Held-out performance remains unknown.

![Public benchmark scores at SFT and GRPO steps 150 and 500](runs/grpo/checkpoint-scores.png)

Each dot is a full benchmark evaluation. The dashed segments connect the three measured checkpoints.

### Step-500 instruction-following detail

| IFEval scoring level | Strict accuracy | Loose accuracy |
|---|---:|---:|
| Entire prompt | 76.34% | 79.11% |
| Individual instruction | 82.73% | 84.89% |

A prompt passes when its response satisfies all of its checked instructions. The evaluator reports the mean of the four accuracies as the final IFEval score.

### Training rewards over 500 updates

![Instruction, math, and code rewards averaged over the trailing 25 GRPO steps](runs/grpo/training-rewards.png)

Each line averages the four sampled answers for its task at each update and then averages over the trailing 25 updates. Prompts changed every step, so each window reflects both the model and the difficulty of its recent prompts. Math rewards were generally higher late in training, alongside the largest benchmark gain. Code also earned higher rewards in many later windows. Its training reward allowed partial credit for passing some tests, while MBPP counted a problem as solved only when all required tests passed.

### Published checkpoints and evaluation data

| Checkpoint | Published Tinker sampler path | Metrics and per-example scores |
|---|---|---|
| SFT | `tinker://9574f279-2f6d-5ab7-a159-09580e0ca3be:train:0/sampler_weights/sft` | [SFT evaluation JSON](runs/sft/sft_results.json) |
| GRPO step 150 | `tinker://3b77c497-6807-521e-bb9b-233e77cbcec3:train:0/sampler_weights/grpo-0150` | [Step-150 evaluation JSON](runs/grpo/extension_results-0150.json) |
| GRPO step 500 | `tinker://8d7f9904-634f-51b7-aef3-f67ca01b686b:train:0/sampler_weights/grpo-0500` | [Step-500 evaluation JSON](runs/grpo/extension_results-0500.json) |
