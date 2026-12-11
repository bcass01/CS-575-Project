# Multi-task fine-tuning log

**December 2–3, 2026.** We fine-tuned `Qwen/Qwen3.5-9B-Base` on Tinker to produce one supervised fine-tuning (SFT) checkpoint for instruction following, math reasoning, and Python generation. It cleared all three public benchmark targets.

**December 4 outcome.** We completed 500 GRPO updates, published and evaluated the resulting checkpoint, and audited all 500 training steps. Step 500 gained 3.43 percentage points on IFEval and 7.20 on MATH-500 over SFT while matching SFT on MBPP. It is our recommended submission checkpoint. The public evaluations and diagnostics are complete. Staff evaluate held-out performance separately.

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

## Code performance and reward diagnostics — December 4, 2026

### What changed on MBPP?

Matching all 257 evaluation problems by ID showed that steps 150 and 500 both passed 177 and both failed 63. Step 500 gained seven passes and lost ten, a net loss of three. Of the ten regressions, six answers failed assertions and four defined a function with a different spelling or capitalization from the required name. Across all 73 failures at step 500, the evaluator recorded 59 assertion failures, ten name errors, three type errors and one index error. All 257 generations stopped normally. The saved evaluations establish which outcomes changed. They do not establish the cause of a training change.

### How often could GRPO distinguish answers?

We audited one group of four sampled answers per task per step across all 500 steps (1,500 groups, 6,000 answers). A mixed group contains at least two distinct rewards. A tied group gives zero relative reward advantage to all four answers, although the KL penalty can still contribute to the update.

| Task | Steps 1–150 mixed | Steps 151–300 mixed | Steps 301–500 mixed | All 500 mixed | All four scored 0 | All four scored 1 | Tied partial reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Instruction | 78/150 | 80/150 | 87/200 | 245 (49.0%) | 28 | 177 | 50 |
| Math | 78/150 | 67/150 | 67/200 | 212 (42.4%) | 35 | 253 | 0 |
| Code | 104/150 | 93/150 | 101/200 | 298 (59.6%) | 15 | 180 | 7 |

Code produced the most mixed groups overall. Its mixed rate fell from 69.3% early to 50.5% late. In the final 200 code groups, all four answers passed every existing test on 90 prompts (45%). The rate measures how often the grader expressed a preference. Whether it preferred the more generally correct program is a separate question.

### Did extra tests change the code rankings?

We randomly sampled 30 of the 500 eligible code groups (seed 73). For each group we rescored the four saved answers on a random half of the existing assertions, rounded down, and compared those scores with the recorded full-suite rewards. A separate pilot added two new, independently specified edge cases to each of four training prompts from the smoke test.

| Probe | Result |
|---|---:|
| Answers perfect on the subset that failed at least one full-suite test | 2/75 |
| Answer pairs tied on the subset that the full suite separated | 11/114 |
| Strict ranking reversals between subset and full suite | 0/180 pairs |
| Originally perfect answers that failed a new smoke-prompt edge case | 0/11 |
| Originally tied pairs separated by the new edge cases | 0/13 |

The existing tests distinguished some answers that a smaller suite scored equally. The fresh cases exposed no additional failures on the four smoke prompts. That pilot is too small to establish whether the 90 late all-pass groups reflect easy prompts or gaps in test coverage. A proposed follow-up is to sample 30 of those late groups and check the answers against new, independently validated edge cases. That additional edge-case experiment remained open at the time of this diagnostic.

To reproduce the completed diagnostic, use a compute allocation with the configured code-grading container, the original prompt cache and all 500 per-step logs. The diagnostic reuses saved completions without Tinker sampling or training. [Diagnostic script](scripts/diagnose_grpo.py)

```bash
python -u -m scripts.diagnose_grpo --code-sample 30
```

## Post-GRPO distillation and hybrid training — December 2026

Starting from GRPO step 500, we fine-tuned on 1,500 verified teacher demonstrations (750 code, 375 math, 375 instruction) for 94 updates. On 100 reserved coding prompts the student passed 93 before distillation and 96 afterward. A subsequent 50-step math-and-code GRPO pilot lowered all three public scores. The hybrid experiment therefore started from the 1,500-example distilled checkpoint. [Distillation results](runs/distill-train1500-c750-m375-i375/results.json) · [Original distillation corpus](runs/distill-train1500-c750-m375-i375/training-data.jsonl.gz)

### Hybrid experiment

We trained for three passes over the same 600 fresh prompts using batch size 16 and learning rate 0.00001. Qwen3.5-397B-A17B supplied verified answers for 300 coding and 150 math problems. Code targets had to pass the supplied tests and two additional reference-checked edge cases. Selection prioritized problems the starting student missed. Of the selected examples, 22 code and 12 math examples corrected a student miss. For the 150 instruction prompts, the student supplied 121 targets and the teacher supplied 29. The student won full-credit ties. [Run configuration and corpus fingerprint](runs/distill-hybrid600/hybrid/config.json)

| Checkpoint | IFEval | MATH-500 | MBPP | Evaluation data |
|---|---:|---:|---:|---|
| Distilled parent | 81.09% | 84.20% | 75.88% | [Scores](runs/distill-train1500-c750-m375-i375/evaluation.json) |
| Separate 50-step GRPO pilot | 80.70% | 82.60% | 75.49% | [Scores](runs/grpo-math-code-pilot/evaluation.json) |
| [Hybrid 38](runs/distill-hybrid600/hybrid/step-0038.json) | 80.61% | 83.80% | 75.10% | [Scores](runs/distill-hybrid600/hybrid/evaluation-0038.json) |
| [Hybrid 76](runs/distill-hybrid600/hybrid/step-0076.json) | 81.42% | 85.40% | 76.26% | [Scores](runs/distill-hybrid600/hybrid/evaluation-0076.json) |
| [Hybrid 114](runs/distill-hybrid600/hybrid/step-0114.json) | **82.30%** | **86.00%** | **76.26%** | [Scores](runs/distill-hybrid600/hybrid/evaluation-0114.json) |

Step 38 scored below the parent across all three tasks. Step 76 exceeded it across all three. By step 114 the model solved 430/500 math problems and 196/257 coding problems, gains of nine and one over the parent. MBPP was unchanged between steps 76 and 114. Each linked hybrid manifest records the published Tinker sampler and resumable training state.

The trainer saved the exact ordered training records in `runs/distill-hybrid600/examples.json` on Duke. The configuration records their SHA-256 over the sorted-key JSON serialization. A separate continuation from step 114 trained for 32 updates on 350 code, 75 math and 75 instruction examples in one pass. It reached 82.78% IFEval, 82.80% MATH-500 (414/500), and 75.88% MBPP (195/257). Relative to its parent, it gained 0.47 percentage points on IFEval, solved 16 fewer math problems and passed one fewer coding problem. Step 114 retained the higher equal-weight mean across the three public benchmarks. [Published checkpoint](runs/distill-hybrid500-c350-m75-i75/code500/results.json) · [Evaluation data](runs/distill-hybrid500-c350-m75-i75/code500/evaluation.json)

## Final result on `manny` — hybrid checkpoint 114

The December 11 full rerun used the updated official role_colon evaluator for both the selected checkpoint and its SFT baseline. Earlier experiment tables above retain their original evaluation settings and scores.

| Checkpoint | IFEval | MATH-500 | MBPP | Equal-weight mean |
|---|---:|---:|---:|---:|
| SFT baseline | 77.42% | 65.00% | 71.60% | 71.34% |
| Hybrid step 114 | 82.15% | 86.00% (430/500) | 76.26% (196/257) | **81.47%** |

Published Tinker sampler: `tinker://8f7e0da2-5d3a-5128-938e-c8c003a39228:train:0/sampler_weights/hybrid-0114`

[Checkpoint manifest](runs/distill-hybrid600/hybrid/step-0114.json) · [Full evaluation](runs/distill-hybrid600/hybrid/evaluation-0114.json)
