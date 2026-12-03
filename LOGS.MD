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

The corrected run completed one optimizer update and published [its checkpoint](runs/grpo/step-0001.json). Each of the three prompts produced four distinct answers. The instruction judge gave all four answers zero, Math-Verify accepted all four math answers, and the code rewards were 1, 1, 1, 0. Only the code group had a nonzero relative reward signal on this step. These are training diagnostics. Full extension benchmark results are pending.

Continue the smoke test to 10 total steps, then compare step 150 against SFT before deciding whether to continue to 500. See the [training commands](README.md#4-run-grpo-from-the-sft-baseline).
