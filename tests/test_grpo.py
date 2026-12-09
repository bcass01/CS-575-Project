"""Regression checks for reward validation and token alignment; no API or Docker needed."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from training.grpo import BETA, collect, update
from training.grpo_data import code_problem
from training.grpo_rewards import instruction_reward, judge_score, math_reward


class RewardsTest(unittest.TestCase):
    def test_final_math_result(self):
        self.assertEqual(math_reward("Compute 5/2.\nANSWER: 2.5", "2.50"), 1)
        self.assertEqual(math_reward("First 2.5.\nANSWER: 25", "2.5"), 0)
        self.assertEqual(math_reward("No final numeric line", "2.5"), 0)

    def test_judge_schema_and_partial_credit(self):
        checks = [{"id": 1, "passed": True, "reason": "Uses bullets"},
                  {"id": 2, "passed": False, "reason": "Missing title"}]
        self.assertEqual(judge_score({"task_attempted": True, "constraints": checks}, 2), 0.5)
        self.assertEqual(judge_score({"task_attempted": False, "constraints": checks}, 2), 0)
        for invalid in [checks[:1], checks[::-1], [checks[0], checks[0]],
                        [checks[0], dict(checks[1], passed="false")]]:
            with self.assertRaises(ValueError):
                judge_score({"task_attempted": True, "constraints": invalid}, 2)

    def test_judge_error_retries(self):
        client, renderer = Mock(), Mock()
        grade = {"task_attempted": True, "constraints": [{"id": 1, "passed": True, "reason": "Met"}]}
        renderer.get_stop_sequences.return_value = ["STOP"]
        renderer.parse_response.side_effect = [({"content": v}, None) for v in ("broken", json.dumps(grade))]
        client.sample.return_value.result.return_value.sequences = [SimpleNamespace(tokens=[1])]
        reward, _ = instruction_reward(client, renderer, {"prompt": "task", "constraints": ["rule"]}, "answer")
        self.assertEqual((reward, client.sample.call_count), (1, 2))

    def test_require_real_python_assertions(self):
        row = dict(average_test_score="1", unit_tests='["# no checks"]',
                   output="def add(x): return x+1", input="Increment a number.")
        self.assertIsNone(code_problem(row))
        row["unit_tests"] = '["assert add(1) == 2"]'
        self.assertEqual(code_problem(row)["interface"], "add")


class UpdateTest(unittest.TestCase):
    def test_pilot_keeps_both_code_groups_and_skips_instruction_judge(self):
        from training.math_code_pilot import slots

        policy, reference, renderer = Mock(), Mock(), Mock()
        renderer.build_generation_prompt.return_value.to_ints.return_value = [10]
        renderer.get_stop_sequences.return_value = ["STOP"]
        renderer.parse_response.return_value = ({"content": "answer"}, None)
        policy.sample.return_value.result.return_value.sequences = [SimpleNamespace(tokens=[20], logprobs=[-1])]
        code = [dict(prompt="task", id=i, tests=["assert True"], interface="f") for i in range(100)]
        math = [dict(prompt="task", id=i, gold="1") for i in range(50)]
        pool = {"code": {"examples": code}, "math": {"examples": math}}
        with patch("training.grpo.code_reward", return_value=1), patch("training.grpo.math_reward", return_value=0):
            samples, audit = collect(50, pool, policy, reference, None, renderer, None, slots(50))
        self.assertEqual([group["prompt_id"] for group in audit.values()], [98, 99, 49])
        self.assertEqual([sample[3] for sample in samples], [1] * 8 + [0] * 4)

    def test_four_independent_draws_per_prompt(self):
        policy, reference, renderer = Mock(), Mock(), Mock()
        renderer.build_generation_prompt.return_value.to_ints.return_value = [10]
        renderer.get_stop_sequences.return_value = ["STOP"]
        renderer.parse_response.return_value = ({"content": "text"}, None)
        policy.sample.return_value.result.return_value.sequences = [SimpleNamespace(tokens=[20], logprobs=[-2.0])]
        examples = {"instruction": {}, "code": {"interface": "f", "tests": ["assert f()"]}, "math": {"gold": "5"}}
        pool = {k: {"examples": [dict(v, id=k, prompt="task")]} for k, v in examples.items()}
        with patch("training.grpo.instruction_reward", return_value=(1.0, {})), patch(
            "training.grpo.code_reward", return_value=0.5
        ):
            samples, _ = collect(1, pool, policy, reference, Mock(), renderer, Mock())
        calls = policy.sample.call_args_list
        self.assertEqual(len(samples), 12)
        self.assertEqual(len({call.args[2].seed for call in calls}), 12)
        self.assertTrue(all(call.args[1] == 1 for call in calls))

    def test_mask_normalization_frozen_reference_and_combined_gradient(self):
        client = Mock()
        samples = []
        for i, reward in enumerate([0, 1, 0, 1] + [1] * 4):
            n = 1 + i % 2
            ref = Mock()
            ref.result.return_value = [None, -2] + [-1.0] * n
            samples.append(([10, 11] + [20] * n, [-2.0] * n, ref, reward))

        def custom(datums, loss_fn):
            logps = [torch.full((d.model_input.length,), -2.0, requires_grad=True) for d in datums]
            loss, metrics = loss_fn(datums, logps)
            loss.backward()
            expected = BETA * (1 - torch.exp(torch.tensor(1.0)).item()) / 12
            for lp in logps:
                self.assertEqual(lp.grad[0], 0)
                torch.testing.assert_close(lp.grad[1:], torch.full_like(lp[1:], expected))
            result = Mock()
            result.result.return_value.metrics = metrics
            return result

        client.forward_backward_custom.side_effect = custom
        tokens, _ = update(client, samples)
        self.assertEqual(tokens, 12)
        data, loss, clip = client.forward_backward.call_args.args
        self.assertEqual((loss, clip), ("ppo", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}))
        for i, datum in enumerate(data):
            fields = datum.loss_fn_inputs
            self.assertEqual(fields["target_tokens"].data, samples[i][0][1:])
            self.assertEqual(fields["logprobs"].data, [0.0] + samples[i][1])
            advantages = fields["advantages"].data
            self.assertEqual(advantages[0], 0)
            expected = ((1 if i % 2 else -1) * 0.8660254 / 12) if i < 4 else 0
            for value in advantages[1:]:
                self.assertAlmostEqual(value, expected, places=6)
        client.optim_step.assert_called_once()


if __name__ == "__main__":
    unittest.main()
