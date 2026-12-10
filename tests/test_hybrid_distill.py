import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from training import hybrid_distill as h


class HybridTests(unittest.TestCase):
    def test_code500_starts_from_hybrid_and_trains_once(self):
        rows = [dict(task=s, id=f"{s}-{i}", messages=[], teacher_target="T",
                     source="student" if s == "instruction" else "teacher",
                     **({"student_target": "S"} if s == "instruction" else {}))
                for s, count in h.CODE500_QUOTAS.items() for i in range(count)]
        parent = dict(steps=114, published=True, training_state="hybrid114-state",
                      checkpoint_path="hybrid114-sampler", base_model="model", renderer_name="role_colon")
        service = Mock()
        client = service.create_training_client_from_state.return_value.result.return_value
        client.save_state.return_value.result.return_value.path = "new-state"
        client.save_weights_for_sampler.return_value.result.return_value.path = "new-sampler"

        def train(tc, batches, steps, lr):
            data = [answer for batch in batches for answer in batch]
            self.assertEqual((steps, data.count("T"), data.count("S")), (32, 425, 75))

        with tempfile.TemporaryDirectory() as tmp, patch.object(h, "ROOT", Path(tmp)/"old"), patch.object(
                h, "CODE500_ROOT", Path(tmp)/"new"), patch.object(h, "get_tokenizer"), patch.object(
                h.renderers, "get_renderer"), patch.object(h.tinker, "ServiceClient", return_value=service), patch.object(
                h, "collect", return_value=rows) as collect, patch.object(h, "train_batches", side_effect=train) as fit, patch.object(
                h, "conversation_to_datum", side_effect=lambda turns, *a, **kw: turns[-1]["content"]):
            (h.ROOT/"hybrid").mkdir(parents=True)
            h.CODE500_ROOT.mkdir()
            h.write_json(h.ROOT/"hybrid/step-0114.json", parent)
            h.run("code500")
            h.run("code500")
            service.create_training_client_from_state.assert_called_once_with("hybrid114-state")
            self.assertEqual(collect.call_args.args[-3:], (h.CODE500_ROOT, h.CODE500_QUOTAS, True))
            fit.assert_called_once()
            self.assertTrue(h.read(h.CODE500_ROOT/"code500/step-0032.json")["published"])

    def test_instruction_targets(self):
        problem = {"prompt": "Write a greeting", "id": "1"}
        for grades, expected in [([1, 1], "student"), ([1, 0], "teacher"), ([0, 1, 1], "student")]:
            with patch.object(h, "sample", side_effect=["teacher", "student", "repair"]), patch.object(
                    h, "instruction_reward", side_effect=[(score, {}) for score in grades]):
                row = h.demonstration("instruction", problem, None, None, None, None, {})
                self.assertEqual(row["source"], expected)
                self.assertEqual(row["teacher_target"], "repair" if len(grades) == 3 else "teacher")

    def test_three_epochs_resume_and_control(self):
        rows = [dict(id=i, task="instruction", source="student", messages=[],
                     student_target="student", teacher_target="teacher") for i in range(600)]
        def batches(client, stream, steps, lr):
            batches = list(stream)
            self.assertEqual((len(batches), steps, sum(map(len, batches))), (38, 38, 600))
            return [v for b in batches for v in b]
        service = Mock()
        client = Mock()
        service.create_training_client_from_state.return_value.result.return_value = client
        service.create_training_client_from_state_with_optimizer.return_value.result.return_value = client
        client.save_state.return_value.result.return_value.path = "state"
        client.save_weights_for_sampler.return_value.result.return_value.path = "sampler"
        seen = []
        def train(*args):
            seen.append(set(batches(*args)))
            if len(seen) == 2:
                raise RuntimeError("interrupted")
        with tempfile.TemporaryDirectory() as tmp, patch.object(h, "ROOT", Path(tmp)), patch.object(
                h, "collect", return_value=rows) as collect, patch.object(h, "get_tokenizer"), patch.object(
                h.renderers, "get_renderer"), patch.object(h.tinker, "ServiceClient", return_value=service), patch.object(
                h, "conversation_to_datum", side_effect=lambda turns, *a, **kw: turns[-1]["content"]), patch.object(
                h, "train_batches", side_effect=train):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                h.run("hybrid")
            h.run("hybrid")
            h.run("teacher")
            self.assertEqual(seen, [{"student"}] * 4 + [{"teacher"}] * 3)
            self.assertEqual(h.read(Path(tmp)/"hybrid/results.json")["steps"], 114)
            collect.assert_called_once()
