import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from training import distill as d


class DistillTests(unittest.TestCase):
    def test_reference_checks(self):
        self.assertIsNone(d.signature("def typo(x): return x", "f"))
        self.assertEqual(d.signature("def f(x: int): return x", "f"),
                         d.signature("def f(x): return 1", "f"))
        self.assertNotEqual(d.signature("def f(x=2): pass", "f"),
                            d.signature("def f(x): pass", "f"))
        cases = json.dumps([{"args": [1], "expected": 1}, {"args": [-1], "expected": -1}])
        self.assertFalse(d.edge_tests(cases, "f", ["assert f(1) == 1"]))
        self.assertEqual(len(d.edge_tests(cases, "f", [])), 2)

    def test_smoke_orchestration(self):
        parent = {"published": True, "steps": 500, "base_model": d.MODEL, "renderer_name": "role_colon",
                  "training_state": "parent-state", "checkpoint_path": "parent-sampler"}
        service = MagicMock()
        client = service.create_training_client_from_state.return_value.result.return_value
        client.save_state.return_value.result.return_value.path = "new-state"
        client.save_weights_for_sampler.return_value.result.return_value.path = "new-sampler"
        renderer = MagicMock()
        renderer.build_generation_prompt.return_value.length = 12
        def problems(skill, split, *args):
            p = dict(prompt="toy question", id=f"{skill}-{split}")
            if skill == "math":
                p["gold"] = "4"
            if skill == "code":
                p.update(interface="f", reference="def f(x): return x", tests=["assert f(2)==2"],
                         signature=d.signature("def f(x): return x", "f"))
            if skill == "instruction":
                return iter([dict(p, id="ungradable"), p])
            return iter([p])
        def generate(client, renderer, turns, *args):
            guide = turns[0]["content"]
            if guide == d.EDGE_GUIDE:
                return '[{"args":[0],"expected":0},{"args":[1],"expected":1}]'
            if guide == d.GUIDE["math"]:
                return "2+2=4\nANSWER: 4"
            return "def f(x): return x"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name, value in [("step-0500", parent), ("sft-prompt-hashes", []),
                                ("prompts", {k: {"examples": [{"id":"old"}]*500} for k in d.SOURCES})]:
                d.write_json(out / f"{name}.json", value)
            with (patch.object(d, "GRPO", out), patch.object(d, "benchmark_phrases", return_value={}),
                  patch.object(d, "candidates", side_effect=problems), patch.object(d, "sample", side_effect=generate),
                  patch.object(d, "code_reward", return_value=1), patch.object(d, "instruction_reward", side_effect=[d.MalformedJudgeGrade(), (1, {})]),
                  patch.object(d, "get_tokenizer"), patch.object(d.renderers, "get_renderer", return_value=renderer),
                  patch.object(d.tinker, "ServiceClient", return_value=service), patch.object(d, "conversation_to_datum"),
                  patch.object(d, "train_batches") as fit):
                d.run("smoke", out)
                d.run("smoke", out)
                fit.assert_called_once()
                service.create_training_client_from_state.assert_called_once_with("parent-state")
                result = d.read(out / "results.json")
                self.assertEqual((result["steps"], result["before"], result["after"]), (1, 1, 1))
                self.assertTrue(result["published"])
                rejected = d.read(out / "audit/smoke-instruction-ungradable.json")
                self.assertFalse(rejected["accepted"])
                self.assertEqual(rejected["reason"], "malformed judge grade")
