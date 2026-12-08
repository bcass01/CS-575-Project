import math
import unittest
import torch
from training.offline_preferences import dpo_loss


class TestDPO(unittest.TestCase):
    def test_reference_initialization_prompt_mask_and_preference_direction(self):
        chosen = torch.tensor([-3., -2., -1.], requires_grad=True)
        rejected = torch.tensor([-4., -5.], requires_grad=True)
        masks, refs = [[0, 1, 1], [0, 1]], [[-2., -1.], [-5.]]
        loss, _ = dpo_loss([chosen, rejected], masks, refs, 0.1)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        torch.testing.assert_close(chosen.grad, torch.tensor([0., -.05, -.05]))
        torch.testing.assert_close(rejected.grad, torch.tensor([0., .05]))
