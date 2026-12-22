from __future__ import annotations

import unittest
from unittest.mock import patch

from hanorec.trainer.math import hanorec_dpo_terms

try:
    import torch
except ImportError:
    torch = None
else:
    from hanorec.trainer.dpo import hanorec_dpo_loss


@unittest.skipIf(torch is None, "Requires PyTorch")
class NativeLossTest(unittest.TestCase):
    def setUp(self):
        self.data = [
            torch.tensor(row, dtype=torch.float64, requires_grad=True)
            for row in [
                [-3.0, -2.0, -1.0, -4.0],
                [-1.0, -1.5, -3.0, -6.0],
                [-1.5, -2.5, -1.5, -4.0],
                [-2.0, -1.5, -2.5, -4.0],
                [0.8, 1.2, 1.1, 0.9],
            ]
        ]

    def test_matches_equations_and_only_differentiates_policy(self):
        loss, metrics = hanorec_dpo_loss(*self.data)
        pc, pr, rc, rr, h = self.data
        terms = hanorec_dpo_terms(
            policy_chosen=pc.tolist(), policy_rejected=pr.tolist(),
            reference_chosen=rc.tolist(), reference_rejected=rr.tolist(),
            hardness=h.tolist(), beta0=0.1,
        )
        self.assertAlmostEqual(loss.item(), sum(terms["losses"]) / 4)
        self.assertAlmostEqual(metrics["responsiveness"], terms["responsiveness"])
        self.assertAlmostEqual(metrics["beta"], sum(terms["betas"]) / 4)
        loss.backward()
        betas = h.new_tensor(terms["betas"])
        expected = -betas * torch.sigmoid(-betas * ((pc - rc) - (pr - rr))) / 4
        torch.testing.assert_close(pc.grad, expected)
        torch.testing.assert_close(pr.grad, -expected)
        for frozen in (rc, rr, h):
            self.assertIsNone(frozen.grad)

    def test_mixed_precision_and_zero_reward_gaps(self):
        zeros = torch.zeros(4, dtype=torch.bfloat16)
        loss, metrics = hanorec_dpo_loss(zeros, zeros, zeros, zeros, torch.ones_like(zeros))
        self.assertEqual(loss.dtype, torch.float32)
        self.assertAlmostEqual(loss.item(), 0.69314718)
        self.assertAlmostEqual(metrics["responsiveness"], 1)

    def test_optional_mean_protection_is_continuous_near_cancellation(self):
        zeros = torch.zeros(4, dtype=torch.float64)
        betas = []
        for offset in (-1e-5, 0, 1e-5):
            pc = torch.tensor([-4, -4, -4, -1 + offset], dtype=torch.float64)
            pr = torch.tensor([-3, -3, -3, -4], dtype=torch.float64)
            _, metrics = hanorec_dpo_loss(pc, pr, zeros, zeros, torch.ones_like(pc), mean_rtol=0.05)
            betas.append(metrics["beta"])
        self.assertLess(max(betas) - min(betas), 1e-4)
        self.assertGreater(min(betas), 0.01)

    def test_rejects_invalid_inputs(self):
        for invalid in [
            [t[:2] for t in self.data],
            [*self.data[:4], torch.ones(4, 1)],
            [*self.data[:4], torch.zeros(4)],
            [torch.full((4,), float("nan")), *self.data[1:]],
        ]:
            with self.assertRaises(ValueError):
                hanorec_dpo_loss(*invalid)

    def test_unequal_rank_sizes_match_full_batch_after_ddp_averaging(self):
        loss, metrics = hanorec_dpo_loss(*self.data)
        loss.backward()
        pc, pr, rc, rr, h = [t.detach() for t in self.data]
        rows = torch.stack([pc - rc, pr - rr, h], 1)
        slices = [slice(0, 1), slice(1, 4)]
        gradients = []
        for rank, part in enumerate(slices):
            def all_gather(outputs, local, group):
                for idx, bounds in enumerate(slices):
                    chunk = rows[bounds]
                    if local.ndim == 1:
                        outputs[idx].fill_(len(chunk))
                    else:
                        outputs[idx][:len(chunk)].copy_(chunk)
                torch.testing.assert_close(local[:len(rows[part])], outputs[rank][:len(rows[part])])

            local_inputs = [t[part].detach().requires_grad_() for t in self.data]
            with patch.multiple(
                torch.distributed, is_available=lambda: True, is_initialized=lambda: True,
                get_world_size=lambda group: 2, all_gather=all_gather,
            ):
                value, observed = hanorec_dpo_loss(*local_inputs)
            self.assertEqual(observed, metrics)
            torch.testing.assert_close(value, loss)
            value.backward()
            gradients.append(local_inputs[0].grad)
        torch.testing.assert_close(torch.cat(gradients) / 2, self.data[0].grad)


if __name__ == "__main__":
    unittest.main()
