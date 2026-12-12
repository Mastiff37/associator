import unittest
import torch
from batch_trajectory import BatchTrajectory, objective
from plot_stage10 import load
from stage10 import stage_case


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(99)
        self.model = BatchTrajectory()
        _, self.raw, self.h, self.y = stage_case(3000023, wrong_tracks=True)

    def test_permutations_and_loss(self):
        logits, error = self.model(self.raw, self.h)
        order = torch.randperm(len(self.y))
        names = torch.cat((torch.randperm(12),torch.tensor([12])))
        live = self.h[self.h != 12].unique()
        columns = torch.cat((names[live].argsort(), torch.arange(len(live), logits.shape[1])))
        out = self.model(tuple(x[order] for x in self.raw), names[self.h[order]])
        torch.testing.assert_close(out[0], logits[order][:, columns], atol=2e-5, rtol=1e-5)
        # Rename truth independently of the proposals.
        torch.testing.assert_close(objective(out, names[names[self.y[order]]]),
                                   objective((logits, error), self.y))

    def test_ragged_mixed_j_sign_and_blind_control(self):
        t, _, _ = self.raw
        rows = torch.randn(len(t), 3, 5)
        valid = torch.rand(len(t), 3) > .4
        valid[:, 0] = True
        raw = (t, rows, valid)
        out = self.model(raw, self.h)
        flip = torch.randint(0, 2, (len(t), 3, 1))*2-1
        # Whole-report sign reversal is the encoder's explicit symmetry.
        flip = flip[:, :1]
        reverse = self.model((t, rows*flip, valid), self.h)
        torch.testing.assert_close(out, reverse)
        objective(out, self.y).backward()
        self.assertGreater(self.model.curve.weight.grad.abs().sum().item(), 0.)
        control = BatchTrajectory(projected=False)
        control.load_state_dict(self.model.state_dict())
        ctrl = control(raw, self.h)
        ctrl[0].square().mean().backward()
        self.assertIsNone(control.curve.weight.grad)
        self.assertGreater((out[0]-ctrl[0]).abs().max().item(), 0.)
        torch.testing.assert_close(out[1], ctrl[1])

    def test_basis_readout_rank_deficiency_padding_and_gradients(self):
        from batch_trajectory import NeuralBasisReadout
        model = NeuralBasisReadout()
        t, rows, valid = self.raw
        rng = torch.Generator().manual_seed(120)
        extra = torch.randn(len(t), 2, 5, generator=rng)
        mask = torch.rand(len(t), 2, generator=rng) > .3
        padded = torch.cat((rows, extra), dim=1)
        valid = torch.cat((valid, mask), dim=1)
        output = model((t, padded, valid), self.h)
        changed = padded.clone()
        changed[~valid] = 400.
        order = torch.randperm(len(t), generator=rng)
        new = model((t[order], changed[order], valid[order]), self.h[order])
        torch.testing.assert_close(new[0], output[0][order], rtol=3e-4, atol=3e-4)
        objective(output, self.y).backward()
        for weight in (model.log_ridge, model.influence[-1].weight, model.time_basis[-1].weight):
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().sum().item(), 0.)
        # The scalar lane case is rank deficient in the velocity columns.
        out = model(self.raw, self.h)
        self.assertTrue(torch.isfinite(out[0]).all())

    def test_predictive_readout_block_deletion(self):
        from batch_trajectory import delete_block_residual, NeuralBasisReadout
        a = torch.randn(9, 5, dtype=torch.float64)
        z = torch.randn(9, dtype=a.dtype)
        w = torch.rand_like(z)
        ridge = torch.eye(5, dtype=a.dtype)*.3
        def fit(design, obs, weights):
            normal = design.T @ (weights[:, None]*design) + ridge
            return normal, torch.linalg.solve(normal, design.T @ (weights*obs))
        normal, full = fit(a, z, w)
        _, omitted = fit(a[3:], z[3:], w[3:])
        delta = delete_block_residual(normal[None], torch.tensor([0]), a[None, :3],
                                      w[None, :3], (z[:3]-a[:3] @ full)[None])
        torch.testing.assert_close(delta[0], z[:3]-a[:3] @ omitted)
        model = NeuralBasisReadout(deleted=True)
        out = model(self.raw, self.h)
        objective(out, self.y).backward()
        self.assertTrue(torch.isfinite(model.influence[-1].weight.grad).all())

    def test_presence_control_warm_logits_and_permutation(self):
        from batch_trajectory import PresenceReadout
        model = PresenceReadout()
        control = PresenceReadout(use_presence=False)
        control.load_state_dict(model.state_dict())
        output = model(self.raw, self.h)
        torch.testing.assert_close(output, control(self.raw, self.h))
        shuffled = torch.cat((torch.randperm(12),torch.tensor([12])))
        torch.testing.assert_close(objective(output, self.y),
                 objective(model(self.raw, shuffled[self.h]), shuffled[shuffled[self.y]]))
        objective(output, self.y).backward()
        self.assertGreater(model.existence[-1].weight.grad.abs().sum().item(), 0.)
