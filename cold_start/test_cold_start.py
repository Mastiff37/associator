"""Unit tests for cold-start TraceSlotAssociator: invariances, zero leakage, speed."""
from pathlib import Path
import sys
import time
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from core import Report, pack
from threeway_scene import scene
from model import TraceSlotAssociator, cold_start_loss


class TestTraceSlotAssociator(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.model = TraceSlotAssociator(d_model=64, n_heads=4, n_layers=4, num_slots=8, slot_iters=4).eval()

    def test_row_sign_invariance(self):
        reports, raw, _, _, _, _, _, _ = scene(10003, 0.15)
        with torch.no_grad():
            logits_orig = self.model(raw)
        rng = np.random.default_rng(7)
        flipped = []
        for r in reports:
            s = rng.choice([-1.0, 1.0], size=r.z.shape)
            flipped.append(Report(r.time, r.z * s, r.J * s[:, None]))
        raw_flip = pack(flipped)
        with torch.no_grad():
            logits_flip = self.model(raw_flip)
        diff = (logits_orig - logits_flip).abs().max().item()
        self.assertLess(diff, 1e-4, f"Sign flip changed logits by {diff}")

    def test_permutation_equivariance(self):
        reports, raw, _, _, _, _, _, _ = scene(10002, 0.15)
        rng = np.random.default_rng(99)
        perm = rng.permutation(len(reports))
        inv = np.argsort(perm)
        raw_perm = pack([reports[i] for i in perm])
        with torch.no_grad():
            l1 = self.model(raw)
            l2 = self.model(raw_perm)[inv]
        diff = (l1 - l2).abs().max().item()
        self.assertLess(diff, 1e-4, f"Permutation changed logits by {diff}")

    def test_zero_car_and_empty_scene(self):
        # 0-car clutter-only scene (seed % 4 == 0)
        _, raw, _, _, src, _, _, _ = scene(10000, 0.15)
        self.assertTrue((src < 0).all())
        out = self.model(raw, return_aux=True)
        loss, _ = cold_start_loss(out, torch.from_numpy(src))
        self.assertTrue(torch.isfinite(loss))
        # Empty capture (N=0)
        raw_empty = pack([])
        pred = self.model.predict(raw_empty)
        self.assertEqual(len(pred), 0)

    def test_multi_row_ragged_invariance(self):
        rng = np.random.default_rng(11)
        reps = []
        for i in range(12):
            m = 1 if i % 2 == 0 else 2
            reps.append(Report(float(i) * 0.5, rng.normal(size=(m,)), rng.normal(size=(m, 4))))
        raw1 = pack(reps)
        reps_flip = []
        for r in reps:
            m = len(r.z)
            perm = rng.permutation(m)
            sgn = rng.choice([-1.0, 1.0], size=(m,))
            reps_flip.append(Report(r.time, r.z[perm] * sgn, r.J[perm] * sgn[:, None]))
        raw2 = pack(reps_flip)
        with torch.no_grad():
            l1 = self.model(raw1)
            l2 = self.model(raw2)
        diff = (l1 - l2).abs().max().item()
        self.assertLess(diff, 1e-4, f"Multi-row sign/row-order changed logits by {diff}")

    def test_backward_and_timing(self):
        self.model.train()
        _, raw, _, _, src, _, _, _ = scene(10003, 0.15)
        t0 = time.perf_counter()
        out = self.model(raw, return_aux=True)
        loss, metrics = cold_start_loss(out, torch.from_numpy(src))
        loss.backward()
        dt = time.perf_counter() - t0
        self.assertTrue(torch.isfinite(loss))
        grads = [p.grad.abs().sum().item() for p in self.model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 10)
        self.assertTrue(all(np.isfinite(g) for g in grads))
        print(f"N={len(src)} forward+backward in {dt*1000:.1f} ms | params={sum(p.numel() for p in self.model.parameters()):,} | metrics={metrics}")


if __name__ == "__main__":
    unittest.main()
