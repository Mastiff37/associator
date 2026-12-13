"""Unit tests for Phase 1E TraceSlotAssociatorV4: zero-leakage AST scan, invariances, timing."""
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
from e2e_tests.helpers import activate_zero_linear_layers, scan_source_compliance
from markov_scene import markov_scene
from model_v3 import load_phase1_checkpoint
from model_v4 import TraceSlotAssociatorV4, cold_start_loss_v4
from threeway_scene import scene


class TestTraceSlotAssociatorV4(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2028)
        self.model = TraceSlotAssociatorV4().eval()
        activate_zero_linear_layers(self.model, seed=404, std=0.08)

    def test_zero_leakage_ast_scan(self):
        v = scan_source_compliance(ROOT / "cold_start/model_v4.py", "PHASE1_MODEL_FORBIDDEN")
        self.assertEqual(v, [], f"Leakage violations: {v}")

    def test_row_sign_invariance_6cars_varying_j(self):
        reports, raw, _, _, _, _, _, _ = markov_scene(99003, n_cars=6, varying_j=True)
        with torch.no_grad():
            o1 = self.model(raw, return_aux=True)
        rng = np.random.default_rng(7)
        flipped = [
            Report(r.time, r.z * s, r.J * s[:, None])
            for r in reports
            for s in [rng.choice([-1.0, 1.0], size=r.z.shape)]
        ]
        with torch.no_grad():
            o2 = self.model(pack(flipped), return_aux=True)
        self.assertLess((o1["logits"] - o2["logits"]).abs().max().item(), 1e-4)
        self.assertLess((o1["h"] - o2["h"]).abs().max().item(), 1e-4)

    def test_report_permutation_equivariance_with_ties(self):
        for reports in (scene(77002, 0.15)[0], markov_scene(99002, n_cars=4, varying_j=True)[0]):
            rng = np.random.default_rng(19)
            perm = rng.permutation(len(reports))
            inv = np.argsort(perm)
            with torch.no_grad():
                o1 = self.model(pack(reports), return_aux=True)
                o2 = self.model(pack([reports[i] for i in perm]), return_aux=True)
            self.assertLess((o1["logits"] - o2["logits"][inv]).abs().max().item(), 1e-4)
            self.assertLess((o1["h"] - o2["h"][inv]).abs().max().item(), 1e-4)

    def test_multi_row_ragged_invariance(self):
        rng = np.random.default_rng(42)
        r1, r2 = [], []
        for i in range(20):
            m = (i % 3) + 1
            z = rng.normal(0.0, 0.5, size=(m,))
            J = rng.normal(0.0, 1.0, size=(m, 4))
            r1.append(Report(float(i) * 0.6, z, J))
            p = rng.permutation(m)
            s = rng.choice([-1.0, 1.0], size=(m,))
            r2.append(Report(float(i) * 0.6, z[p] * s, J[p] * s[:, None]))
        with torch.no_grad():
            l1 = self.model(pack(r1))
            l2 = self.model(pack(r2))
        self.assertLess((l1 - l2).abs().max().item(), 1e-4)

    def test_empty_singleton_zero_car_and_checkpoint_reload(self):
        self.assertEqual(len(self.model.predict(pack([]))), 0)
        one = [Report(1.0, np.array([0.2]), np.array([[1.0, 0.0, 0.0, 0.0]]))]
        self.assertEqual(self.model(pack(one)).shape, (1, 13))

        _, raw0, _, _, src0, _, _, _ = markov_scene(99000, n_cars=0)
        out0 = self.model(raw0, return_aux=True)
        loss0, _ = cold_start_loss_v4(out0, torch.from_numpy(src0))
        self.assertTrue(torch.isfinite(loss0))

        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v4.pt"
            torch.save({"config": self.model.config(), "model": self.model.state_dict()}, p)
            m_ld, _ = load_phase1_checkpoint(p)
            _, raw2, _, _, _, _, _, _ = markov_scene(99002, n_cars=2)
            with torch.no_grad():
                self.assertLess((self.model(raw2) - m_ld(raw2)).abs().max().item(), 1e-6)

    def test_6car_backward_and_timing(self):
        self.model.train()
        _, raw, _, _, src, _, _, _ = markov_scene(99003, n_cars=6, varying_j=True)
        t0 = time.perf_counter()
        out = self.model(raw, return_aux=True)
        loss, metrics = cold_start_loss_v4(out, torch.from_numpy(src))
        loss.backward()
        dt = (time.perf_counter() - t0) * 1000
        self.assertTrue(torch.isfinite(loss))
        print(
            f"V4 6-car N={len(src)} fwd+bwd in {dt:.1f} ms | "
            f"params={sum(p.numel() for p in self.model.parameters()):,} | metrics={metrics}"
        )


if __name__ == "__main__":
    unittest.main()
