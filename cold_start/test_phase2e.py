"""Unit tests for Phase 2E ClosedLoopKFRefinerV2: invariances, zero-leakage AST scan, multi-orphan diversity."""
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from core import Report, pack
from e2e_tests.helpers import activate_zero_linear_layers, scan_source_compliance
from maneuver import MOTION
from markov_scene import MARKOV_EVAL_MOTION, markov_scene
from model_v3 import TraceSlotAssociatorV3
from phase2_refiner import phase2_unrolled_loss
from phase2e_refiner import ClosedLoopKFRefinerV2, load_phase2_checkpoint, run_phase2e_pipeline
from threeway_scene import scene


class TestPhase2ERefiner(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2029)
        self.p1 = TraceSlotAssociatorV3(
            d_model=64, n_heads=4, n_layers=4, num_slots=12, slot_iters=3, prop_heads=6
        ).eval()
        self.p2 = ClosedLoopKFRefinerV2(d_model=64, prop_heads=6, d_slot=56, slot_heads=4).eval()
        activate_zero_linear_layers(self.p2, seed=515, std=0.05)

    def test_zero_leakage_ast_scan(self):
        v_p2e = scan_source_compliance(ROOT / "cold_start/phase2e_refiner.py", "PHASE2_MODEL_FORBIDDEN")
        v_rkf = scan_source_compliance(ROOT / "cold_start/robust_kf_evidence.py", "PHASE2_MODEL_FORBIDDEN")
        self.assertEqual(v_p2e, [], f"phase2e_refiner leakage: {v_p2e}")
        self.assertEqual(v_rkf, [], f"robust_kf_evidence leakage: {v_rkf}")

    def test_row_sign_invariance_varying_j(self):
        reports, raw, _, _, _, _, sigmas, _ = markov_scene(99002, n_cars=4, varying_j=True)
        with torch.no_grad():
            r1 = run_phase2e_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)
        rng = np.random.default_rng(17)
        flipped = [
            Report(r.time, r.z * s, r.J * s[:, None])
            for r in reports
            for s in [rng.choice([-1.0, 1.0], size=r.z.shape)]
        ]
        with torch.no_grad():
            r2 = run_phase2e_pipeline(self.p1, self.p2, flipped, pack(flipped), sigmas, MARKOV_EVAL_MOTION, n_passes=2)
        self.assertLess((r1["logits"] - r2["logits"]).abs().max().item(), 1e-4)

    def test_report_permutation_equivariance_with_ties(self):
        reports, raw, _, _, _, _, sigmas, _ = scene(77002, 0.15)
        with torch.no_grad():
            r1 = run_phase2e_pipeline(self.p1, self.p2, reports, raw, sigmas, MOTION, n_passes=2)
        rng = np.random.default_rng(31)
        perm = rng.permutation(len(reports))
        inv = np.argsort(perm)
        r_perm = [reports[i] for i in perm]
        s_perm = [sigmas[i] for i in perm]
        with torch.no_grad():
            r2 = run_phase2e_pipeline(self.p1, self.p2, r_perm, pack(r_perm), s_perm, MOTION, n_passes=2)
        self.assertLess((r1["logits"] - r2["logits"][inv]).abs().max().item(), 1e-4)

    def test_slot_permutation_equivariance_12_slots(self):
        reports, raw, _, _, _, _, sigmas, _ = markov_scene(99002, n_cars=4, varying_j=True)
        with torch.no_grad():
            r1 = run_phase2e_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)
            perm = torch.tensor([7, 2, 11, 0, 5, 9, 1, 8, 3, 10, 4, 6])
            orig = self.p1.slot_init.data.clone()
            self.p1.slot_init.data.copy_(orig[perm])
            r2 = run_phase2e_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)
            self.p1.slot_init.data.copy_(orig)
        self.assertLess((r1["logits"][:, perm] - r2["logits"][:, :-1]).abs().max().item(), 1e-4)
        self.assertLess((r1["logits"][:, -1] - r2["logits"][:, -1]).abs().max().item(), 1e-4)

    def test_multi_orphan_distinctness_and_backward(self):
        # Verify empty slots receive distinct multi-orphan targets when >= 2 modes exist
        n, k = 80, 12
        torch.manual_seed(42)
        h = torch.randn(n, 64)
        aff = torch.zeros((n, 32))
        aff[:40, 0] = 1.0
        aff[40:, 1] = 1.0
        orphan_score = torch.full((n,), 0.9)
        p_real = torch.full((n,), 0.9)
        logits_prev = torch.full((n, k + 1), -3.0)
        logits_prev[:, 0] = -10.0  # slot 0..11 distinct ranks, >= 2 empty
        for sk in range(k):
            logits_prev[:, sk] = -2.0 - 0.1 * sk
        probs_prev = logits_prev.softmax(-1)
        inc_cnt = torch.zeros(k)
        inc_cnt[0] = 20
        has_kf = torch.zeros(k, dtype=torch.bool)
        has_kf[0] = True
        oh, oc, om, og, is_emp = self.p2._multi_orphan_targets(
            h, aff, 8.0, -1.0, orphan_score, p_real, probs_prev, logits_prev, inc_cnt, has_kf
        )
        self.assertTrue(bool(is_emp[1] and is_emp[2]))
        self.assertGreater(float(og[1]), 0.8)
        # Mode assigned to slot 1 vs slot 2 must target distinct clusters!
        diff_modes = (oh[1] - oh[2]).abs().max().item()
        self.assertGreater(diff_modes, 0.2, "Multi-orphan modes should be distinct across empty slots")

        # Empty, 0-car, 6-car backward + timing + reload
        r0 = run_phase2e_pipeline(self.p1, self.p2, [], pack([]), [], MOTION, n_passes=2)
        self.assertEqual(len(r0["pred"]), 0)

        self.p2.train()
        reports, raw, _, _, src, _, sigmas, _ = markov_scene(99002, n_cars=6, varying_j=True)
        t0 = time.perf_counter()
        res = run_phase2e_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=6)
        loss, m = phase2_unrolled_loss(res["pass_logits"], torch.from_numpy(src))
        loss.backward()
        dt = (time.perf_counter() - t0) * 1000
        self.assertTrue(torch.isfinite(loss))
        print(f"Phase2E 6-car N={len(src)} 6-pass fwd+bwd in {dt:.1f} ms | params={sum(p.numel() for p in self.p2.parameters()):,} | {m}")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "p2e.pt"
            torch.save({"config": self.p2.config(), "model": self.p2.state_dict()}, p)
            m_ld, _ = load_phase2_checkpoint(p)
            self.p2.eval()
            with torch.no_grad():
                r_a = run_phase2e_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)["logits"]
                r_b = run_phase2e_pipeline(self.p1, m_ld, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)["logits"]
                self.assertLess((r_a - r_b).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
