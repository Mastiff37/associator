"""Unit tests for Phase 2 ClosedLoopKFRefiner: invariances, zero-leakage, multi-pass stability."""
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
from maneuver import MOTION
from markov_scene import MARKOV_EVAL_MOTION, markov_scene
from model_v3 import TraceSlotAssociatorV3
from phase2_refiner import ClosedLoopKFRefiner, phase2_unrolled_loss, run_cold_start_pipeline
from threeway_scene import scene


class TestPhase2Refiner(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(999)
        self.p1 = TraceSlotAssociatorV3(
            d_model=64, n_heads=4, n_layers=4, num_slots=12, slot_iters=3, prop_heads=6
        ).eval()
        self.p2 = ClosedLoopKFRefiner(d_model=64, prop_heads=6, d_slot=48, slot_heads=4).eval()
        # Activate non-zero residual heads to verify invariances through every branch!
        with torch.no_grad():
            for mod in (
                self.p2.pair_out,
                self.p2.clutter_head[-1],
                self.p2.prop_track_mlp[-1],
                self.p2.prop_clutter_mlp[-1],
                self.p2.keep_gate[-1],
            ):
                mod.weight.normal_(0.0, 0.05)
                mod.bias.normal_(0.0, 0.02)

    def test_row_sign_invariance(self):
        reports, raw, _, _, _, _, sigmas, _ = markov_scene(99002, n_cars=4, varying_j=True)
        with torch.no_grad():
            r1 = run_cold_start_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)
        rng = np.random.default_rng(13)
        flipped = [
            Report(r.time, r.z * s, r.J * s[:, None])
            for r in reports
            for s in [rng.choice([-1.0, 1.0], size=r.z.shape)]
        ]
        with torch.no_grad():
            r2 = run_cold_start_pipeline(self.p1, self.p2, flipped, pack(flipped), sigmas, MARKOV_EVAL_MOTION, n_passes=2)
        diff = (r1["logits"] - r2["logits"]).abs().max().item()
        self.assertLess(diff, 1e-4, f"Sign flip changed Phase 2 logits by {diff}")

    def test_report_permutation_equivariance_with_ties(self):
        reports, raw, _, _, _, _, sigmas, _ = scene(77002, 0.15)
        with torch.no_grad():
            r1 = run_cold_start_pipeline(self.p1, self.p2, reports, raw, sigmas, MOTION, n_passes=2)
        rng = np.random.default_rng(29)
        perm = rng.permutation(len(reports))
        inv = np.argsort(perm)
        r_perm = [reports[i] for i in perm]
        s_perm = [sigmas[i] for i in perm]
        with torch.no_grad():
            r2 = run_cold_start_pipeline(self.p1, self.p2, r_perm, pack(r_perm), s_perm, MOTION, n_passes=2)
        diff = (r1["logits"] - r2["logits"][inv]).abs().max().item()
        self.assertLess(diff, 1e-4, f"Report permutation changed Phase 2 logits by {diff}")

    def test_slot_permutation_equivariance(self):
        reports, raw, _, _, _, _, sigmas, _ = markov_scene(99002, n_cars=3)
        with torch.no_grad():
            r1 = run_cold_start_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)
            perm = torch.tensor([7, 2, 11, 0, 5, 9, 1, 8, 3, 10, 4, 6])
            orig = self.p1.slot_init.data.clone()
            self.p1.slot_init.data.copy_(orig[perm])
            r2 = run_cold_start_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)
            self.p1.slot_init.data.copy_(orig)
        diff_t = (r1["logits"][:, perm] - r2["logits"][:, :-1]).abs().max().item()
        diff_c = (r1["logits"][:, -1] - r2["logits"][:, -1]).abs().max().item()
        self.assertLess(diff_t, 1e-4, f"Slot perm changed Phase 2 track logits by {diff_t}")
        self.assertLess(diff_c, 1e-4, f"Slot perm changed Phase 2 clutter logits by {diff_c}")

    def test_empty_and_zero_car_and_backward(self):
        # Empty capture
        r0 = run_cold_start_pipeline(self.p1, self.p2, [], pack([]), [], MOTION, n_passes=2)
        self.assertEqual(len(r0["pred"]), 0)
        # 0-car scene + backward
        self.p2.train()
        reports, raw, _, _, src, _, sigmas, _ = markov_scene(99000, n_cars=0)
        res = run_cold_start_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=2)
        loss, _ = phase2_unrolled_loss(res["pass_logits"], torch.from_numpy(src))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

        # 5-car backward + timing
        self.p2.zero_grad()
        reports, raw, _, _, src, _, sigmas, _ = markov_scene(99002, n_cars=5, varying_j=True)
        t0 = time.perf_counter()
        res = run_cold_start_pipeline(self.p1, self.p2, reports, raw, sigmas, MARKOV_EVAL_MOTION, n_passes=3)
        loss, m = phase2_unrolled_loss(res["pass_logits"], torch.from_numpy(src))
        loss.backward()
        dt = (time.perf_counter() - t0) * 1000
        self.assertTrue(torch.isfinite(loss))
        print(f"Phase2 5-car N={len(src)} 3-pass fwd+bwd in {dt:.1f} ms | params={sum(p.numel() for p in self.p2.parameters()):,} | {m}")

    def test_phase2c_pass_cond_and_kin_slot_invariances(self):
        torch.manual_seed(1234)
        p2c = ClosedLoopKFRefiner(
            d_model=64, prop_heads=6, d_slot=64, slot_heads=4, pass_cond=True, kin_slot=True
        ).eval()
        with torch.no_grad():
            for mod in (
                p2c.pair_out,
                p2c.clutter_head[-1],
                p2c.prop_track_mlp[-1],
                p2c.prop_clutter_mlp[-1],
                p2c.keep_gate[-1],
            ):
                mod.weight.normal_(0.0, 0.05)
                mod.bias.normal_(0.0, 0.02)
        sched = [0.30, 0.05]
        reports, raw, _, _, src, _, sigmas, _ = markov_scene(99002, n_cars=4, varying_j=True)
        with torch.no_grad():
            r1 = run_cold_start_pipeline(self.p1, p2c, reports, raw, sigmas, MARKOV_EVAL_MOTION, contam_schedule=sched)
            # Sign flip
            rng = np.random.default_rng(71)
            flipped = [
                Report(r.time, r.z * s, r.J * s[:, None])
                for r in reports
                for s in [rng.choice([-1.0, 1.0], size=r.z.shape)]
            ]
            r2 = run_cold_start_pipeline(self.p1, p2c, flipped, pack(flipped), sigmas, MARKOV_EVAL_MOTION, contam_schedule=sched)
            self.assertLess((r1["logits"] - r2["logits"]).abs().max().item(), 1e-4)
            # Slot permutation equivariance
            perm = torch.tensor([7, 2, 11, 0, 5, 9, 1, 8, 3, 10, 4, 6])
            orig = self.p1.slot_init.data.clone()
            self.p1.slot_init.data.copy_(orig[perm])
            r3 = run_cold_start_pipeline(self.p1, p2c, reports, raw, sigmas, MARKOV_EVAL_MOTION, contam_schedule=sched)
            self.p1.slot_init.data.copy_(orig)
            self.assertLess((r1["logits"][:, perm] - r3["logits"][:, :-1]).abs().max().item(), 1e-4)
            self.assertLess((r1["logits"][:, -1] - r3["logits"][:, -1]).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
