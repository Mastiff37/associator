"""Unit tests for Phase 1C/V3 TraceSlotAssociatorV3: invariances, 0-6 car scaling, CPU timing."""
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
from markov_scene import markov_scene
from model_v3 import TraceSlotAssociatorV3, cold_start_loss_v3


class TestTraceSlotAssociatorV3(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.model = TraceSlotAssociatorV3(
            d_model=64,
            n_heads=4,
            n_layers=4,
            num_slots=12,
            slot_iters=5,
            prop_heads=6,
            window_s=6.0,
        ).eval()
        with torch.no_grad():
            for p in list(self.model.track_prop_mlp.parameters()) + list(self.model.clutter_prop_mlp.parameters()):
                p.normal_(0.0, 0.08)

    def test_row_sign_invariance_6cars_varying_j(self):
        reports, raw, _, _, _, _, _, _ = markov_scene(99003, n_cars=6, varying_j=True)
        with torch.no_grad():
            l1 = self.model(raw)
        rng = np.random.default_rng(7)
        flipped = [
            Report(r.time, r.z * s, r.J * s[:, None])
            for r in reports
            for s in [rng.choice([-1.0, 1.0], size=r.z.shape)]
        ]
        with torch.no_grad():
            l2 = self.model(pack(flipped))
        diff = (l1 - l2).abs().max().item()
        self.assertLess(diff, 1e-4, f"Sign flip changed logits by {diff}")

    def test_report_permutation_equivariance(self):
        reports, raw, _, _, _, _, _, _ = markov_scene(99002, n_cars=4, varying_j=True)
        rng = np.random.default_rng(19)
        perm = rng.permutation(len(reports))
        inv = np.argsort(perm)
        with torch.no_grad():
            l1 = self.model(raw)
            l2 = self.model(pack([reports[i] for i in perm]))[inv]
        diff = (l1 - l2).abs().max().item()
        self.assertLess(diff, 1e-4, f"Report permutation changed logits by {diff}")

    def test_slot_permutation_equivariance_12_slots(self):
        _, raw, _, _, _, _, _, _ = markov_scene(99002, n_cars=5)
        with torch.no_grad():
            l1 = self.model(raw)
            perm = torch.tensor([5, 11, 0, 9, 2, 7, 1, 10, 4, 8, 3, 6])
            orig = self.model.slot_init.data.clone()
            self.model.slot_init.data.copy_(orig[perm])
            l2 = self.model(raw)
            self.model.slot_init.data.copy_(orig)
        diff_t = (l1[:, perm] - l2[:, :-1]).abs().max().item()
        diff_c = (l1[:, -1] - l2[:, -1]).abs().max().item()
        self.assertLess(diff_t, 1e-4, f"Slot perm changed track logits by {diff_t}")
        self.assertLess(diff_c, 1e-4, f"Slot perm changed clutter logits by {diff_c}")

    def test_empty_and_zero_car_scenes(self):
        _, raw0, _, _, src0, _, _, _ = markov_scene(99000, n_cars=0)
        self.assertTrue((src0 < 0).all())
        out0 = self.model(raw0, return_aux=True)
        loss0, _ = cold_start_loss_v3(out0, torch.from_numpy(src0))
        self.assertTrue(torch.isfinite(loss0))
        self.assertEqual(len(self.model.predict(pack([]))), 0)

    def test_6car_backward_and_timing(self):
        self.model.train()
        _, raw, _, _, src, _, _, _ = markov_scene(99003, n_cars=6, varying_j=True)
        t0 = time.perf_counter()
        out = self.model(raw, return_aux=True)
        loss, metrics = cold_start_loss_v3(out, torch.from_numpy(src))
        loss.backward()
        dt = (time.perf_counter() - t0) * 1000
        self.assertTrue(torch.isfinite(loss))
        print(
            f"V3 6-car N={len(src)} prop_attn={tuple(out['prop_attn'].shape)} fwd+bwd in {dt:.1f} ms | "
            f"params={sum(p.numel() for p in self.model.parameters()):,} | metrics={metrics}"
        )

    def test_phase1d_dynamic_slots_and_fourier_time_invariances(self):
        torch.manual_seed(2027)
        m1d = TraceSlotAssociatorV3(
            d_model=64,
            n_heads=4,
            n_layers=4,
            num_slots=12,
            slot_iters=5,
            prop_heads=6,
            window_s=6.0,
            time_basis=3,
            data_init_slots=True,
        ).eval()
        reports, raw, _, _, src, _, _, _ = markov_scene(99003, n_cars=6, varying_j=True)
        # Sign flip invariance
        with torch.no_grad():
            l1 = m1d(raw)
        rng = np.random.default_rng(11)
        flipped = [
            Report(r.time, r.z * s, r.J * s[:, None])
            for r in reports
            for s in [rng.choice([-1.0, 1.0], size=r.z.shape)]
        ]
        with torch.no_grad():
            l2 = m1d(pack(flipped))
        self.assertLess((l1 - l2).abs().max().item(), 1e-4)

        # Report permutation equivariance
        perm = rng.permutation(len(reports))
        inv = np.argsort(perm)
        with torch.no_grad():
            l3 = m1d(pack([reports[i] for i in perm]))[inv]
        self.assertLess((l1 - l3).abs().max().item(), 1e-4)

        # Backward + finite gradients + timing
        m1d.train()
        t0 = time.perf_counter()
        out = m1d(raw, return_aux=True)
        loss, _ = cold_start_loss_v3(out, torch.from_numpy(src))
        loss.backward()
        dt = (time.perf_counter() - t0) * 1000
        self.assertTrue(torch.isfinite(loss))
        print(
            f"Phase1D (data_init_slots+time_basis=3) 6-car N={len(src)} fwd+bwd in {dt:.1f} ms | "
            f"params={sum(p.numel() for p in m1d.parameters()):,}"
        )


if __name__ == "__main__":
    unittest.main()
