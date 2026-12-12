"""Unit tests for Phase 1B TraceSlotAssociatorV2: invariances, Markov scene, timing."""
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
from model import cold_start_loss
from model_v2 import TraceSlotAssociatorV2


class TestTraceSlotAssociatorV2(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4321)
        self.model = TraceSlotAssociatorV2(
            d_model=72, n_heads=4, n_layers=5, num_slots=8, slot_iters=5, prop_heads=6
        ).eval()
        # Activate non-zero prop weights to test propagation path symmetry too!
        with torch.no_grad():
            for p in list(self.model.track_prop_mlp.parameters()) + list(self.model.clutter_prop_mlp.parameters()):
                p.normal_(0.0, 0.1)

    def test_row_sign_invariance(self):
        reports, raw, _, _, _, _, _, _ = markov_scene(88003, n_cars=3, varying_j=True)
        with torch.no_grad():
            l1 = self.model(raw)
        rng = np.random.default_rng(7)
        flipped = [Report(r.time, r.z * s, r.J * s[:, None]) for r in reports for s in [rng.choice([-1.0, 1.0], size=r.z.shape)]]
        with torch.no_grad():
            l2 = self.model(pack(flipped))
        self.assertLess((l1 - l2).abs().max().item(), 1e-4)

    def test_permutation_equivariance(self):
        reports, raw, _, _, _, _, _, _ = markov_scene(88002, n_cars=2, varying_j=True)
        rng = np.random.default_rng(19)
        perm = rng.permutation(len(reports))
        inv = np.argsort(perm)
        with torch.no_grad():
            l1 = self.model(raw)
            l2 = self.model(pack([reports[i] for i in perm]))[inv]
        self.assertLess((l1 - l2).abs().max().item(), 1e-4)

    def test_slot_permutation_equivariance(self):
        # Permuting slot_init rows must permute track output columns identically!
        _, raw, _, _, _, _, _, _ = markov_scene(88002, n_cars=2)
        with torch.no_grad():
            l1 = self.model(raw)
            perm = torch.tensor([3, 7, 1, 0, 5, 2, 6, 4])
            orig = self.model.slot_init.data.clone()
            self.model.slot_init.data.copy_(orig[perm])
            l2 = self.model(raw)
            self.model.slot_init.data.copy_(orig)
        diff_tracks = (l1[:, perm] - l2[:, :-1]).abs().max().item()
        diff_clutter = (l1[:, -1] - l2[:, -1]).abs().max().item()
        self.assertLess(diff_tracks, 1e-4, f"Slot perm changed track logits by {diff_tracks}")
        self.assertLess(diff_clutter, 1e-4, f"Slot perm changed clutter logits by {diff_clutter}")

    def test_backward_and_timing(self):
        self.model.train()
        _, raw, _, _, src, _, _, _ = markov_scene(88002, n_cars=2)
        t0 = time.perf_counter()
        out = self.model(raw, return_aux=True)
        loss, metrics = cold_start_loss(out, torch.from_numpy(src))
        loss.backward()
        dt = time.perf_counter() - t0
        self.assertTrue(torch.isfinite(loss))
        print(f"V2 N={len(src)} fwd+bwd in {dt*1000:.1f} ms | params={sum(p.numel() for p in self.model.parameters()):,} | metrics={metrics}")


if __name__ == "__main__":
    unittest.main()
