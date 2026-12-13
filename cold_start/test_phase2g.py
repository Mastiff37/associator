"""Unit & invariance tests for Phase 2G ClosedLoopKFRefinerV2Plus."""
from __future__ import annotations

import ast
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from core import Report, pack
from maneuver import MOTION
from markov_scene import MARKOV_EVAL_MOTION, markov_scene
from model_v3 import load_phase1_checkpoint
from phase2g_refiner import ClosedLoopKFRefinerV2Plus, run_phase2g_pipeline
from robust_kf_evidence import compute_robust_kf_evidence
from threeway_scene import scene


PHASE2G_FORBIDDEN = {
    "clutter_shift",
    "clutter_kind",
    "oracle",
    "src",
    "states",
    "info",
    "seed",
    "threeway_scene",
    "markov_scene",
    "roots",
    "MATCH",
}


def test_ast_leakage_clean():
    src_text = (ROOT / "cold_start" / "phase2g_refiner.py").read_text()
    tree = ast.parse(src_text)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in PHASE2G_FORBIDDEN:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in PHASE2G_FORBIDDEN:
            found.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and node.module and any(f in node.module for f in PHASE2G_FORBIDDEN):
            found.add(node.module)
    assert not found, f"Forbidden leakage symbols found: {found}"
    print("test_ast_leakage_clean: OK")


def _get_p1():
    return load_phase1_checkpoint(ROOT / "runs/cold_start_phase1e_v3d/best.pt")[0]


@torch.inference_mode()
def test_row_sign_flip_invariance():
    p1 = _get_p1()
    ref = ClosedLoopKFRefinerV2Plus().eval()
    reports, raw, _, _, _, _, sigmas, _ = scene(77002, 0.15)
    out1 = run_phase2g_pipeline(p1, ref, reports, raw, sigmas, MOTION, n_passes=3)

    flipped = [Report(r.time, -r.z.copy(), -r.J.copy()) for r in reports]
    out2 = run_phase2g_pipeline(p1, ref, flipped, pack(flipped), sigmas, MOTION, n_passes=3)

    diff = float((out1["logits"] - out2["logits"]).abs().max())
    assert diff < 1e-4, f"Sign-flip diff too large: {diff}"
    print(f"test_row_sign_flip_invariance: max_diff={diff:.2e} OK")


@torch.inference_mode()
def test_report_perm_equivariance_with_ties():
    p1 = _get_p1()
    ref = ClosedLoopKFRefinerV2Plus().eval()
    reports, _, _, _, _, _, sigmas, _ = scene(77002, 0.15)
    tied = [Report(float(int(idx // 3) * 0.5), r.z.copy(), r.J.copy()) for idx, r in enumerate(reports)]
    out1 = run_phase2g_pipeline(p1, ref, tied, pack(tied), sigmas, MOTION, n_passes=3)

    rng = np.random.default_rng(77)
    perm = rng.permutation(len(tied))
    inv_perm = np.argsort(perm)
    tied_p = [tied[int(i)] for i in perm]
    sig_p = sigmas[perm] if isinstance(sigmas, np.ndarray) else [sigmas[int(i)] for i in perm]
    out2 = run_phase2g_pipeline(p1, ref, tied_p, pack(tied_p), sig_p, MOTION, n_passes=3)

    diff = float((out1["logits"] - out2["logits"][inv_perm]).abs().max())
    assert diff < 1e-4, f"Report permutation diff too large: {diff}"
    print(f"test_report_perm_equivariance_with_ties: max_diff={diff:.2e} OK")


@torch.inference_mode()
def test_slot_12_perm_equivariance():
    torch.manual_seed(19)
    ref = ClosedLoopKFRefinerV2Plus().eval()
    reports, raw, _, _, _, _, sigmas, _ = scene(77002, 0.15)
    N, K = len(reports), 12
    h = torch.randn(N, 64)
    logits_p1 = torch.randn(N, K + 1)
    logits_prev = torch.randn(N, K + 1)
    pa = torch.softmax(torch.randn(6, N, N), dim=-1)
    ev1 = compute_robust_kf_evidence(reports, sigmas, torch.softmax(logits_prev, -1).numpy(), MOTION, contamination=0.20)
    out1 = ref.step(h, logits_p1, pa, logits_prev, ev1, (0.0, 0.20))

    perm = np.array([5, 11, 2, 8, 0, 9, 1, 7, 4, 10, 3, 6], dtype=np.int64)
    perm_ext = torch.as_tensor(np.append(perm, K), dtype=torch.long)
    lp1_p = logits_p1[:, perm_ext]
    lprv_p = logits_prev[:, perm_ext]
    ev2 = compute_robust_kf_evidence(reports, sigmas, torch.softmax(lprv_p, -1).numpy(), MOTION, contamination=0.20)
    out2 = ref.step(h, lp1_p, pa, lprv_p, ev2, (0.0, 0.20))

    inv_ext = torch.as_tensor(np.append(np.argsort(perm), K), dtype=torch.long)
    diff = float((out1 - out2[:, inv_ext]).abs().max())
    assert diff < 1e-4, f"Slot permutation diff too large: {diff}"
    print(f"test_slot_12_perm_equivariance: max_diff={diff:.2e} OK")


@torch.inference_mode()
def test_warm_start_and_empty_rejection():
    p1 = _get_p1()
    ck = torch.load(ROOT / "runs/cold_start_phase2e_v2/best.pt", map_location="cpu", weights_only=True)
    cfg = dict(ck["config"])
    cfg.pop("arch", None)
    ref = ClosedLoopKFRefinerV2Plus(**cfg).eval()
    missing, unexpected = ref.load_state_dict(ck["model"], strict=False)
    assert not unexpected, f"Unexpected keys from P2E-v2: {unexpected}"
    assert set(missing) >= {"birth_margin", "anchor_gate_w", "anchor_gate_b"}

    rep_e, raw_e, _, _, _, _, sig_e, _ = markov_scene(99002, n_cars=0)
    out_e = run_phase2g_pipeline(p1, ref, rep_e, raw_e, sig_e, MARKOV_EVAL_MOTION, n_passes=8)
    assert int((out_e["pred"] >= 0).sum()) == 0, f"Empty scene FP: {(out_e['pred']>=0).sum()}"
    print(f"test_warm_start_and_empty_rejection (new keys={len(missing)}): OK")


def test_6car_8pass_backward_grads():
    p1 = _get_p1()
    ref = ClosedLoopKFRefinerV2Plus().train()
    rep, raw, _, _, _, _, sig, _ = markov_scene(99002, n_cars=6)
    t0 = time.perf_counter()
    out = run_phase2g_pipeline(p1, ref, rep, raw, sig, MARKOV_EVAL_MOTION, n_passes=8, detach_phase1=True)
    loss = sum(torch.nn.functional.nll_loss(lg, torch.full((len(rep),), 12, dtype=torch.long)) for lg in out["pass_logits"])
    loss.backward()
    dt = time.perf_counter() - t0
    for name in ("birth_margin", "anchor_gate_w", "anchor_gate_b", "coh_head", "birth_anchor_adj"):
        mod = getattr(ref, name)
        params = [mod] if isinstance(mod, torch.nn.Parameter) else list(mod.parameters())
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in params), f"No grad on {name}"
    print(f"test_6car_8pass_backward_grads: elapsed={dt:.2f}s OK")


if __name__ == "__main__":
    test_ast_leakage_clean()
    test_row_sign_flip_invariance()
    test_report_perm_equivariance_with_ties()
    test_slot_12_perm_equivariance()
    test_warm_start_and_empty_rejection()
    test_6car_8pass_backward_grads()
    print("ALL 6/6 PHASE 2G TESTS PASSED")
