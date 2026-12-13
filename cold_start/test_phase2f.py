"""Unit & Invariance tests for Phase 2F ClosedLoopKFRefinerV3."""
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
from phase2f_refiner import ClosedLoopKFRefinerV3, run_phase2f_pipeline
from robust_kf_evidence import compute_robust_kf_evidence
from threeway_scene import scene


PHASE2F_FORBIDDEN = {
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
    src_text = (ROOT / "cold_start" / "phase2f_refiner.py").read_text()
    tree = ast.parse(src_text)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in PHASE2F_FORBIDDEN:
            found.add(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in PHASE2F_FORBIDDEN:
            found.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and node.module and any(f in node.module for f in PHASE2F_FORBIDDEN):
            found.add(node.module)
    assert not found, f"Forbidden leakage symbols found: {found}"
    print("test_ast_leakage_clean: OK")


def _get_p1():
    p = ROOT / "runs/cold_start_phase1e_v3d/best.pt"
    if not p.exists():
        p = ROOT / "runs/cold_start_phase1d_v3c/best.pt"
    p1, _ = load_phase1_checkpoint(p)
    return p1


@torch.inference_mode()
def test_row_sign_flip_invariance():
    p1 = _get_p1()
    ref = ClosedLoopKFRefinerV3().eval()
    reports, raw, _, _, _, _, sigmas, _ = scene(77002, 0.15)
    out1 = run_phase2f_pipeline(p1, ref, reports, raw, sigmas, MOTION, n_passes=3)

    flipped_reports = [Report(r.time, -r.z.copy(), -r.J.copy()) for r in reports]
    flipped_raw = pack(flipped_reports)
    out2 = run_phase2f_pipeline(p1, ref, flipped_reports, flipped_raw, sigmas, MOTION, n_passes=3)

    max_diff = float((out1["logits"] - out2["logits"]).abs().max())
    assert max_diff < 1e-4, f"Sign-flip diff too large: {max_diff}"
    print(f"test_row_sign_flip_invariance: max_diff={max_diff:.2e} OK")


@torch.inference_mode()
def test_report_perm_equivariance_with_ties():
    p1 = _get_p1()
    ref = ClosedLoopKFRefinerV3().eval()
    reports, _, _, _, _, _, sigmas, _ = scene(77002, 0.15)
    # Enforce exact timestamp ties while preserving order first
    tied = []
    for idx, r in enumerate(reports):
        t_new = float(int(idx // 3) * 0.5)
        tied.append(Report(t_new, r.z.copy(), r.J.copy()))
    raw_tied = pack(tied)
    out1 = run_phase2f_pipeline(p1, ref, tied, raw_tied, sigmas, MOTION, n_passes=3)

    rng = np.random.default_rng(123)
    perm = rng.permutation(len(tied))
    inv_perm = np.argsort(perm)
    tied_perm = [tied[int(i)] for i in perm]
    sigmas_perm = sigmas[perm] if isinstance(sigmas, np.ndarray) else [sigmas[int(i)] for i in perm]
    raw_perm = pack(tied_perm)
    out2 = run_phase2f_pipeline(p1, ref, tied_perm, raw_perm, sigmas_perm, MOTION, n_passes=3)

    diff = float((out1["logits"] - out2["logits"][inv_perm]).abs().max())
    assert diff < 1e-4, f"Report permutation diff too large: {diff}"
    print(f"test_report_perm_equivariance_with_ties: max_diff={diff:.2e} OK")


@torch.inference_mode()
def test_slot_12_perm_equivariance():
    torch.manual_seed(7)
    ref = ClosedLoopKFRefinerV3().eval()
    reports, raw, _, _, _, _, sigmas, _ = scene(77002, 0.15)
    N = len(reports)
    K = 12
    h = torch.randn(N, 64)
    logits_p1 = torch.randn(N, K + 1)
    logits_prev = torch.randn(N, K + 1)
    pa_raw = torch.softmax(torch.randn(6, N, N), dim=-1)
    probs_np = torch.softmax(logits_prev, dim=-1).numpy()
    ev = compute_robust_kf_evidence(reports, sigmas, probs_np, MOTION, contamination=0.20)
    out1 = ref.step(h, logits_p1, pa_raw, logits_prev, ev, (0.0, 0.20))

    perm = np.array([5, 11, 2, 8, 0, 9, 1, 7, 4, 10, 3, 6], dtype=np.int64)
    perm_ext = torch.as_tensor(np.append(perm, K), dtype=torch.long)
    logits_p1_p = logits_p1[:, perm_ext]
    logits_prev_p = logits_prev[:, perm_ext]
    probs_p_np = torch.softmax(logits_prev_p, dim=-1).numpy()
    ev_p = compute_robust_kf_evidence(reports, sigmas, probs_p_np, MOTION, contamination=0.20)
    out2 = ref.step(h, logits_p1_p, pa_raw, logits_prev_p, ev_p, (0.0, 0.20))

    inv_ext = torch.as_tensor(np.append(np.argsort(perm), K), dtype=torch.long)
    diff = float((out1 - out2[:, inv_ext]).abs().max())
    assert diff < 1e-4, f"Slot permutation diff too large: {diff}"
    print(f"test_slot_12_perm_equivariance: max_diff={diff:.2e} OK")


@torch.inference_mode()
def test_empty_scene_and_multi_orphan_birth():
    p1 = _get_p1()
    ref = ClosedLoopKFRefinerV3().eval()
    # Empty 0-car scene must produce 0 non-clutter assignments
    rep_e, raw_e, _, _, _, _, sig_e, _ = markov_scene(99002, n_cars=0)
    out_e = run_phase2f_pipeline(p1, ref, rep_e, raw_e, sig_e, MARKOV_EVAL_MOTION, n_passes=6)
    non_cl = int((out_e["pred"] >= 0).sum())
    assert non_cl == 0, f"Empty scene leaked {non_cl} non-clutter reports!"

    # Synthetic multi-orphan test: 2 distinct real Phase-1 clusters pushed to clutter in logits_prev
    N, K = 80, 12
    h = torch.zeros(N, 64)
    h[:40, 0] = 1.0
    h[40:, 1] = 1.0
    logits_p1 = torch.full((N, K + 1), -10.0)
    logits_p1[:40, 3] = 1.0
    logits_p1[40:, 8] = 1.0
    logits_p1[:, -1] = -2.0  # Phase 1 sees both clusters as real objects (p_real ~ 0.96)
    logits_prev = torch.full((N, K + 1), -10.0)
    logits_prev[:, -1] = 2.0  # Currently sitting in clutter waiting to birth
    ev = dict(
        E_pair=np.zeros((N, K, 16), dtype=np.float32),
        E_slot=np.zeros((K, 6), dtype=np.float32),
        E_slot_kin=np.zeros((K, 2), dtype=np.float32),
        E_slot_dir=np.zeros((K, 6), dtype=np.float32),
        E_ss=np.zeros((K, K, 4), dtype=np.float32),
        llr_s=np.zeros((N, K), dtype=np.float32),
        llr_f=np.zeros((N, K), dtype=np.float32),
        llr_b=np.zeros((N, K), dtype=np.float32),
        nis_f=np.zeros((N, K), dtype=np.float32),
        nis_b=np.zeros((N, K), dtype=np.float32),
    )
    out_lg = ref.step(h, logits_p1, None, logits_prev, ev, (0.0, 0.30))
    pred = out_lg.argmax(dim=-1)
    assert int((pred[:40] == 3).sum()) >= 35 and int((pred[40:] == 8).sum()) >= 35, f"Multi-orphan birth failed: {pred}"
    print("test_empty_scene_and_multi_orphan_birth: OK")


def test_6car_6pass_backward_speed_and_grads():
    p1 = _get_p1()
    ref = ClosedLoopKFRefinerV3().train()
    rep, raw, _, _, _, _, sig, _ = markov_scene(99002, n_cars=6)
    t0 = time.perf_counter()
    out = run_phase2f_pipeline(p1, ref, rep, raw, sig, MARKOV_EVAL_MOTION, n_passes=6, detach_phase1=True)
    loss = sum(torch.nn.functional.nll_loss(lg, torch.full((len(rep),), 12, dtype=torch.long)) for lg in out["pass_logits"])
    loss.backward()
    dt = time.perf_counter() - t0
    for name in ("birth_scale", "birth_margin", "kf_direct_gain", "chimera_min_gain", "clut_kf_gain"):
        g = getattr(ref, name).grad
        assert g is not None and torch.isfinite(g), f"Missing/NaN grad for {name}: {g}"
    assert dt < 15.0, f"6-car 6-pass backward took too long: {dt:.2f}s"
    print(f"test_6car_6pass_backward_speed_and_grads: elapsed={dt:.2f}s OK")


if __name__ == "__main__":
    test_ast_leakage_clean()
    test_row_sign_flip_invariance()
    test_report_perm_equivariance_with_ties()
    test_slot_12_perm_equivariance()
    test_empty_scene_and_multi_orphan_birth()
    test_6car_6pass_backward_speed_and_grads()
    print("ALL 6/6 PHASE 2F TESTS PASSED")
