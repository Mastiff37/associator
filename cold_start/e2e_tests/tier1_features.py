"""Tier 1 E2E Tests — Feature Coverage (57 tests, >= 5 per feature F1–F9).

Strictly opaque-box: zero top-level imports of unbuilt M1–M4 modules. Every
test lazily resolves its SUT via helpers.require_module / require_attr /
require_file / require_checkpoint and FAILS cleanly with AssertionError if
not yet implemented (zero SkipTest).
"""

from __future__ import annotations

import inspect
import json
import math
import re
import subprocess
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from . import e2e_test
from .helpers import (
    COLD_START_DIR,
    E2E_SYNTHETIC_ROOT,
    EXPERIMENTS_MD,
    FROZEN_TEST_ROOTS,
    MANIFEST_PATH,
    REPO_ROOT,
    RUNS_DIR,
    VENV_PYTHON,
    activate_zero_linear_layers,
    assert_no_forbidden_params,
    bootstrap_runtime,
    clean_subprocess_env,
    compute_dir_tree_hash,
    discover_cli_flag,
    discover_training_regimes,
    extract_prop_edges,
    flip_report_signs,
    normalize_by_n,
    parse_and_validate_experiments_md,
    parse_empty_clean,
    permute_reports,
    require_attr,
    require_checkpoint,
    require_file,
    require_module,
    scan_source_compliance,
    sha256_file,
    unpack_v3_output,
    validate_png_file,
)


# ===========================================================================
# Feature F1: Disjoint Root Registry & 0–6 Car Scene/Bank Builders (6 tests)
# ===========================================================================
class TestTier1F1Roots(unittest.TestCase):
    @e2e_test("F1", tier=1, est_seconds=0.1)
    def test_t1_f1_01_root_constants_exact(self) -> None:
        roots = require_module("roots", "F1")
        expected = {
            "DEV_THREEWAY_ROOT": 77002,
            "TEST_THREEWAY_FIXED_ROOT": 77003,
            "TEST_THREEWAY_VARYJ_ROOT": 77004,
            "DEV_MARKOV03_ROOT": 88002,
            "TEST_MARKOV03_FIXED_ROOT": 88003,
            "TEST_MARKOV03_VARYJ_ROOT": 88004,
            "TRAIN_PHASE1C_ROOT": 99001,
            "DEV_MARKOV06_ROOT": 99002,
            "TEST_MARKOV06_FIXED_ROOT": 99003,
            "TEST_MARKOV06_VARYJ_ROOT": 99004,
            "PLOT_MARKOV06_ROOT": 99005,
            "TRAIN_PHASE2_ROOT": 110001,
            "DEV_PHASE2_ROOT": 110002,
        }
        vals = []
        for name, exp_val in expected.items():
            val = require_attr(roots, name, "F1")
            self.assertEqual(int(val), exp_val, f"{name} mismatch: got {val}, expected {exp_val}")
            vals.append(int(val))
        self.assertEqual(len(vals), len(set(vals)), "Root constants are not pairwise distinct")

    @e2e_test("F1", tier=1, est_seconds=0.3)
    def test_t1_f1_02_disjoint_seed_map_all_regimes(self) -> None:
        bootstrap_runtime()
        roots = require_module("roots", "F1")
        from sensor_scene import draw

        allocations = [
            (require_attr(roots, "DEV_THREEWAY_ROOT", "F1"), 7, 0, 24),
            (require_attr(roots, "TEST_THREEWAY_FIXED_ROOT", "F1"), 7, 0, 48),
            (require_attr(roots, "TEST_THREEWAY_VARYJ_ROOT", "F1"), 7, 0, 24),
            (require_attr(roots, "DEV_MARKOV03_ROOT", "F1"), 7, 0, 24),
            (require_attr(roots, "TEST_MARKOV03_FIXED_ROOT", "F1"), 7, 0, 48),
            (require_attr(roots, "TEST_MARKOV03_VARYJ_ROOT", "F1"), 7, 0, 24),
            # Phase 1C train domains 1..4 (two batches each)
            (require_attr(roots, "TRAIN_PHASE1C_ROOT", "F1"), 1, 0, 16),
            (require_attr(roots, "TRAIN_PHASE1C_ROOT", "F1"), 2, 0, 16),
            (require_attr(roots, "TRAIN_PHASE1C_ROOT", "F1"), 3, 0, 16),
            (require_attr(roots, "TRAIN_PHASE1C_ROOT", "F1"), 4, 0, 16),
            # Phase 1C dev/test/plot
            (require_attr(roots, "DEV_MARKOV06_ROOT", "F1"), 7, 0, 28),
            (require_attr(roots, "DEV_MARKOV06_ROOT", "F1"), 8, 0, 28),
            (require_attr(roots, "TEST_MARKOV06_FIXED_ROOT", "F1"), 7, 0, 56),
            (require_attr(roots, "TEST_MARKOV06_VARYJ_ROOT", "F1"), 7, 0, 28),
            (require_attr(roots, "PLOT_MARKOV06_ROOT", "F1"), 10, 0, 14),
            # Phase 2 train domains 1..4 & dev domains 7..9
            (require_attr(roots, "TRAIN_PHASE2_ROOT", "F1"), 1, 0, 16),
            (require_attr(roots, "TRAIN_PHASE2_ROOT", "F1"), 2, 0, 16),
            (require_attr(roots, "TRAIN_PHASE2_ROOT", "F1"), 3, 0, 16),
            (require_attr(roots, "TRAIN_PHASE2_ROOT", "F1"), 4, 0, 16),
            (require_attr(roots, "DEV_PHASE2_ROOT", "F1"), 7, 0, 24),
            (require_attr(roots, "DEV_PHASE2_ROOT", "F1"), 8, 0, 28),
            (require_attr(roots, "DEV_PHASE2_ROOT", "F1"), 9, 0, 28),
        ]
        all_seeds: List[int] = []
        for root, dom, batch, cnt in allocations:
            all_seeds.extend(draw(int(root), dom, batch, cnt))
        self.assertEqual(
            len(all_seeds),
            len(set(all_seeds)),
            f"Seed overlap across 22 allocations: {len(all_seeds)} drawn vs {len(set(all_seeds))} unique",
        )

    @e2e_test("F1", tier=1, est_seconds=2.5)
    def test_t1_f1_03_build_markov_bank_0_6_balanced(self) -> None:
        bootstrap_runtime()
        roots = require_module("roots", "F1")
        build_mk = require_attr(roots, "build_markov_bank", "F1")
        from markov_scene import MARKOV_EVAL_MOTION

        bank = build_mk(E2E_SYNTHETIC_ROOT, count=28, varying_j=False, max_cars=6, domain=7, batch=0)
        self.assertEqual(len(bank), 28)
        n_hist = Counter()
        for seed, data, motion in bank:
            self.assertEqual(motion, MARKOV_EVAL_MOTION)
            self.assertEqual(len(data), 8)
            reports, raw, h, labels, src, truth, sigmas, info = data
            n_cars = truth.shape[1]
            n_hist[n_cars] += 1
            n_rep = len(reports)
            self.assertEqual(len(src), n_rep)
            self.assertEqual(len(sigmas), n_rep)
            self.assertEqual(int(raw[0].shape[0]), n_rep)
            self.assertEqual(truth.shape, (201, n_cars, 6))
            self.assertTrue((h == 12).all().item(), "markov5 h_tensor must be all NULL=12")
            self.assertNotIn("clutter_shift", info)
        self.assertEqual(dict(n_hist), {k: 4 for k in range(7)})

    @e2e_test("F1", tier=1, est_seconds=1.5)
    def test_t1_f1_04_build_markov_bank_varying_j_behavior(self) -> None:
        bootstrap_runtime()
        roots = require_module("roots", "F1")
        build_mk = require_attr(roots, "build_markov_bank", "F1")

        bank = build_mk(E2E_SYNTHETIC_ROOT, count=14, varying_j=True, max_cars=6, domain=8, batch=0)
        self.assertEqual(len(bank), 14)
        saw_rotation = False
        for _seed, data, _motion in bank:
            reports, _raw, _h, _labels, src, truth, _sigmas, info = data
            self.assertTrue(info.get("varying_j", False))
            self.assertTrue(np.isfinite(truth).all())
            self.assertTrue(np.isfinite(src).all())
            views = np.asarray(info["view"])
            for v in np.unique(views):
                idxs = np.where(views == v)[0]
                if len(idxs) < 2:
                    continue
                js = np.stack([reports[int(i)].J[0] for i in idxs], axis=0)
                norms = np.linalg.norm(js[:, :2], axis=-1)
                self.assertLess(float(np.abs(norms - 1.0).max()), 1e-6)
                if float(np.linalg.norm(js - js[0:1], axis=-1).max()) > 1e-4:
                    saw_rotation = True
        self.assertTrue(saw_rotation, "varying_j=True bank did not show non-constant J across time")

    @e2e_test("F1", tier=1, est_seconds=1.2)
    def test_t1_f1_05_build_threeway_bank_fixed_and_varying_j(self) -> None:
        bootstrap_runtime()
        roots = require_module("roots", "F1")
        build_tw = require_attr(roots, "build_threeway_bank", "F1")
        from maneuver import MOTION

        bank_fix = build_tw(E2E_SYNTHETIC_ROOT, count=8, varying_j=False, domain=5, batch=0)
        bank_var = build_tw(E2E_SYNTHETIC_ROOT, count=8, varying_j=True, domain=6, batch=0)
        self.assertEqual(len(bank_fix), 8)
        self.assertEqual(len(bank_var), 8)

        hist_fix = Counter(d[5].shape[1] for _, d, _ in bank_fix)
        hist_var = Counter(d[5].shape[1] for _, d, _ in bank_var)
        self.assertEqual(dict(hist_fix), {0: 2, 1: 2, 2: 2, 3: 2})
        self.assertEqual(dict(hist_var), {0: 2, 1: 2, 2: 2, 3: 2})

        for _, d, m in bank_fix:
            self.assertEqual(m, MOTION)
            reports, _, _, _, _, _, _, info = d
            views = np.asarray(info["view"])
            for v in np.unique(views):
                idxs = np.where(views == v)[0]
                if len(idxs) < 2:
                    continue
                j0 = reports[int(idxs[0])].J[0]
                for i in idxs[1:]:
                    ji = reports[int(i)].J[0]
                    diff = min(float(np.linalg.norm(ji - j0)), float(np.linalg.norm(ji + j0)))
                    self.assertLess(diff, 1e-6, "Fixed-J threeway should have constant J per view")

        saw_var_drift = False
        for _, d, m in bank_var:
            self.assertEqual(m, MOTION)
            reports, _, _, _, _, _, _, info = d
            views = np.asarray(info["view"])
            for v in np.unique(views):
                idxs = np.where(views == v)[0]
                if len(idxs) < 2:
                    continue
                js = np.stack([reports[int(i)].J[0] for i in idxs], axis=0)
                norms = np.linalg.norm(js[:, :2], axis=-1)
                self.assertLess(float(np.abs(norms - norms[0]).max()), 1e-5)
                if float(np.linalg.norm(js - js[0:1], axis=-1).max()) > 1e-4:
                    saw_var_drift = True
        self.assertTrue(saw_var_drift, "Varying-J threeway did not show time-varying J")

    @e2e_test("F1", tier=1, est_seconds=2.0)
    def test_t1_f1_06_sample_training_scene_monotonic_and_regimes(self) -> None:
        bootstrap_runtime()
        roots = require_module("roots", "F1")
        sample_fn = require_attr(roots, "sample_training_scene", "F1")
        from sensor_scene import draw

        regimes = discover_training_regimes(roots, E2E_SYNTHETIC_ROOT)
        self.assertEqual(len(regimes), 4)

        seen_seeds = set()
        for step_idx in range(4):
            for accum_idx in range(4):
                tag, reg_arg, max_cars = regimes[(step_idx * 4 + accum_idx) % 4]
                n_cars = (step_idx + accum_idx) % (max_cars + 1)
                seed, data, _motion = sample_fn(E2E_SYNTHETIC_ROOT, step_idx, accum_idx, reg_arg, n_cars)
                # Deterministic repeat
                seed2, data2, _ = sample_fn(E2E_SYNTHETIC_ROOT, step_idx, accum_idx, reg_arg, n_cars)
                self.assertEqual(int(seed), int(seed2))
                self.assertEqual(len(data[0]), len(data2[0]))
                self.assertNotIn(int(seed), seen_seeds, f"Duplicate training seed {seed}")
                seen_seeds.add(int(seed))
                self.assertEqual(
                    int(data[5].shape[1]),
                    n_cars,
                    f"Regime {tag} requested n_cars={n_cars}, got {data[5].shape[1]}",
                )

        # Disjoint from frozen test roots
        test_seeds = set()
        for r in FROZEN_TEST_ROOTS:
            test_seeds.update(draw(r, 7, 0, 56))
        self.assertTrue(seen_seeds.isdisjoint(test_seeds))


# ===========================================================================
# Feature F2: Generalized 0–6 Car RTS Evaluation Harness (6 tests)
# ===========================================================================
class TestTier1F2EvalHarness(unittest.TestCase):
    @e2e_test("F2", tier=1, est_seconds=2.5)
    def test_t1_f2_01_exact_parity_with_tracklet_rms(self) -> None:
        bootstrap_runtime()
        eval_h = require_module("eval_harness", "F2")
        eval_paths = require_attr(eval_h, "evaluate_paths_with_motion", "F2")
        from maneuver import MOTION
        from threeway_scene import scene as threeway_scene
        from tracklet_rms import evaluate_paths as ref_eval_paths
        from tracklet_rms import oracle_paths

        for seed in (500000, 500001, 500002, 500003):  # n = 0, 1, 2, 3
            data = threeway_scene(seed, 0.0)
            src = np.asarray(data[4], dtype=int)
            oracle = oracle_paths(data)
            # Test oracle and perturbed predictions
            preds = [src.copy()]
            noisy = src.copy()
            if len(noisy) > 4:
                noisy[0] = 0
                noisy[-1] = 1
            preds.append(noisy)
            for pred in preds:
                got = eval_paths(data, pred, oracle, MOTION)
                ref = ref_eval_paths(data, pred, oracle)
                self.assertEqual(set(got.keys()), set(ref.keys()))
                for k in ref:
                    v_ref, v_got = ref[k], got[k]
                    if isinstance(v_ref, float):
                        if math.isnan(v_ref):
                            self.assertTrue(math.isnan(v_got), f"Key {k}: expected NaN")
                        else:
                            self.assertAlmostEqual(v_got, v_ref, delta=1e-12, msg=f"Key {k}")
                    elif isinstance(v_ref, (int, bool, str)):
                        self.assertEqual(v_got, v_ref, f"Key {k}")

    @e2e_test("F2", tier=1, est_seconds=4.5)
    def test_t1_f2_02_oracle_prediction_perfect_metrics_0_to_6(self) -> None:
        bootstrap_runtime()
        roots = require_module("roots", "F1")
        eval_h = require_module("eval_harness", "F2")
        build_mk = require_attr(roots, "build_markov_bank", "F1")
        eval_bank = require_attr(eval_h, "evaluate_predictions_bank", "F2")

        bank = build_mk(E2E_SYNTHETIC_ROOT, count=14, varying_j=False, max_cars=6, domain=11, batch=0)
        summary = eval_bank(bank, lambda d, _m: np.asarray(d[4], dtype=int).copy())
        self.assertEqual(summary["cars_total"], 42)
        self.assertEqual(summary["cars_covered"], 42)
        self.assertAlmostEqual(summary["car_coverage"], 1.0, places=6)
        self.assertAlmostEqual(summary["epoch_coverage"], 1.0, places=6)
        self.assertAlmostEqual(summary["purity"], 1.0, places=6)
        self.assertAlmostEqual(summary["real_accuracy"], 1.0, places=6)
        self.assertAlmostEqual(summary["real_assigned_rate"], 1.0, places=6)
        self.assertAlmostEqual(summary["clutter_fp_rate"], 0.0, places=6)
        ec, et = parse_empty_clean(summary)
        self.assertEqual((ec, et), (2, 2))
        self.assertEqual(summary["empty_fp"], 0)
        self.assertEqual(summary["fragments"], 0)
        self.assertEqual(summary["flagged_cars"], 0)
        self.assertAlmostEqual(summary["median_rms_ratio"], 1.0, delta=1e-6)
        self.assertAlmostEqual(summary["pooled_rts_rms"], summary["oracle_rts_rms"], delta=1e-6)

    @e2e_test("F2", tier=1, est_seconds=3.0)
    def test_t1_f2_03_full_schema_and_dynamic_by_n_0_to_6(self) -> None:
        bootstrap_runtime()
        roots = require_module("roots", "F1")
        eval_h = require_module("eval_harness", "F2")
        build_mk = require_attr(roots, "build_markov_bank", "F1")
        eval_bank = require_attr(eval_h, "evaluate_predictions_bank", "F2")

        bank = build_mk(E2E_SYNTHETIC_ROOT, count=7, varying_j=False, max_cars=6, domain=11, batch=1)
        summary = eval_bank(bank, lambda d, _m: np.asarray(d[4], dtype=int).copy())
        required_keys = [
            "scenes",
            "cars_covered",
            "cars_total",
            "car_coverage",
            "epoch_coverage",
            "purity",
            "real_accuracy",
            "real_assigned_rate",
            "clutter_fp_rate",
            "empty_clean",
            "empty_total",
            "empty_fp",
            "fragments",
            "flagged_cars",
            "pooled_rts_rms",
            "oracle_rts_rms",
            "median_car_rms",
            "oracle_median_rms",
            "median_rms_ratio",
            "by_n",
        ]
        for k in required_keys:
            self.assertIn(k, summary, f"Missing required key {k!r} in eval_harness summary")
        self.assertEqual(summary["scenes"], 7)
        for n in range(7):
            entry = normalize_by_n(summary["by_n"], n)
            self.assertIsNotNone(entry, f"Missing by_n entry for n={n}")
            for subk in ("cars_covered", "cars_total", "purity", "real_accuracy", "clutter_fp_rate"):
                self.assertIn(subk, entry, f"Missing by_n[{n}][{subk!r}]")
        # Strict JSON serializability (no NaN/Infinity)
        serialized = json.dumps(summary, allow_nan=False)
        self.assertIsInstance(json.loads(serialized), dict)

    @e2e_test("F2", tier=1, est_seconds=8.0)
    def test_t1_f2_04_phase1b_baseline_reproduction_parity(self) -> None:
        bootstrap_runtime()
        import torch

        roots = require_module("roots", "F1")
        eval_h = require_module("eval_harness", "F2")
        build_tw = require_attr(roots, "build_threeway_bank", "F1")
        eval_bank = require_attr(eval_h, "evaluate_predictions_bank", "F2")
        from model_v2 import TraceSlotAssociatorV2

        ckpt_path = RUNS_DIR / "cold_start_phase1b" / "best.pt"
        ref_json_path = RUNS_DIR / "cold_start_phase1b" / "eval_best" / "eval_summary.json"
        ckpt = require_checkpoint(ckpt_path, "F2")
        ref = json.loads(require_file(ref_json_path, "F2").read_text(encoding="utf-8"))["threeway_varying_j"]

        model = TraceSlotAssociatorV2(**ckpt["config"])
        model.load_state_dict(ckpt["model"])
        model.eval()

        bank = build_tw(77004, count=24, varying_j=True, domain=7, batch=0)

        def _pred(d: Any, _m: Any) -> np.ndarray:
            with torch.inference_mode():
                return np.asarray(model.predict(d[1]), dtype=int)

        got = eval_bank(bank, _pred)
        self.assertEqual(got["cars_covered"], ref["cars_covered"])
        self.assertEqual(got["cars_total"], ref["cars_total"])
        self.assertAlmostEqual(got["purity"], ref["purity"], delta=5e-4)
        self.assertAlmostEqual(got["real_accuracy"], ref["real_accuracy"], delta=5e-4)
        self.assertAlmostEqual(got["clutter_fp_rate"], ref["clutter_fp_rate"], delta=5e-4)
        self.assertEqual(got["fragments"], ref["fragments"])
        self.assertEqual(got["flagged_cars"], ref["flagged_cars"])
        self.assertAlmostEqual(got["median_car_rms"], ref["median_car_rms"], delta=5e-4)
        ec, et = parse_empty_clean(got)
        self.assertEqual((ec, et), (6, 6))

    @e2e_test("F2", tier=1, est_seconds=4.5)
    def test_t1_f2_05_dev_score_monotonicity_and_penalties(self) -> None:
        bootstrap_runtime()
        roots = require_module("roots", "F1")
        eval_h = require_module("eval_harness", "F2")
        build_mk = require_attr(roots, "build_markov_bank", "F1")
        eval_bank = require_attr(eval_h, "evaluate_predictions_bank", "F2")
        dev_score = require_attr(eval_h, "dev_score", "F2")

        bank = build_mk(E2E_SYNTHETIC_ROOT, count=7, varying_j=False, max_cars=6, domain=11, batch=2)

        def pred_oracle(d: Any, _m: Any) -> np.ndarray:
            return np.asarray(d[4], dtype=int).copy()

        def pred_clutter_fp(d: Any, _m: Any) -> np.ndarray:
            p = np.asarray(d[4], dtype=int).copy()
            cl = np.where(p < 0)[0]
            if len(cl) > 0 and d[5].shape[1] > 0:
                p[cl[::3]] = 0
            return p

        def pred_empty_fp(d: Any, _m: Any) -> np.ndarray:
            p = np.asarray(d[4], dtype=int).copy()
            if d[5].shape[1] == 0 and len(p) > 0:
                p[:] = 0
            return p

        def pred_fragmented(d: Any, _m: Any) -> np.ndarray:
            p = np.asarray(d[4], dtype=int).copy()
            reports = d[0]
            for i, r in enumerate(reports):
                if p[i] >= 0 and r.time >= 25.0:
                    p[i] = p[i] + 6
            return p

        def pred_all_clutter(d: Any, _m: Any) -> np.ndarray:
            return np.full(len(d[4]), -1, dtype=int)

        s_oracle = float(dev_score(eval_bank(bank, pred_oracle)))
        s_cfp = float(dev_score(eval_bank(bank, pred_clutter_fp)))
        s_efp = float(dev_score(eval_bank(bank, pred_empty_fp)))
        s_frag = float(dev_score(eval_bank(bank, pred_fragmented)))
        s_allc = float(dev_score(eval_bank(bank, pred_all_clutter)))

        self.assertGreater(s_oracle, s_cfp)
        self.assertGreater(s_oracle, s_efp)
        self.assertGreater(s_oracle, s_frag)
        self.assertGreater(s_oracle, s_allc)

    @e2e_test("F2", tier=1, est_seconds=2.5)
    def test_t1_f2_06_slot_relabeling_invariance_12_slots(self) -> None:
        bootstrap_runtime()
        eval_h = require_module("eval_harness", "F2")
        eval_bank = require_attr(eval_h, "evaluate_predictions_bank", "F2")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        d6 = markov_scene(500026, n_cars=6, varying_j=False)
        bank = [(500026, d6, MARKOV_EVAL_MOTION)]
        s1 = eval_bank(bank, lambda d, _m: np.asarray(d[4], dtype=int).copy())
        s2 = eval_bank(bank, lambda d, _m: np.where(d[4] >= 0, 11 - d[4], -1))
        for k in (
            "cars_covered",
            "cars_total",
            "car_coverage",
            "epoch_coverage",
            "purity",
            "real_accuracy",
            "clutter_fp_rate",
            "fragments",
            "flagged_cars",
            "pooled_rts_rms",
            "median_car_rms",
        ):
            self.assertEqual(s1[k], s2[k], f"Metric {k} changed under 12-slot relabeling")


# ===========================================================================
# Feature F3: 12-Color Visual Check-In Plotter & EXPERIMENTS.md (6 tests)
# ===========================================================================
class TestTier1F3PlotCheckin(unittest.TestCase):
    @e2e_test("F3", tier=1, est_seconds=0.1)
    def test_t1_f3_01_colors_12_palette_contract(self) -> None:
        colors = require_attr("plot_checkin", "COLORS_12", "F3")
        self.assertEqual(len(colors), 12)
        self.assertEqual(len(set(c.lower() for c in colors)), 12, "COLORS_12 must have 12 distinct colors")
        hex_re = re.compile(r"^#[0-9a-fA-F]{6}$")
        for c in colors:
            self.assertIsInstance(c, str)
            self.assertRegex(c, hex_re)

    @e2e_test("F3", tier=1, est_seconds=2.0)
    def test_t1_f3_02_plot_6_car_markov5_scene_valid_pngs(self) -> None:
        bootstrap_runtime()
        plot_fn = require_attr("plot_checkin", "plot_scene_checkin", "F3")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        d6 = markov_scene(500031, n_cars=6, varying_j=False)
        pred = np.asarray(d6[4], dtype=int).copy()
        # Inject a wrong-car assignment & clutter FP
        real_idx = np.where(pred >= 0)[0]
        cl_idx = np.where(pred < 0)[0]
        if len(real_idx) > 2:
            pred[real_idx[0]] = (pred[real_idx[0]] + 1) % 6
        if len(cl_idx) > 0:
            pred[cl_idx[0]] = 5

        with tempfile.TemporaryDirectory() as tmp:
            meas_p, tracks_p = plot_fn(
                d6, pred, MARKOV_EVAL_MOTION, Path(tmp) / "mk6", title_prefix="6-car test"
            )
            validate_png_file(meas_p, min_width=400, min_height=200)
            validate_png_file(tracks_p, min_width=400, min_height=200)

    @e2e_test("F3", tier=1, est_seconds=1.5)
    def test_t1_f3_03_plot_3_car_threeway_scene_valid_pngs(self) -> None:
        bootstrap_runtime()
        plot_fn = require_attr("plot_checkin", "plot_scene_checkin", "F3")
        from maneuver import MOTION
        from threeway_scene import scene as threeway_scene

        d3 = threeway_scene(500003, 0.0)
        pred = np.asarray(d3[4], dtype=int).copy()
        with tempfile.TemporaryDirectory() as tmp:
            meas_p, tracks_p = plot_fn(d3, pred, MOTION, Path(tmp) / "tw3", title_prefix="3-car 3w")
            validate_png_file(meas_p, min_width=400, min_height=200)
            validate_png_file(tracks_p, min_width=400, min_height=200)

    @e2e_test("F3", tier=1, est_seconds=2.5)
    def test_t1_f3_04_plot_3col_phase1_vs_phase2_comparison(self) -> None:
        bootstrap_runtime()
        plot_fn = require_attr("plot_checkin", "plot_scene_checkin", "F3")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        d6 = markov_scene(500032, n_cars=6, varying_j=True)
        pred_p2 = np.asarray(d6[4], dtype=int).copy()
        pred_p1 = pred_p2.copy()
        cl = np.where(pred_p1 < 0)[0]
        if len(cl) > 3:
            pred_p1[cl[:3]] = 7  # high slot index

        with tempfile.TemporaryDirectory() as tmp:
            meas_2, _ = plot_fn(d6, pred_p2, MARKOV_EVAL_MOTION, Path(tmp) / "col2")
            meas_3, tracks_3 = plot_fn(
                d6, pred_p2, MARKOV_EVAL_MOTION, Path(tmp) / "col3", pred_phase1=pred_p1
            )
            info2 = validate_png_file(meas_2, min_width=400, min_height=200)
            info3 = validate_png_file(meas_3, min_width=400, min_height=200)
            validate_png_file(tracks_3, min_width=400, min_height=200)
            # 3-column plot should be at least as wide as 2-column plot
            self.assertGreaterEqual(info3["width"], info2["width"])

    @e2e_test("F3", tier=1, est_seconds=0.2)
    def test_t1_f3_05_write_checkin_artifact_contract(self) -> None:
        write_art = require_attr("plot_checkin", "write_checkin_artifact", "F3")
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "s_measurements.png"
            p2 = Path(tmp) / "s_tracks.png"
            p1.write_bytes(b"placeholder")
            p2.write_bytes(b"placeholder")
            art = Path(tmp) / "checkin.md"
            summary = "| Metric | Value |\n|---|---|\n| Purity | 95.2% |"
            write_art(art, "Milestone Check-In", summary, [p1, p2])
            self.assertTrue(art.is_file())
            txt = art.read_text(encoding="utf-8")
            self.assertIn("Milestone Check-In", txt)
            self.assertIn("Purity", txt)
            self.assertIn("s_measurements.png", txt)
            self.assertIn("s_tracks.png", txt)
            self.assertGreaterEqual(len(re.findall(r"!\[[^\]]*\]\([^)]+\)", txt)), 2)

    @e2e_test("F3", tier=1, est_seconds=0.1)
    def test_t1_f3_06_experiments_md_exists_and_structured(self) -> None:
        info = parse_and_validate_experiments_md(EXPERIMENTS_MD, require_final_milestones=False)
        self.assertGreaterEqual(info["table_count"], 1)
        self.assertGreaterEqual(len(info["headings"]), 1)


# ===========================================================================
# Feature F4: Phase 1C/V3 Pure-ML Cold-Start Model (7 tests)
# ===========================================================================
class TestTier1F4ModelV3(unittest.TestCase):
    @e2e_test("F4", tier=1, est_seconds=1.0)
    def test_t1_f4_01_pure_input_contract_and_no_leakage(self) -> None:
        bootstrap_runtime()
        import torch

        mod = require_module("model_v3", "F4")
        ModelV3 = require_attr(mod, "TraceSlotAssociatorV3", "F4")
        from markov_scene import scene as markov_scene

        model = ModelV3()
        self.assertEqual(getattr(model, "num_slots", None), 12)
        forbidden_params = {
            "sigmas",
            "noise",
            "R",
            "motion",
            "info",
            "h",
            "initial",
            "clutter_shift",
            "view",
            "src",
            "truth",
            "labels",
            "y",
        }
        assert_no_forbidden_params(ModelV3.forward, forbidden_params, "TraceSlotAssociatorV3.forward")
        assert_no_forbidden_params(ModelV3.predict, forbidden_params, "TraceSlotAssociatorV3.predict")

        violations = scan_source_compliance(COLD_START_DIR / "model_v3.py", "PHASE1_MODEL_FORBIDDEN")
        self.assertEqual(violations, [], f"Phase 1 leakage violations: {violations}")

        d = markov_scene(500001, n_cars=4, varying_j=True)
        raw = d[1]
        n = len(d[0])
        model.eval()
        with torch.inference_mode():
            out = model(raw)
            logits = out[0] if isinstance(out, tuple) else (out["logits"] if isinstance(out, dict) else out)
            pred = np.asarray(model.predict(raw), dtype=int)
        self.assertEqual(tuple(logits.shape), (n, 13))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(torch.isfinite(logits).all().item())
        self.assertEqual(pred.shape, (n,))
        self.assertTrue(np.issubdtype(pred.dtype, np.integer))
        self.assertTrue(((pred >= -1) & (pred <= 11)).all())
        argm = logits.argmax(dim=-1).cpu().numpy()
        exp_pred = np.where(argm == 12, -1, argm)
        np.testing.assert_array_equal(pred, exp_pred)

    @e2e_test("F4", tier=1, est_seconds=1.2)
    def test_t1_f4_02_return_aux_and_sparse_window_contract(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        from markov_scene import scene as markov_scene

        d = markov_scene(500002, n_cars=3, varying_j=False)
        raw = d[1]
        t_vec = raw[0]
        n = len(d[0])

        model = ModelV3(num_slots=12).eval()
        with torch.inference_mode():
            parsed = unpack_v3_output(model(raw, return_aux=True))

        self.assertEqual(tuple(parsed["logits"].shape), (n, 13))
        self.assertIsNotNone(parsed["h"], "aux must expose 'h'")
        self.assertEqual(parsed["h"].shape[0], n)
        self.assertTrue(torch.isfinite(parsed["h"]).all().item())
        self.assertIsNotNone(parsed["real_logits"], "aux must expose 'real_logits'")
        self.assertEqual(tuple(parsed["real_logits"].shape), (n,))
        self.assertIsNotNone(parsed["aff_within"], "aux must expose 'aff_within'")
        self.assertIsNotNone(parsed["aff_cross"], "aux must expose 'aff_cross'")

        if parsed["iter_logits"] is not None:
            self.assertGreaterEqual(len(parsed["iter_logits"]), 2)
            self.assertLess(
                float((parsed["iter_logits"][-1] - parsed["logits"]).abs().max().item()), 1e-5
            )

        self.assertIsNotNone(parsed["prop_edges"], "aux must expose 'prop_edges'")
        src, dst, pw = extract_prop_edges(parsed["prop_edges"])
        self.assertIsNotNone(src)
        self.assertIsNotNone(dst)
        self.assertIsNotNone(pw)
        if len(src) > 0:
            dt = (t_vec[dst] - t_vec[src]).abs()
            self.assertLessEqual(float(dt.max().item()), 6.5 + 1e-4, "Sparse edge exceeded temporal window")
            self.assertTrue((src != dst).all().item(), "prop_edges must not include self-loops")
            self.assertTrue(torch.isfinite(pw).all().item())
            self.assertGreaterEqual(float(pw.min().item()), -1e-7)
            # Check incoming weights per dst sum to 1 per head
            uniq_dst = torch.unique(dst)
            sums = torch.zeros((n, pw.shape[1]), dtype=pw.dtype)
            sums.index_add_(0, dst, pw)
            self.assertLess(float((sums[uniq_dst] - 1.0).abs().max().item()), 1e-4)

    @e2e_test("F4", tier=1, est_seconds=1.5)
    def test_t1_f4_03_row_sign_flip_invariance(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        from core import pack
        from markov_scene import scene as markov_scene
        from threeway_scene import scene as threeway_scene

        model = ModelV3(num_slots=12).eval()
        activate_zero_linear_layers(model, seed=123)

        for reports in (markov_scene(500003, n_cars=4, varying_j=True)[0], threeway_scene(500004, 0.0)[0]):
            raw1 = pack(reports)
            raw2 = pack(flip_report_signs(reports, seed=17))
            with torch.inference_mode():
                o1 = unpack_v3_output(model(raw1, return_aux=True))
                o2 = unpack_v3_output(model(raw2, return_aux=True))
            self.assertLess(float((o1["logits"] - o2["logits"]).abs().max().item()), 1e-4)
            self.assertLess(float((o1["h"] - o2["h"]).abs().max().item()), 1e-4)

    @e2e_test("F4", tier=1, est_seconds=1.5)
    def test_t1_f4_04_report_permutation_equivariance(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        from core import pack
        from markov_scene import scene as markov_scene
        from threeway_scene import scene as threeway_scene

        model = ModelV3(num_slots=12).eval()
        activate_zero_linear_layers(model, seed=124)

        for reports in (threeway_scene(500004, 0.0)[0], markov_scene(500005, n_cars=4, varying_j=True)[0]):
            perm_rep, _perm, inv = permute_reports(reports, seed=29)
            with torch.inference_mode():
                o1 = unpack_v3_output(model(pack(reports), return_aux=True))
                o2 = unpack_v3_output(model(pack(perm_rep), return_aux=True))
            inv_t = torch.as_tensor(inv, dtype=torch.long)
            self.assertLess(float((o1["logits"] - o2["logits"][inv_t]).abs().max().item()), 1e-4)
            self.assertLess(float((o1["h"] - o2["h"][inv_t]).abs().max().item()), 1e-4)

    @e2e_test("F4", tier=1, est_seconds=1.5)
    def test_t1_f4_05_slot_permutation_equivariance_and_init_symmetry(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        from markov_scene import scene as markov_scene

        d = markov_scene(500006, n_cars=3, varying_j=False)
        raw = d[1]
        model = ModelV3(num_slots=12)
        activate_zero_linear_layers(model, seed=125)

        # 1. Eval determinism independent of global RNG
        model.eval()
        with torch.inference_mode():
            l1 = unpack_v3_output(model(raw, return_aux=True))["logits"]
            torch.manual_seed(99999)
            l2 = unpack_v3_output(model(raw, return_aux=True))["logits"]
        self.assertLess(float((l1 - l2).abs().max().item()), 1e-6)

        # 2. Train stochasticity (shared-distribution slot init prevents dead slots)
        model.train()
        torch.manual_seed(11)
        la = unpack_v3_output(model(raw, return_aux=True))["logits"].detach()
        torch.manual_seed(22)
        lb = unpack_v3_output(model(raw, return_aux=True))["logits"].detach()
        self.assertGreater(
            float((la - lb).abs().max().item()),
            1e-4,
            "train() mode should draw distinct stochastic slot initializations across seeds",
        )

        # 3. K=12 slot permutation equivariance
        model.eval()
        perm = [5, 11, 2, 8, 0, 9, 4, 1, 10, 3, 7, 6]
        perm_t = torch.tensor(perm, dtype=torch.long)
        sig = inspect.signature(model.forward)
        tested_slot_perm = False
        with torch.inference_mode():
            # Option (i): kwarg slot_eps / init_slots
            for kw in ("slot_eps", "init_slots"):
                if kw in sig.parameters:
                    # Find expected shape from buffer or probe
                    buf = getattr(model, "eval_slot_eps", getattr(model, "slot_init", None))
                    if buf is not None:
                        eps = torch.randn(buf.shape, generator=torch.Generator().manual_seed(7))
                        lp1 = unpack_v3_output(model(raw, return_aux=True, **{kw: eps}))["logits"]
                        lp2 = unpack_v3_output(model(raw, return_aux=True, **{kw: eps[perm_t]}))["logits"]
                        self.assertLess(float((lp1[:, perm_t] - lp2[:, :12]).abs().max().item()), 1e-4)
                        self.assertLess(float((lp1[:, -1] - lp2[:, -1]).abs().max().item()), 1e-4)
                        tested_slot_perm = True
                        break
            # Option (ii): registered buffer/param eval_slot_eps or slot_init
            if not tested_slot_perm:
                for attr in ("eval_slot_eps", "slot_init", "eval_slots"):
                    buf = getattr(model, attr, None)
                    if isinstance(buf, torch.Tensor) and buf.shape[0] == 12:
                        orig = buf.data.clone()
                        try:
                            lp1 = unpack_v3_output(model(raw, return_aux=True))["logits"]
                            buf.data.copy_(orig[perm_t])
                            lp2 = unpack_v3_output(model(raw, return_aux=True))["logits"]
                        finally:
                            buf.data.copy_(orig)
                        self.assertLess(float((lp1[:, perm_t] - lp2[:, :12]).abs().max().item()), 1e-4)
                        self.assertLess(float((lp1[:, -1] - lp2[:, -1]).abs().max().item()), 1e-4)
                        tested_slot_perm = True
                        break
        self.assertTrue(
            tested_slot_perm,
            "TraceSlotAssociatorV3 must expose slot_eps/init_slots kwarg or eval_slot_eps/slot_init tensor for K=12 slot permutation verification",
        )

        # 4. Configurable num_slots in {8, 12, 16}
        for k in (8, 16):
            mk = ModelV3(num_slots=k).eval()
            with torch.inference_mode():
                lk = unpack_v3_output(mk(raw, return_aux=True))["logits"]
            self.assertEqual(tuple(lk.shape), (len(d[0]), k + 1))

    @e2e_test("F4", tier=1, est_seconds=0.8)
    def test_t1_f4_06_multi_row_ragged_sign_and_row_order_invariance(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        from core import Report, pack

        rng = np.random.default_rng(406)
        rep1, rep2 = [], []
        for i in range(24):
            m = int((i % 3) + 1)
            t = float(i * 0.6)
            z = rng.normal(0.0, 0.5, size=(m,))
            J = rng.normal(0.0, 1.0, size=(m, 4))
            rep1.append(Report(t, z, J))
            p = rng.permutation(m)
            s = rng.choice([-1.0, 1.0], size=(m,))
            rep2.append(Report(t, z[p] * s, J[p] * s[:, None]))

        model = ModelV3(num_slots=12).eval()
        activate_zero_linear_layers(model, seed=126)
        with torch.inference_mode():
            l1 = unpack_v3_output(model(pack(rep1), return_aux=True))["logits"]
            l2 = unpack_v3_output(model(pack(rep2), return_aux=True))["logits"]
        self.assertLess(float((l1 - l2).abs().max().item()), 1e-4)

    @e2e_test("F4", tier=1, est_seconds=1.5)
    def test_t1_f4_07_load_phase1_checkpoint_v3_and_legacy_v2(self) -> None:
        bootstrap_runtime()
        import torch

        mod = require_module("model_v3", "F4")
        ModelV3 = require_attr(mod, "TraceSlotAssociatorV3", "F4")
        load_p1 = require_attr(mod, "load_phase1_checkpoint", "F4")
        from markov_scene import scene as markov_scene
        from model_v2 import TraceSlotAssociatorV2

        raw = markov_scene(500001, n_cars=2)[1]

        # (a) Legacy Phase 1B V2 checkpoint
        p1b_path = RUNS_DIR / "cold_start_phase1b" / "best.pt"
        ck_v2 = require_checkpoint(p1b_path, "F4")
        m_v2_loaded, _meta_v2 = load_p1(str(p1b_path), device="cpu")
        self.assertEqual(m_v2_loaded.num_slots, 8)
        m_v2_ref = TraceSlotAssociatorV2(**ck_v2["config"])
        m_v2_ref.load_state_dict(ck_v2["model"])
        m_v2_ref.eval()
        m_v2_loaded.eval()
        with torch.inference_mode():
            l_ref = m_v2_ref(raw)["logits"]
            o_ld = m_v2_loaded(raw)
            l_ld = o_ld["logits"] if isinstance(o_ld, dict) else (o_ld[0] if isinstance(o_ld, tuple) else o_ld)
        self.assertLess(float((l_ref - l_ld).abs().max().item()), 1e-6)

        # (b) Fresh V3 checkpoint save & reload
        m_v3 = ModelV3(num_slots=12).eval()
        cfg = getattr(m_v3, "config", {"num_slots": 12})
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "v3.pt"
            torch.save({"arch": "v3", "config": cfg, "model": m_v3.state_dict(), "step": 1, "scenes": 4}, p)
            m_v3_ld, meta = load_p1(str(p), device="cpu")
            self.assertEqual(m_v3_ld.num_slots, 12)
            self.assertIsInstance(meta, dict)
            m_v3_ld.eval()
            with torch.inference_mode():
                l1 = unpack_v3_output(m_v3(raw, return_aux=True))["logits"]
                l2 = unpack_v3_output(m_v3_ld(raw, return_aux=True))["logits"]
            self.assertLess(float((l1 - l2).abs().max().item()), 1e-6)


# ===========================================================================
# Feature F5: Phase 1C/V3 Resumable Training & Held-Out Eval (6 tests)
# ===========================================================================
class TestTier1F5TrainEvalV3(unittest.TestCase):
    @e2e_test("F5", tier=1, est_seconds=0.2)
    def test_t1_f5_01_disjoint_roots_and_no_test_leakage(self) -> None:
        train_p = require_file(COLD_START_DIR / "train_v3.py", "F5")
        eval_p = require_file(COLD_START_DIR / "eval_v3.py", "F5")
        violations = scan_source_compliance(train_p, "TRAINER_NO_TEST_ROOTS")
        self.assertEqual(violations, [], f"train_v3.py root/leakage violations: {violations}")
        train_src = train_p.read_text(encoding="utf-8")
        self.assertTrue(
            "TRAIN_PHASE1C_ROOT" in train_src or "99001" in train_src,
            "train_v3.py must train on TRAIN_PHASE1C_ROOT (99001)",
        )
        eval_src = eval_p.read_text(encoding="utf-8")
        for root_id, const_name in (
            ("77003", "TEST_THREEWAY_FIXED_ROOT"),
            ("77004", "TEST_THREEWAY_VARYJ_ROOT"),
            ("88003", "TEST_MARKOV03_FIXED_ROOT"),
            ("88004", "TEST_MARKOV03_VARYJ_ROOT"),
            ("99003", "TEST_MARKOV06_FIXED_ROOT"),
            ("99004", "TEST_MARKOV06_VARYJ_ROOT"),
        ):
            self.assertTrue(
                root_id in eval_src or const_name in eval_src,
                f"eval_v3.py missing frozen test regime {root_id}/{const_name}",
            )

    @e2e_test("F5", tier=1, est_seconds=2.5)
    def test_t1_f5_02_zero_scene_repetition_and_0_6_regime_coverage(self) -> None:
        bootstrap_runtime()
        require_file(COLD_START_DIR / "train_v3.py", "F5")
        roots = require_module("roots", "F1")
        sample_fn = require_attr(roots, "sample_training_scene", "F1")
        from sensor_scene import draw

        regimes = discover_training_regimes(roots, 99001)
        pairs = set()
        mk_counts = set()
        seen_tags = set()
        # Sample 100 scenes (fast, verifying 0..6 and all 4 regimes; verify draw uniqueness over 400 indices)
        for step in range(1, 26):
            for accum in range(4):
                idx = (step - 1) * 4 + accum
                tag, reg_arg, max_cars = regimes[idx % 4]
                n_cars = idx % (max_cars + 1)
                seed, data, _ = sample_fn(99001, step, accum, reg_arg, n_cars)
                pairs.add((tag, int(seed)))
                seen_tags.add(tag)
                if "markov" in tag:
                    mk_counts.add(int(data[5].shape[1]))
        self.assertEqual(len(pairs), 100, "Duplicate training (regime, seed) detected")
        self.assertEqual(len(seen_tags), 4)
        self.assertEqual(mk_counts, set(range(7)))

        # Disjoint from all dev & test roots
        reserved = set()
        for r, dom, cnt in (
            (77002, 7, 24),
            (77003, 7, 48),
            (77004, 7, 24),
            (88002, 7, 24),
            (88003, 7, 48),
            (88004, 7, 24),
            (99002, 7, 28),
            (99002, 8, 28),
            (99003, 7, 56),
            (99004, 7, 28),
            (110002, 7, 24),
            (110002, 8, 28),
            (110002, 9, 28),
        ):
            reserved.update(draw(r, dom, 0, cnt))
        drawn_seeds = {s for _, s in pairs}
        self.assertTrue(drawn_seeds.isdisjoint(reserved))

    @e2e_test("F5", tier=1, est_seconds=12.0)
    def test_t1_f5_03_smoke_train_atomic_checkpoints_and_reload_parity(self) -> None:
        bootstrap_runtime()
        import torch

        train_p = require_file(COLD_START_DIR / "train_v3.py", "F5")
        load_p1 = require_attr("model_v3", "load_phase1_checkpoint", "F4")
        from markov_scene import scene as markov_scene

        out_flag = discover_cli_flag(train_p, ["--out", "--out-dir", "--output", "--run-dir"])
        steps_flag = discover_cli_flag(train_p, ["--steps", "--max-steps", "--total-steps"])
        eval_flag = discover_cli_flag(train_p, ["--eval-every", "--val-every"])
        accum_flag = discover_cli_flag(train_p, ["--accum", "--grad-accum", "--batch-size"])
        dev_flag = discover_cli_flag(train_p, ["--dev-count", "--eval-count", "--n-dev"])
        self.assertIsNotNone(out_flag, "train_v3.py must support --out/--out-dir")
        self.assertIsNotNone(steps_flag, "train_v3.py must support --steps")

        with tempfile.TemporaryDirectory() as tmp:
            cmd = [str(VENV_PYTHON), str(train_p), out_flag, tmp, steps_flag, "1"]
            if eval_flag:
                cmd += [eval_flag, "1"]
            if accum_flag:
                cmd += [accum_flag, "1"]
            if dev_flag:
                cmd += [dev_flag, "7"]
            proc = subprocess.run(
                cmd, cwd=str(REPO_ROOT), env=clean_subprocess_env(), capture_output=True, text=True, timeout=180
            )
            self.assertEqual(proc.returncode, 0, f"train_v3 smoke failed:\n{proc.stderr}\n{proc.stdout}")

            tmp_p = Path(tmp)
            self.assertEqual(list(tmp_p.glob("*.tmp")), [], "Leftover .tmp checkpoint fragments found")
            resume_p = require_file(tmp_p / "resume.pt", "F5", min_bytes=1024)
            best_p = require_file(tmp_p / "best.pt", "F5", min_bytes=1024)
            ck_r = require_checkpoint(resume_p, "F5")
            ck_b = require_checkpoint(best_p, "F5")
            self.assertEqual(int(ck_r["step"]), 1)
            self.assertGreater(int(ck_r.get("scenes", 1)), 0)
            self.assertEqual(int(ck_b.get("config", {}).get("num_slots", 12)), 12)
            self.assertIn("opt", ck_r)

            m_ld, _ = load_p1(str(best_p), device="cpu")
            m_ld.eval()
            raw = markov_scene(500001, n_cars=2)[1]
            with torch.inference_mode():
                l1 = unpack_v3_output(m_ld(raw, return_aux=True))["logits"]
                l2 = unpack_v3_output(m_ld(raw, return_aux=True))["logits"]
            self.assertLess(float((l1 - l2).abs().max().item()), 1e-6)

    @e2e_test("F5", tier=1, est_seconds=18.0)
    def test_t1_f5_04_resumable_monotonicity_and_history_append(self) -> None:
        train_p = require_file(COLD_START_DIR / "train_v3.py", "F5")
        out_flag = discover_cli_flag(train_p, ["--out", "--out-dir", "--output", "--run-dir"])
        steps_flag = discover_cli_flag(train_p, ["--steps", "--max-steps", "--total-steps"])
        eval_flag = discover_cli_flag(train_p, ["--eval-every", "--val-every"])
        accum_flag = discover_cli_flag(train_p, ["--accum", "--grad-accum", "--batch-size"])
        dev_flag = discover_cli_flag(train_p, ["--dev-count", "--eval-count", "--n-dev"])
        self.assertIsNotNone(out_flag)
        self.assertIsNotNone(steps_flag)

        with tempfile.TemporaryDirectory() as tmp:
            base_cmd = [str(VENV_PYTHON), str(train_p), out_flag, tmp]
            if eval_flag:
                base_cmd += [eval_flag, "1"]
            if accum_flag:
                base_cmd += [accum_flag, "1"]
            if dev_flag:
                base_cmd += [dev_flag, "7"]

            p1 = subprocess.run(
                base_cmd + [steps_flag, "1"],
                cwd=str(REPO_ROOT), env=clean_subprocess_env(), capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(p1.returncode, 0, f"Step 1 failed:\n{p1.stderr}")
            ck1 = require_checkpoint(Path(tmp) / "resume.pt", "F5")
            best1 = require_checkpoint(Path(tmp) / "best.pt", "F5")
            hist_p = Path(tmp) / "history.jsonl"
            hist1 = hist_p.read_text(encoding="utf-8").splitlines() if hist_p.is_file() else []

            p2 = subprocess.run(
                base_cmd + [steps_flag, "2"],
                cwd=str(REPO_ROOT), env=clean_subprocess_env(), capture_output=True, text=True, timeout=180,
            )
            self.assertEqual(p2.returncode, 0, f"Step 2 resume failed:\n{p2.stderr}")
            ck2 = require_checkpoint(Path(tmp) / "resume.pt", "F5")
            best2 = require_checkpoint(Path(tmp) / "best.pt", "F5")
            self.assertEqual(int(ck2["step"]), 2)
            self.assertGreater(int(ck2["scenes"]), int(ck1["scenes"]))
            self.assertGreaterEqual(float(best2["best_score"]), float(best1["best_score"]))
            if hist1:
                hist2 = hist_p.read_text(encoding="utf-8").splitlines()
                self.assertGreaterEqual(len(hist2), len(hist1))
                self.assertEqual(hist2[0], hist1[0], "history.jsonl was overwritten instead of appended")

    @e2e_test("F5", tier=1, est_seconds=2.5)
    def test_t1_f5_05_milestone1_checkpoint_contract_and_trained_invariances(self) -> None:
        bootstrap_runtime()
        import torch

        load_p1 = require_attr("model_v3", "load_phase1_checkpoint", "F4")
        ckpt_p = RUNS_DIR / "cold_start_phase1c" / "best.pt"
        ck = require_checkpoint(ckpt_p, "F5")
        model, meta = load_p1(str(ckpt_p), device="cpu")
        model.eval()
        self.assertEqual(model.num_slots, 12)
        self.assertGreater(int(ck.get("step", meta.get("step", 0))), 0)
        self.assertGreater(int(ck.get("scenes", meta.get("scenes", 0))), 0)

        from core import pack
        from markov_scene import scene as markov_scene

        # Trained weights must pass sign-flip invariance & report permutation equivariance
        d4 = markov_scene(500003, n_cars=4, varying_j=True)
        rep = d4[0]
        rep_flip = flip_report_signs(rep, seed=55)
        rep_perm, _p, inv = permute_reports(rep, seed=56)
        with torch.inference_mode():
            l0 = unpack_v3_output(model(pack(rep), return_aux=True))["logits"]
            lf = unpack_v3_output(model(pack(rep_flip), return_aux=True))["logits"]
            lp = unpack_v3_output(model(pack(rep_perm), return_aux=True))["logits"]
        self.assertLess(float((l0 - lf).abs().max().item()), 1e-4)
        self.assertLess(float((l0 - lp[torch.as_tensor(inv)]).abs().max().item()), 1e-4)

        for n in range(7):
            dn = markov_scene(500040 + n, n_cars=n, varying_j=(n % 2 == 1))
            with torch.inference_mode():
                pred = np.asarray(model.predict(dn[1]), dtype=int)
            self.assertEqual(pred.shape, (len(dn[0]),))
            self.assertTrue(((pred >= -1) & (pred <= 11)).all())

    @e2e_test("F5", tier=1, est_seconds=4.0)
    def test_t1_f5_06_trained_slot_utilization_no_dead_slot_collapse(self) -> None:
        bootstrap_runtime()
        import torch

        load_p1 = require_attr("model_v3", "load_phase1_checkpoint", "F4")
        ckpt_p = RUNS_DIR / "cold_start_phase1c" / "best.pt"
        require_checkpoint(ckpt_p, "F5")
        model, _ = load_p1(str(ckpt_p), device="cpu")
        model.eval()
        from markov_scene import scene as markov_scene

        all_used_slots = set()
        six_car_slots_max = 0
        for i in range(14):
            n = i % 7
            d = markov_scene(500010 + i, n_cars=n, varying_j=False)
            with torch.inference_mode():
                pred = np.asarray(model.predict(d[1]), dtype=int)
            used = set(int(s) for s in pred if s >= 0)
            all_used_slots.update(used)
            if n == 6:
                six_car_slots_max = max(six_car_slots_max, len(used))
        self.assertGreaterEqual(
            len(all_used_slots),
            6,
            f"Dead-slot collapse: only {len(all_used_slots)}/12 slots used ({sorted(all_used_slots)})",
        )
        self.assertGreaterEqual(
            six_car_slots_max,
            4,
            f"6-car scene only activated {six_car_slots_max} slots",
        )


# ===========================================================================
# Feature F6: Analytical Vectorized Robust Bidir KF + LOO-RTS (7 tests)
# ===========================================================================
class TestTier1F6RobustKF(unittest.TestCase):
    @e2e_test("F6", tier=1, est_seconds=0.3)
    def test_t1_f6_01_analytical_singer_fq_exact_parity_and_psd(self) -> None:
        bootstrap_runtime()
        singer_fq = require_attr("robust_kf_evidence", "singer_fq_batch", "F6")
        from maneuver import MOTION
        from markov_scene import MARKOV_EVAL_MOTION

        dts = np.array([0.0, 1e-5, 1e-3, 0.05, 0.25, 1.37, 7.0, 35.0, 50.0], dtype=np.float64)
        for motion in (MOTION, MARKOV_EVAL_MOTION):
            F, Q = singer_fq(dts, motion.tau, motion.acc_sigma)
            self.assertEqual(F.shape, (len(dts), 6, 6))
            self.assertEqual(Q.shape, (len(dts), 6, 6))
            self.assertLess(float(np.abs(Q - np.swapaxes(Q, -1, -2)).max()), 1e-14)
            for idx, dt in enumerate(dts):
                F_ref, Q_ref = motion.transition(float(dt))
                self.assertLess(
                    float(np.abs(F[idx] - F_ref).max()),
                    1e-10,
                    f"F mismatch at dt={dt} (tau={motion.tau})",
                )
                self.assertLess(
                    float(np.abs(Q[idx] - Q_ref).max()),
                    1e-10,
                    f"Q mismatch at dt={dt} (tau={motion.tau})",
                )
                eigs = np.linalg.eigvalsh(0.5 * (Q[idx] + Q[idx].T))
                self.assertGreaterEqual(float(eigs.min()), -1e-15)
                if dt >= 1e-3:
                    self.assertGreater(float(eigs.min()), 0.0)

    @e2e_test("F6", tier=1, est_seconds=1.5)
    def test_t1_f6_02_output_contract_and_zero_leakage_audit(self) -> None:
        bootstrap_runtime()
        mod = require_module("robust_kf_evidence", "F6")
        compute_ev = require_attr(mod, "compute_robust_kf_evidence", "F6")
        from maneuver import MOTION
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene
        from threeway_scene import scene as threeway_scene

        assert_no_forbidden_params(
            compute_ev,
            {"info", "clutter_shift", "view", "truth", "src", "source", "labels", "h"},
            "compute_robust_kf_evidence",
        )
        violations = scan_source_compliance(
            COLD_START_DIR / "robust_kf_evidence.py", "PHASE2_MODEL_FORBIDDEN"
        )
        self.assertEqual(violations, [], f"robust_kf_evidence leakage violations: {violations}")

        rng = np.random.default_rng(602)
        for data, motion in (
            (threeway_scene(500008, 0.0), MOTION),
            (markov_scene(500009, n_cars=6, varying_j=False), MARKOV_EVAL_MOTION),
        ):
            reports, sigmas = data[0], data[6]
            n = len(reports)
            raw_p = rng.uniform(0.01, 1.0, size=(n, 13))
            probs = (raw_p / raw_p.sum(axis=-1, keepdims=True)).astype(np.float32)
            ev = compute_ev(reports, sigmas, probs, motion, contamination=0.15)
            self.assertEqual(ev["E_pair"].shape, (n, 12, 16))
            self.assertEqual(ev["E_pair"].dtype, np.float32)
            self.assertEqual(ev["E_slot"].shape, (12, 6))
            self.assertEqual(ev["E_slot"].dtype, np.float32)
            self.assertEqual(ev["E_ss"].shape, (12, 12, 4))
            self.assertEqual(ev["E_ss"].dtype, np.float32)
            for k in ("E_pair", "E_slot", "E_ss", "llr_s", "nis_s", "llr_f", "llr_b", "d2_fb"):
                self.assertIn(k, ev, f"Missing key {k!r}")
                self.assertTrue(np.isfinite(ev[k]).all(), f"Non-finite values in {k!r}")
            self.assertEqual(ev["ok_s"].shape, (n, 12))
            self.assertEqual(ev["ok_s"].dtype, np.bool_)
            self.assertGreaterEqual(float(ev["nis_s"].min()), -1e-7)
            self.assertGreaterEqual(float(ev["d2_fb"].min()), -1e-7)

    @e2e_test("F6", tier=1, est_seconds=1.5)
    def test_t1_f6_03_strict_zero_self_leakage_dual_proof(self) -> None:
        bootstrap_runtime()
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        from core import Report
        from maneuver import MOTION

        # Build synthetic 2-car scene with explicit equal-time pair (i, j) at t=10.0
        # Slot 0 has 6 reports strictly before t=10 and 6 strictly after t=10
        times = [1.0, 2.5, 4.0, 5.5, 7.0, 8.5, 10.0, 10.0, 11.5, 13.0, 14.5, 16.0, 17.5, 19.0]
        reports: List[Report] = []
        sigmas: List[np.ndarray] = []
        probs = np.zeros((len(times) + 8, 13), dtype=np.float64)
        for idx, t in enumerate(times):
            # Smooth linear motion x = 0.02*t, y = -0.01*t
            x, y, vx, vy = 0.02 * t, -0.01 * t, 0.02, -0.01
            ang = 0.4 * idx
            J = np.array([[math.cos(ang), math.sin(ang), 0.2 * math.cos(ang), 0.2 * math.sin(ang)]])
            z = np.array([float(J[0] @ np.array([x, y, vx, vy]))])
            reports.append(Report(t, z, J))
            sigmas.append(np.array([0.004]))
            probs[idx, 0] = 0.95
            probs[idx, 12] = 0.05
        # Add 8 reports on slot 1
        for k in range(8):
            t = 2.0 + 2.0 * k
            J = np.array([[1.0, 0.0, 0.0, 0.0]])
            z = np.array([0.5 - 0.015 * t])
            reports.append(Report(t, z, J))
            sigmas.append(np.array([0.004]))
            probs[len(times) + k, 1] = 0.95
            probs[len(times) + k, 12] = 0.05

        i, j = 6, 7  # exact equal-time siblings at t=10.0

        for contam in (0.15, 0.0):
            base = compute_ev(reports, sigmas, probs.copy(), MOTION, contamination=contam)
            self.assertTrue(bool(base["ok_s"][i, 0]), f"Report i must have LOO support (contam={contam})")

            # Part A1: Change confidence probs[i, 0]: 0.95 -> 0.55
            p_a1 = probs.copy()
            p_a1[i, 0], p_a1[i, 12] = 0.55, 0.45
            ev_a1 = compute_ev(reports, sigmas, p_a1, MOTION, contamination=contam)
            for k in ("llr_s", "nis_s", "llr_f", "llr_b", "d2_fb"):
                self.assertLess(float(np.abs(base[k][i] - ev_a1[k][i]).max()), 1e-10, f"A1 {k} leaked")
            self.assertLess(float(np.abs(base["E_pair"][i] - ev_a1["E_pair"][i]).max()), 1e-6)

            # Part A2: Reassign report i to clutter
            p_a2 = probs.copy()
            p_a2[i, :] = 0.0
            p_a2[i, 12] = 1.0
            ev_a2 = compute_ev(reports, sigmas, p_a2, MOTION, contamination=contam)
            for k in ("llr_s", "nis_s", "llr_f", "llr_b", "d2_fb"):
                self.assertLess(float(np.abs(base[k][i] - ev_a2[k][i]).max()), 1e-10, f"A2 {k}[i] leaked")
                self.assertLess(float(np.abs(base[k][j] - ev_a2[k][j]).max()), 1e-10, f"A2 {k}[j] leaked")

            # Part B & C: Quadratic NIS second-difference ratio (25.0) & S_quad == S_llr
            z0 = float(reports[i].z[0])

            def eval_at(z_val: float) -> Tuple[float, float]:
                rep_mod = list(reports)
                rep_mod[i] = Report(reports[i].time, np.array([z_val]), reports[i].J)
                e = compute_ev(rep_mod, sigmas, probs, MOTION, contamination=contam)
                return float(e["nis_s"][i, 0]), float(e["llr_s"][i, 0])

            nis0, llr0 = eval_at(z0)
            nis_p1, llr_p1 = eval_at(z0 + 0.2)
            nis_m1, llr_m1 = eval_at(z0 - 0.2)
            nis_p2, llr_p2 = eval_at(z0 + 1.0)
            nis_m2, llr_m2 = eval_at(z0 - 1.0)

            d2_small = nis_p1 + nis_m1 - 2.0 * nis0
            d2_large = nis_p2 + nis_m2 - 2.0 * nis0
            self.assertGreater(d2_small, 0.0)
            ratio = d2_large / d2_small
            self.assertAlmostEqual(
                ratio, 25.0, delta=25.0 * 1e-4, msg=f"Quadratic ratio failed (contam={contam}): {ratio}"
            )

            s_quad = (2.0 * (0.2 ** 2)) / d2_small
            c0 = 2.0 * llr0 + nis0 - z0 * z0
            for z_val, nis_v, llr_v in (
                (z0 + 0.2, nis_p1, llr_p1),
                (z0 - 0.2, nis_m1, llr_m1),
                (z0 + 1.0, nis_p2, llr_p2),
                (z0 - 1.0, nis_m2, llr_m2),
            ):
                cz = 2.0 * llr_v + nis_v - z_val * z_val
                self.assertLess(abs(cz - c0), 1e-5, f"C(z) not constant (contam={contam}): {cz} vs {c0}")
            s_llr = math.exp(-c0)
            self.assertLess(
                abs(s_quad - s_llr) / max(s_llr, 1e-12),
                1e-4,
                f"S_quad ({s_quad}) != S_llr ({s_llr}) — linear self-leakage or hidden clutter_shift!",
            )

            # Part D: Outlier z_i + 10.0 & equal-time sibling isolation
            rep_out = list(reports)
            rep_out[i] = Report(reports[i].time, np.array([z0 + 10.0]), reports[i].J)
            ev_out = compute_ev(rep_out, sigmas, probs, MOTION, contamination=contam)
            self.assertGreater(float(ev_out["nis_s"][i, 0]), nis0 + 100.0)
            self.assertLess(float(ev_out["llr_s"][i, 0]), llr0 - 50.0)
            for k in ("llr_f", "llr_b", "llr_s", "nis_s", "d2_fb"):
                self.assertLess(float(np.abs(base[k][j] - ev_out[k][j]).max()), 1e-12)

    @e2e_test("F6", tier=1, est_seconds=1.5)
    def test_t1_f6_04_equal_time_tie_permutation_equivariance_with_contamination(self) -> None:
        bootstrap_runtime()
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        from core import Report
        from maneuver import MOTION
        from threeway_scene import scene as threeway_scene

        # (a) Synthetic track with 4 exact ties at t=10.0 (including 1 outlier), followed by t=12..22
        reports: List[Report] = []
        sigmas: List[np.ndarray] = []
        for t in (2.0, 4.0, 6.0, 8.0):
            reports.append(Report(t, np.array([0.02 * t]), np.array([[1.0, 0.0, 0.0, 0.0]])))
            sigmas.append(np.array([0.004]))
        # 4 equal-time reports at t=10.0 with different J and 1 outlier
        tie_specs = [
            (0.20, [1.0, 0.0, 0.0, 0.0]),
            (0.70, [1.0, 0.0, 0.0, 0.0]),  # gross outlier (+0.5)
            (0.1414, [0.70710678, 0.70710678, 0.0, 0.0]),
            (0.0, [0.0, 1.0, 0.0, 0.0]),
        ]
        for zv, jv in tie_specs:
            reports.append(Report(10.0, np.array([zv]), np.array([jv])))
            sigmas.append(np.array([0.004]))
        for t in (12.0, 14.0, 16.0, 18.0, 20.0, 22.0):
            reports.append(Report(t, np.array([0.02 * t]), np.array([[1.0, 0.0, 0.0, 0.0]])))
            sigmas.append(np.array([0.004]))

        probs_syn = np.zeros((len(reports), 13), dtype=np.float64)
        probs_syn[:, 0] = 0.92
        probs_syn[:, 12] = 0.08

        # (b) Real threeway_scene with 0.25s grid ties
        tw = threeway_scene(500004, 0.0)
        rng = np.random.default_rng(604)
        p_tw = rng.uniform(0.05, 1.0, size=(len(tw[0]), 13))
        p_tw /= p_tw.sum(axis=-1, keepdims=True)

        for reps, sigs, prb in ((reports, sigmas, probs_syn), (tw[0], tw[6], p_tw)):
            p_reps, perm, inv = permute_reports(reps, seed=64)
            p_sigs = [sigs[int(i)] for i in perm]
            p_prb = prb[perm]
            for contam in (0.15, 0.30):
                e1 = compute_ev(reps, sigs, prb, MOTION, contamination=contam)
                e2 = compute_ev(p_reps, p_sigs, p_prb, MOTION, contamination=contam)
                for k in ("E_pair", "llr_s", "nis_s", "llr_f", "llr_b", "d2_fb"):
                    self.assertLess(
                        float(np.abs(e1[k] - e2[k][inv]).max()),
                        1e-5,
                        f"Equal-time tie perm mismatch on {k} (contam={contam})",
                    )
                self.assertLess(float(np.abs(e1["E_slot"] - e2["E_slot"]).max()), 1e-5)
                self.assertLess(float(np.abs(e1["E_ss"] - e2["E_ss"]).max()), 1e-5)

    @e2e_test("F6", tier=1, est_seconds=1.5)
    def test_t1_f6_05_row_sign_invariance_and_slot_permutation_equivariance(self) -> None:
        bootstrap_runtime()
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        d = markov_scene(500005, n_cars=4, varying_j=True)
        reports, sigmas = d[0], d[6]
        rng = np.random.default_rng(605)
        probs = rng.uniform(0.01, 1.0, size=(len(reports), 13))
        probs /= probs.sum(axis=-1, keepdims=True)

        e1 = compute_ev(reports, sigmas, probs, MARKOV_EVAL_MOTION, contamination=0.15)
        # 1. Row sign-flip invariance
        e_flip = compute_ev(
            flip_report_signs(reports, seed=65), sigmas, probs, MARKOV_EVAL_MOTION, contamination=0.15
        )
        for k in ("E_pair", "E_slot", "E_ss", "llr_s", "nis_s", "llr_f", "llr_b", "d2_fb"):
            self.assertLess(float(np.abs(e1[k] - e_flip[k]).max()), 1e-5, f"Sign-flip broke {k}")

        # 2. K=12 slot permutation equivariance
        perm = np.array([5, 11, 2, 8, 0, 9, 4, 1, 10, 3, 7, 6])
        probs_p = probs.copy()
        probs_p[:, :12] = probs[:, perm]
        e_sp = compute_ev(reports, sigmas, probs_p, MARKOV_EVAL_MOTION, contamination=0.15)
        self.assertLess(float(np.abs(e_sp["E_pair"] - e1["E_pair"][:, perm, :]).max()), 1e-5)
        self.assertLess(float(np.abs(e_sp["E_slot"] - e1["E_slot"][perm, :]).max()), 1e-5)
        self.assertLess(float(np.abs(e_sp["E_ss"] - e1["E_ss"][np.ix_(perm, perm)]).max()), 1e-5)
        self.assertLess(float(np.abs(e_sp["llr_s"] - e1["llr_s"][:, perm]).max()), 1e-5)

    @e2e_test("F6", tier=1, est_seconds=2.0)
    def test_t1_f6_06_poisoned_track_robustness_and_unrobust_reference_parity(self) -> None:
        bootstrap_runtime()
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        from core import Report
        from fit_evidence import predictive_llr
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        d = markov_scene(500066, n_cars=2, varying_j=False)
        reports, sigmas, src = list(d[0]), list(d[6]), np.asarray(d[4], dtype=int)
        n = len(reports)
        probs = np.zeros((n, 13), dtype=np.float64)
        for i in range(n):
            probs[i, src[i] if src[i] >= 0 else 12] = 1.0

        # (b) Clean unpoisoned reference parity vs fit_evidence.predictive_llr (contamination=0.0)
        ev_clean = compute_ev(
            reports, sigmas, probs, MARKOV_EVAL_MOTION, contamination=0.0, weight_gamma=0.0
        )
        groups = [int(s) for s in src]
        ref_f = predictive_llr(
            reports, groups, sigmas, motion=MARKOV_EVAL_MOTION, clutter_shift=0.0,
            history_support=True, future=False, contamination=0.0,
        )
        ref_b = predictive_llr(
            reports, groups, sigmas, motion=MARKOV_EVAL_MOTION, clutter_shift=0.0,
            history_support=True, future=True, contamination=0.0,
        )
        # Compare on supported entries
        for ref_arr, got_arr, label in ((ref_f, ev_clean["llr_f"], "llr_f"), (ref_b, ev_clean["llr_b"], "llr_b")):
            valid_mask = np.isfinite(ref_arr[:, :2]) & (np.abs(ref_arr[:, :2]) > 1e-9)
            if valid_mask.any():
                diff = float(np.abs(ref_arr[:, :2][valid_mask] - got_arr[:, :2][valid_mask]).max())
                self.assertLess(diff, 1e-4, f"{label} vs fit_evidence.predictive_llr diff={diff}")

        # (a) Poisoned track: inject 4 gross outliers (+0.5) on slot 0 in t in [15, 20]
        c0_mid = [i for i in range(n) if src[i] == 0 and 15.0 <= reports[i].time <= 20.0][:4]
        self.assertGreaterEqual(len(c0_mid), 2)
        rep_pois = list(reports)
        for idx in c0_mid:
            rep_pois[idx] = Report(reports[idx].time, reports[idx].z + 0.5, reports[idx].J)
        ev_rob = compute_ev(rep_pois, sigmas, probs, MARKOV_EVAL_MOTION, contamination=0.15)
        ev_unr = compute_ev(rep_pois, sigmas, probs, MARKOV_EVAL_MOTION, contamination=0.0)

        clean_c0 = [i for i in range(n) if src[i] == 0 and i not in c0_mid and ev_rob["ok_s"][i, 0]]
        self.assertGreater(len(clean_c0), 10)
        self.assertGreater(
            float(np.median(ev_rob["llr_s"][clean_c0, 0])),
            float(np.median(ev_unr["llr_s"][clean_c0, 0])),
            "Robust contamination=0.15 should beat unrobust contamination=0.0 on clean inliers",
        )
        self.assertLess(
            float(np.median(ev_rob["nis_s"][clean_c0, 0])),
            float(np.median(ev_unr["nis_s"][clean_c0, 0])),
        )
        for idx in c0_mid:
            self.assertGreater(float(ev_rob["nis_s"][idx, 0]), 10.0)
            self.assertLess(float(ev_rob["llr_s"][idx, 0]), 0.0)

    @e2e_test("F6", tier=1, est_seconds=1.5)
    def test_t1_f6_07_1vcpu_runtime_budget_6car_markov5(self) -> None:
        bootstrap_runtime()
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        # Typical 6-car markov5 scene (~900-1000 reports, 6 active slots / K=12)
        d = markov_scene(500067, n_cars=6, varying_j=False)
        reports, sigmas, src = d[0], d[6], np.asarray(d[4], dtype=int)
        probs = np.full((len(reports), 13), 0.005, dtype=np.float32)
        for i, s in enumerate(src):
            probs[i, s if s >= 0 else 12] = 0.94
        probs /= probs.sum(axis=-1, keepdims=True)

        # 1 warmup + 3 timed passes
        compute_ev(reports, sigmas, probs, MARKOV_EVAL_MOTION, contamination=0.15)
        times_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            compute_ev(reports, sigmas, probs, MARKOV_EVAL_MOTION, contamination=0.15)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        med_ms = float(np.median(times_ms))
        self.assertLess(
            med_ms,
            250.0,
            f"Robust KF pass took {med_ms:.1f} ms on N={len(reports)} (> 250 ms budget)",
        )


# ===========================================================================
# Feature F7: Phase 2 Closed-Loop Neural Refiner & Pipeline (7 tests)
# ===========================================================================
class TestTier1F7Phase2Refiner(unittest.TestCase):
    @e2e_test("F7", tier=1, est_seconds=1.5)
    def test_t1_f7_01_api_contract_and_anti_cheating_audit(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        p2_mod = require_module("phase2_refiner", "F7")
        RefinerCls = require_attr(p2_mod, "ClosedLoopKFRefiner", "F7")
        run_pipe = require_attr(p2_mod, "run_cold_start_pipeline", "F7")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        forbidden = {"info", "clutter_shift", "view", "initial", "src", "source", "truth", "labels", "y"}
        assert_no_forbidden_params(RefinerCls.step, forbidden, "ClosedLoopKFRefiner.step")
        assert_no_forbidden_params(run_pipe, forbidden, "run_cold_start_pipeline")
        violations = scan_source_compliance(
            COLD_START_DIR / "phase2_refiner.py", "PHASE2_MODEL_FORBIDDEN"
        )
        self.assertEqual(violations, [], f"phase2_refiner leakage violations: {violations}")

        p1 = ModelV3(num_slots=12).eval()
        p2 = RefinerCls().eval()
        d = markov_scene(500001, n_cars=3, varying_j=False)
        n = len(d[0])
        with torch.inference_mode():
            out = run_pipe(p1, p2, d[0], d[1], d[6], MARKOV_EVAL_MOTION, n_passes=3)
        for k in ("pred", "logits", "pass_preds", "pass_logits"):
            self.assertIn(k, out)
        pred = np.asarray(out["pred"], dtype=int)
        self.assertEqual(pred.shape, (n,))
        self.assertTrue(((pred >= -1) & (pred <= 11)).all())
        self.assertEqual(tuple(out["logits"].shape), (n, 13))
        self.assertTrue(torch.isfinite(out["logits"]).all().item())
        self.assertGreaterEqual(len(out["pass_preds"]), 3)
        self.assertGreaterEqual(len(out["pass_logits"]), 3)
        np.testing.assert_array_equal(out["pass_preds"][-1], pred)
        self.assertLess(float((out["pass_logits"][-1] - out["logits"]).abs().max().item()), 1e-6)

    @e2e_test("F7", tier=1, est_seconds=2.5)
    def test_t1_f7_02_end_to_end_row_sign_invariance_all_passes(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        RefinerCls = require_attr("phase2_refiner", "ClosedLoopKFRefiner", "F7")
        run_pipe = require_attr("phase2_refiner", "run_cold_start_pipeline", "F7")
        from core import pack
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        p1 = ModelV3(num_slots=12).eval()
        p2 = RefinerCls().eval()
        activate_zero_linear_layers(p1, seed=702)
        activate_zero_linear_layers(p2, seed=703)

        d = markov_scene(500003, n_cars=4, varying_j=True)
        rep_flip = flip_report_signs(d[0], seed=72)
        with torch.inference_mode():
            o1 = run_pipe(p1, p2, d[0], d[1], d[6], MARKOV_EVAL_MOTION, n_passes=3)
            o2 = run_pipe(p1, p2, rep_flip, pack(rep_flip), d[6], MARKOV_EVAL_MOTION, n_passes=3)
        for m, (l1, l2) in enumerate(zip(o1["pass_logits"], o2["pass_logits"])):
            self.assertLess(
                float((l1 - l2).abs().max().item()), 1e-4, f"Sign-flip invariance failed on pass {m}"
            )

    @e2e_test("F7", tier=1, est_seconds=2.5)
    def test_t1_f7_03_end_to_end_report_permutation_equivariance_with_ties(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        RefinerCls = require_attr("phase2_refiner", "ClosedLoopKFRefiner", "F7")
        run_pipe = require_attr("phase2_refiner", "run_cold_start_pipeline", "F7")
        from core import pack
        from maneuver import MOTION
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene
        from threeway_scene import scene as threeway_scene

        p1 = ModelV3(num_slots=12).eval()
        p2 = RefinerCls().eval()
        activate_zero_linear_layers(p1, seed=704)
        activate_zero_linear_layers(p2, seed=705)

        for data, motion in (
            (threeway_scene(500004, 0.0), MOTION),
            (markov_scene(500005, n_cars=3, varying_j=True), MARKOV_EVAL_MOTION),
        ):
            p_rep, perm, inv = permute_reports(data[0], seed=73)
            p_sig = [data[6][int(i)] for i in perm]
            inv_t = torch.as_tensor(inv, dtype=torch.long)
            with torch.inference_mode():
                o1 = run_pipe(
                    p1, p2, data[0], data[1], data[6], motion, n_passes=3, kf_kwargs={"contamination": 0.15}
                )
                o2 = run_pipe(
                    p1, p2, p_rep, pack(p_rep), p_sig, motion, n_passes=3, kf_kwargs={"contamination": 0.15}
                )
            for m, (l1, l2) in enumerate(zip(o1["pass_logits"], o2["pass_logits"])):
                self.assertLess(
                    float((l1 - l2[inv_t]).abs().max().item()),
                    1e-4,
                    f"Permutation equivariance failed on pass {m}",
                )

    @e2e_test("F7", tier=1, est_seconds=1.5)
    def test_t1_f7_04_refiner_step_slot_permutation_equivariance(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        RefinerCls = require_attr("phase2_refiner", "ClosedLoopKFRefiner", "F7")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        p1 = ModelV3(num_slots=12).eval()
        p2 = RefinerCls().eval()
        activate_zero_linear_layers(p2, seed=706)

        d = markov_scene(500006, n_cars=3, varying_j=False)
        n = len(d[0])
        with torch.inference_mode():
            out1 = unpack_v3_output(p1(d[1], return_aux=True))
            h, logits_p1, prop_edges = out1["h"], out1["logits"], out1["prop_edges"]
            probs = torch.softmax(logits_p1, dim=-1).cpu().numpy()
            ev1 = compute_ev(d[0], d[6], probs, MARKOV_EVAL_MOTION, contamination=0.15)
            mem0 = torch.zeros((n, 4), dtype=torch.float32)

            perm = np.array([5, 11, 2, 8, 0, 9, 4, 1, 10, 3, 7, 6])
            perm_t = torch.as_tensor(perm, dtype=torch.long)
            full_perm_t = torch.cat([perm_t, torch.tensor([12], dtype=torch.long)])

            ev2 = dict(ev1)
            ev2["E_pair"] = ev1["E_pair"][:, perm, :]
            ev2["E_slot"] = ev1["E_slot"][perm, :]
            ev2["E_ss"] = ev1["E_ss"][np.ix_(perm, perm)]
            for k in ("llr_s", "nis_s", "llr_f", "llr_b", "ok_s", "d2_fb"):
                if k in ev1:
                    ev2[k] = ev1[k][:, perm]

            ln1, m1 = p2.step(h, logits_p1, prop_edges, logits_p1, mem0, ev1)
            ln2, m2 = p2.step(
                h, logits_p1[:, full_perm_t], prop_edges, logits_p1[:, full_perm_t], mem0, ev2
            )
        self.assertLess(float((ln1[:, perm_t] - ln2[:, :12]).abs().max().item()), 1e-4)
        self.assertLess(float((ln1[:, -1] - ln2[:, -1]).abs().max().item()), 1e-4)
        self.assertLess(float((m1 - m2).abs().max().item()), 1e-4)

    @e2e_test("F7", tier=1, est_seconds=1.5)
    def test_t1_f7_05_empty_slot_birth_capability_and_gradient_flow(self) -> None:
        bootstrap_runtime()
        import torch
        import torch.nn.functional as F

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        RefinerCls = require_attr("phase2_refiner", "ClosedLoopKFRefiner", "F7")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        p1 = ModelV3(num_slots=12).eval()
        p2 = RefinerCls()
        activate_zero_linear_layers(p2, seed=707)

        d = markov_scene(500075, n_cars=3, varying_j=False)
        n = len(d[0])
        src = np.asarray(d[4], dtype=int)
        with torch.inference_mode():
            out1 = unpack_v3_output(p1(d[1], return_aux=True))
            h_base, prop_edges = out1["h"].clone(), out1["prop_edges"]

        # Only slots 0 and 1 active; car 2 reports (~30) forced into clutter
        logits_p1 = torch.full((n, 13), -6.0)
        for i, s in enumerate(src):
            if s in (0, 1):
                logits_p1[i, s] = 4.0
            else:
                logits_p1[i, 12] = 4.0
        probs = torch.softmax(logits_p1, dim=-1).numpy()
        ev = compute_ev(d[0], d[6], probs, MARKOV_EVAL_MOTION, contamination=0.15)
        unassigned = np.where(src == 2)[0]
        self.assertGreater(len(unassigned), 5)

        mem0 = torch.zeros((n, 4))
        p2.eval()
        with torch.inference_mode():
            ln_a, _ = p2.step(h_base, logits_p1, prop_edges, logits_p1, mem0, ev)
            h_pert = h_base.clone()
            h_pert[unassigned] += 2.0
            ln_b, _ = p2.step(h_pert, logits_p1, prop_edges, logits_p1, mem0, ev)
        self.assertGreater(
            float((ln_a[:, 2:12] - ln_b[:, 2:12]).abs().max().item()),
            1e-4,
            "Vacant-slot birth pooling must respond to unexplained report embeddings",
        )

        # 1 optimizer step assigning car 2 to vacant slot 2 increases logits_next[unassigned, 2]
        p2.train()
        opt = torch.optim.Adam(p2.parameters(), lr=1e-2)
        target = torch.where(
            torch.as_tensor(src) == 2,
            torch.tensor(2, dtype=torch.long),
            torch.where(torch.as_tensor(src) >= 0, torch.as_tensor(src, dtype=torch.long), torch.tensor(12)),
        )
        ln_before, _ = p2.step(h_base, logits_p1, prop_edges, logits_p1, mem0, ev)
        before_mean = float(ln_before[unassigned, 2].mean().item())
        loss = F.cross_entropy(ln_before, target)
        opt.zero_grad()
        loss.backward()
        has_grad = any(
            p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max()) > 0
            for p in p2.parameters()
        )
        self.assertTrue(has_grad, "Empty-slot birth loss produced zero gradients")
        opt.step()
        with torch.inference_mode():
            ln_after, _ = p2.step(h_base, logits_p1, prop_edges, logits_p1, mem0, ev)
        self.assertGreater(float(ln_after[unassigned, 2].mean().item()), before_mean)

    @e2e_test("F7", tier=1, est_seconds=1.5)
    def test_t1_f7_06_multipass_determinism_and_zero_init_stability(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        RefinerCls = require_attr("phase2_refiner", "ClosedLoopKFRefiner", "F7")
        run_pipe = require_attr("phase2_refiner", "run_cold_start_pipeline", "F7")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        p1 = ModelV3(num_slots=12).eval()
        p2_act = RefinerCls().eval()
        activate_zero_linear_layers(p2_act, seed=708)

        d = markov_scene(500001, n_cars=2)
        with torch.inference_mode():
            o1 = run_pipe(p1, p2_act, d[0], d[1], d[6], MARKOV_EVAL_MOTION, n_passes=3)
            torch.manual_seed(77777)
            o2 = run_pipe(p1, p2_act, d[0], d[1], d[6], MARKOV_EVAL_MOTION, n_passes=3)
        np.testing.assert_array_equal(o1["pred"], o2["pred"])
        for l1, l2 in zip(o1["pass_logits"], o2["pass_logits"]):
            self.assertLess(float((l1 - l2).abs().max().item()), 1e-6)

        # Fresh unperturbed Refiner should remain bounded and stable (no explosion)
        p2_fresh = RefinerCls().eval()
        with torch.inference_mode():
            l_p1 = unpack_v3_output(p1(d[1], return_aux=True))["logits"]
            o_fresh = run_pipe(p1, p2_fresh, d[0], d[1], d[6], MARKOV_EVAL_MOTION, n_passes=3)
        self.assertTrue(torch.isfinite(o_fresh["logits"]).all().item())
        self.assertLess(float((o_fresh["logits"] - l_p1).abs().max().item()), 5.0)

    @e2e_test("F7", tier=1, est_seconds=1.2)
    def test_t1_f7_07_refiner_sensitivity_to_kf_evidence(self) -> None:
        bootstrap_runtime()
        import torch

        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        RefinerCls = require_attr("phase2_refiner", "ClosedLoopKFRefiner", "F7")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        p1 = ModelV3(num_slots=12).eval()
        p2 = RefinerCls().eval()
        activate_zero_linear_layers(p2, seed=709)

        d = markov_scene(500002, n_cars=3)
        n = len(d[0])
        with torch.inference_mode():
            out1 = unpack_v3_output(p1(d[1], return_aux=True))
            h, logits_p1, prop_edges = out1["h"], out1["logits"], out1["prop_edges"]
            probs = torch.softmax(logits_p1, dim=-1).numpy()
            ev_a = compute_ev(d[0], d[6], probs, MARKOV_EVAL_MOTION, contamination=0.15)
            ev_b = dict(ev_a)
            ev_b["E_pair"] = ev_a["E_pair"] + 2.5
            ev_b["E_slot"] = ev_a["E_slot"] + 1.5
            ev_b["E_ss"] = ev_a["E_ss"] + 1.5
            mem0 = torch.zeros((n, 4))
            ln_a, _ = p2.step(h, logits_p1, prop_edges, logits_p1, mem0, ev_a)
            ln_b, _ = p2.step(h, logits_p1, prop_edges, logits_p1, mem0, ev_b)
        self.assertGreater(
            float((ln_a - ln_b).abs().max().item()),
            1e-3,
            "ClosedLoopKFRefiner ignored kf_evidence perturbation",
        )


# ===========================================================================
# Feature F8: Phase 2 Multi-Pass Training & Target Attainment (6 tests)
# ===========================================================================
class TestTier1F8TrainEvalPhase2(unittest.TestCase):
    @e2e_test("F8", tier=1, est_seconds=0.2)
    def test_t1_f8_01_disjoint_phase2_roots_and_real_phase1_inputs(self) -> None:
        train_p = require_file(COLD_START_DIR / "train_phase2.py", "F8")
        require_file(COLD_START_DIR / "eval_phase2.py", "F8")
        violations = scan_source_compliance(train_p, "PHASE2_TRAINER_NO_P1_TRAIN_ROOTS")
        self.assertEqual(violations, [], f"train_phase2.py root/leakage violations: {violations}")
        src = train_p.read_text(encoding="utf-8")
        self.assertTrue(
            "TRAIN_PHASE2_ROOT" in src or "110001" in src,
            "train_phase2.py must train on TRAIN_PHASE2_ROOT (110001)",
        )
        self.assertTrue(
            "DEV_PHASE2_ROOT" in src or "110002" in src,
            "train_phase2.py must evaluate dev on DEV_PHASE2_ROOT (110002)",
        )

    @e2e_test("F8", tier=1, est_seconds=18.0)
    def test_t1_f8_02_smoke_multipass_train_and_atomic_checkpoints(self) -> None:
        bootstrap_runtime()
        import torch

        train_p = require_file(COLD_START_DIR / "train_phase2.py", "F8")
        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        RefinerCls = require_attr("phase2_refiner", "ClosedLoopKFRefiner", "F7")
        compute_ev = require_attr("robust_kf_evidence", "compute_robust_kf_evidence", "F6")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        out_flag = discover_cli_flag(train_p, ["--out", "--out-dir", "--output", "--run-dir"])
        p1_flag = discover_cli_flag(train_p, ["--phase1-ckpt", "--p1-ckpt", "--phase1"])
        steps_flag = discover_cli_flag(train_p, ["--steps", "--max-steps", "--total-steps"])
        eval_flag = discover_cli_flag(train_p, ["--eval-every", "--val-every"])
        passes_flag = discover_cli_flag(train_p, ["--n-passes", "--passes"])
        accum_flag = discover_cli_flag(train_p, ["--accum", "--grad-accum", "--batch-size"])
        dev_flag = discover_cli_flag(train_p, ["--dev-count", "--eval-count", "--n-dev"])
        self.assertIsNotNone(out_flag)
        self.assertIsNotNone(steps_flag)

        with tempfile.TemporaryDirectory() as tmp:
            p1_ckpt = Path(tmp) / "p1_tmp.pt"
            m1 = ModelV3(num_slots=12).eval()
            torch.save(
                {"arch": "v3", "config": getattr(m1, "config", {"num_slots": 12}), "model": m1.state_dict(), "step": 1, "scenes": 4},
                p1_ckpt,
            )
            out_dir = Path(tmp) / "p2_run"
            cmd = [str(VENV_PYTHON), str(train_p), out_flag, str(out_dir), steps_flag, "1"]
            if p1_flag:
                cmd += [p1_flag, str(p1_ckpt)]
            if eval_flag:
                cmd += [eval_flag, "1"]
            if passes_flag:
                cmd += [passes_flag, "2"]
            if accum_flag:
                cmd += [accum_flag, "1"]
            if dev_flag:
                cmd += [dev_flag, "7"]

            proc = subprocess.run(
                cmd, cwd=str(REPO_ROOT), env=clean_subprocess_env(), capture_output=True, text=True, timeout=240
            )
            self.assertEqual(proc.returncode, 0, f"train_phase2 smoke failed:\n{proc.stderr}\n{proc.stdout}")
            self.assertEqual(list(out_dir.glob("*.tmp")), [])
            ck_r = require_checkpoint(out_dir / "resume.pt", "F8")
            ck_b = require_checkpoint(out_dir / "best.pt", "F8")
            self.assertEqual(int(ck_r["step"]), 1)
            self.assertIn("opt", ck_r)

            cfg = ck_b.get("config", {})
            sig = inspect.signature(RefinerCls.__init__)
            kw = {k: v for k, v in cfg.items() if k in sig.parameters} if isinstance(cfg, dict) else {}
            r1 = RefinerCls(**kw)
            r1.load_state_dict(ck_b.get("model", ck_b.get("state_dict")))
            r1.eval()
            r2 = RefinerCls(**kw)
            r2.load_state_dict(ck_b.get("model", ck_b.get("state_dict")))
            r2.eval()
            d = markov_scene(500001, n_cars=2)
            with torch.inference_mode():
                o = unpack_v3_output(m1(d[1], return_aux=True))
                ev = compute_ev(d[0], d[6], torch.softmax(o["logits"], dim=-1).numpy(), MARKOV_EVAL_MOTION)
                mem = torch.zeros((len(d[0]), 4))
                a, _ = r1.step(o["h"], o["logits"], o["prop_edges"], o["logits"], mem, ev)
                b, _ = r2.step(o["h"], o["logits"], o["prop_edges"], o["logits"], mem, ev)
            self.assertLess(float((a - b).abs().max().item()), 1e-6)

    @e2e_test("F8", tier=1, est_seconds=22.0)
    def test_t1_f8_03_resumability_and_zero_scene_overlap(self) -> None:
        bootstrap_runtime()
        import torch

        train_p = require_file(COLD_START_DIR / "train_phase2.py", "F8")
        roots = require_module("roots", "F1")
        ModelV3 = require_attr("model_v3", "TraceSlotAssociatorV3", "F4")
        sample_fn = require_attr(roots, "sample_training_scene", "F1")
        from sensor_scene import draw

        # 1. Verify 200 Phase 2 training scenes have 0 overlap with P1 train, dev, and test
        regimes = discover_training_regimes(roots, 110001)
        p2_seeds = set()
        for step in range(1, 51):
            for accum in range(4):
                idx = (step - 1) * 4 + accum
                _tag, reg_arg, max_cars = regimes[idx % 4]
                seed, _, _ = sample_fn(110001, step, accum, reg_arg, idx % (max_cars + 1))
                p2_seeds.add(int(seed))
        self.assertEqual(len(p2_seeds), 200)
        other = set()
        for r, d, c in (
            (99001, 1, 64), (99001, 2, 64), (99001, 3, 64), (99001, 4, 64),
            (99002, 7, 28), (99002, 8, 28), (110002, 7, 24), (110002, 8, 28), (110002, 9, 28),
            (77003, 7, 48), (77004, 7, 24), (88003, 7, 48), (88004, 7, 24), (99003, 7, 56), (99004, 7, 28),
        ):
            other.update(draw(r, d, 0, c))
        self.assertTrue(p2_seeds.isdisjoint(other))

        # 2. Resume step 1 -> step 2
        out_flag = discover_cli_flag(train_p, ["--out", "--out-dir", "--output", "--run-dir"])
        p1_flag = discover_cli_flag(train_p, ["--phase1-ckpt", "--p1-ckpt", "--phase1"])
        steps_flag = discover_cli_flag(train_p, ["--steps", "--max-steps", "--total-steps"])
        eval_flag = discover_cli_flag(train_p, ["--eval-every", "--val-every"])
        passes_flag = discover_cli_flag(train_p, ["--n-passes", "--passes"])
        accum_flag = discover_cli_flag(train_p, ["--accum", "--grad-accum", "--batch-size"])
        dev_flag = discover_cli_flag(train_p, ["--dev-count", "--eval-count", "--n-dev"])

        with tempfile.TemporaryDirectory() as tmp:
            p1_ckpt = Path(tmp) / "p1.pt"
            m1 = ModelV3(num_slots=12).eval()
            torch.save(
                {"arch": "v3", "config": getattr(m1, "config", {"num_slots": 12}), "model": m1.state_dict(), "step": 1, "scenes": 4},
                p1_ckpt,
            )
            out_dir = Path(tmp) / "p2"
            base = [str(VENV_PYTHON), str(train_p), out_flag, str(out_dir)]
            if p1_flag:
                base += [p1_flag, str(p1_ckpt)]
            if eval_flag:
                base += [eval_flag, "1"]
            if passes_flag:
                base += [passes_flag, "2"]
            if accum_flag:
                base += [accum_flag, "1"]
            if dev_flag:
                base += [dev_flag, "7"]

            r1 = subprocess.run(base + [steps_flag, "1"], cwd=str(REPO_ROOT), env=clean_subprocess_env(), capture_output=True, text=True, timeout=240)
            self.assertEqual(r1.returncode, 0, r1.stderr)
            b1 = require_checkpoint(out_dir / "best.pt", "F8")
            r2 = subprocess.run(base + [steps_flag, "2"], cwd=str(REPO_ROOT), env=clean_subprocess_env(), capture_output=True, text=True, timeout=240)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            ck2 = require_checkpoint(out_dir / "resume.pt", "F8")
            b2 = require_checkpoint(out_dir / "best.pt", "F8")
            self.assertEqual(int(ck2["step"]), 2)
            self.assertGreaterEqual(float(b2["best_score"]), float(b1["best_score"]))

    @e2e_test("F8", tier=1, est_seconds=0.3)
    def test_t1_f8_04_eval_phase2_6regime_and_oscillation_audit_contract(self) -> None:
        eval_p = require_file(COLD_START_DIR / "eval_phase2.py", "F8")
        src = eval_p.read_text(encoding="utf-8")
        for root_id, const_name in (
            ("77003", "TEST_THREEWAY_FIXED_ROOT"),
            ("77004", "TEST_THREEWAY_VARYJ_ROOT"),
            ("88003", "TEST_MARKOV03_FIXED_ROOT"),
            ("88004", "TEST_MARKOV03_VARYJ_ROOT"),
            ("99003", "TEST_MARKOV06_FIXED_ROOT"),
            ("99004", "TEST_MARKOV06_VARYJ_ROOT"),
        ):
            self.assertTrue(
                root_id in src or const_name in src,
                f"eval_phase2.py missing frozen test regime {root_id}/{const_name}",
            )
        low = src.lower()
        self.assertTrue(
            "oscillat" in low or "flip" in low or "pass" in low,
            "eval_phase2.py must include multi-pass oscillation/convergence audit",
        )
        # Verify --help exits 0 cleanly
        proc = subprocess.run(
            [str(VENV_PYTHON), str(eval_p), "--help"],
            cwd=str(REPO_ROOT), env=clean_subprocess_env(), capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @e2e_test("F8", tier=1, est_seconds=4.0)
    def test_t1_f8_05_canonical_phase2_checkpoint_and_trained_invariances(self) -> None:
        bootstrap_runtime()
        import torch

        from .helpers import Tier4SessionCache

        p1, p2, _p1m, p2_ck = Tier4SessionCache.get_models()
        run_pipe = require_attr("phase2_refiner", "run_cold_start_pipeline", "F7")
        self.assertGreater(int(p2_ck.get("step", 0)), 0)
        self.assertGreater(int(p2_ck.get("scenes", 0)), 0)

        from core import pack
        from maneuver import MOTION
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene
        from threeway_scene import scene as threeway_scene

        # Sign-flip & permutation equivariance on trained weights (with ties via threeway)
        tw = threeway_scene(500004, 0.0)
        rep_flip = flip_report_signs(tw[0], seed=85)
        rep_perm, perm, inv = permute_reports(tw[0], seed=86)
        sig_perm = [tw[6][int(i)] for i in perm]
        with torch.inference_mode():
            o0 = run_pipe(p1, p2, tw[0], tw[1], tw[6], MOTION, n_passes=3)
            of = run_pipe(p1, p2, rep_flip, pack(rep_flip), tw[6], MOTION, n_passes=3)
            op = run_pipe(p1, p2, rep_perm, pack(rep_perm), sig_perm, MOTION, n_passes=3)
        self.assertLess(float((o0["logits"] - of["logits"]).abs().max().item()), 1e-4)
        self.assertLess(float((o0["logits"] - op["logits"][torch.as_tensor(inv)]).abs().max().item()), 1e-4)

        for n in range(7):
            dn = markov_scene(500080 + n, n_cars=n, varying_j=(n % 2 == 1))
            with torch.inference_mode():
                on = run_pipe(p1, p2, dn[0], dn[1], dn[6], MARKOV_EVAL_MOTION, n_passes=3)
            pred = np.asarray(on["pred"], dtype=int)
            self.assertEqual(pred.shape, (len(dn[0]),))
            self.assertTrue(((pred >= -1) & (pred <= 11)).all())

    @e2e_test("F8", tier=1, est_seconds=5.0)
    def test_t1_f8_06_trained_multipass_non_degradation_and_empty_clean(self) -> None:
        bootstrap_runtime()
        import torch

        from .helpers import Tier4SessionCache

        p1, p2, _, _ = Tier4SessionCache.get_models()
        run_pipe = require_attr("phase2_refiner", "run_cold_start_pipeline", "F7")
        from markov_scene import MARKOV_EVAL_MOTION, scene as markov_scene

        # Empty 0-car scene should stay clean
        d0 = markov_scene(500020, n_cars=0, varying_j=False)
        with torch.inference_mode():
            o0 = run_pipe(p1, p2, d0[0], d0[1], d0[6], MARKOV_EVAL_MOTION, n_passes=3)
        self.assertEqual(int((np.asarray(o0["pred"]) >= 0).sum()), 0, "Trained Phase 2 admitted FP on 0-car scene")

        # 3-car & 6-car scenes must not collapse across passes 1..6
        for n, seed in ((3, 500023), (6, 500026)):
            dn = markov_scene(seed, n_cars=n, varying_j=False)
            with torch.inference_mode():
                on = run_pipe(p1, p2, dn[0], dn[1], dn[6], MARKOV_EVAL_MOTION, n_passes=6)
            for m, pp in enumerate(on["pass_preds"]):
                arr = np.asarray(pp, dtype=int)
                uniq = set(int(s) for s in arr if s >= 0)
                self.assertGreaterEqual(
                    len(uniq),
                    max(2, n - 2),
                    f"n={n} pass {m+1} collapsed to slots {uniq}",
                )


# ===========================================================================
# Feature F9: Read-Only Protection, Anti-Cheating & Hygiene (6 tests)
# ===========================================================================
class TestTier1F9IntegrityHygiene(unittest.TestCase):
    @e2e_test("F9", tier=1, est_seconds=0.1)
    def test_t1_f9_01_baseline_pt_sha256_exact(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        actual = sha256_file(REPO_ROOT / "baseline.pt")
        self.assertEqual(actual, manifest["pinned_hashes"]["baseline.pt"])

    @e2e_test("F9", tier=1, est_seconds=0.3)
    def test_t1_f9_02_raw_operator_tree_integrity_sha256(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cnt, tree_h = compute_dir_tree_hash("raw_operator")
        self.assertEqual(cnt, 96)
        self.assertEqual(tree_h, manifest["pinned_hashes"]["raw_operator"])

    @e2e_test("F9", tier=1, est_seconds=0.1)
    def test_t1_f9_03_motion_family_tree_integrity_sha256(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        cnt, tree_h = compute_dir_tree_hash("motion_family")
        self.assertEqual(cnt, 2)
        self.assertEqual(tree_h, manifest["pinned_hashes"]["motion_family"])

    @e2e_test("F9", tier=1, est_seconds=0.1)
    def test_t1_f9_04_code_and_output_placement_hygiene(self) -> None:
        allowed = {
            ".git",
            ".gitignore",
            "ADDON_README.md",
            "README.md",
            "baseline.pt",
            "make_audit_checkpoint.py",
            "motion_family",
            "quickcheck.py",
            "raw_operator",
            "requirements.txt",
            "requirements_training.txt",
            ".venv",
            ".agents",
            "AGENTS.md",
            "cold_start",
            "runs",
            "PROJECT.md",
            "PROBLEM.md",
            "STATUS.md",
            "HANDOFF.md",
            "TEST_INFRA.md",
            "TEST_READY.md",
            "EXPERIMENTS.md",
        }
        actual = {p.name for p in REPO_ROOT.iterdir()}
        unexpected = sorted(actual - allowed)
        self.assertEqual(unexpected, [], f"Unexpected top-level repo entries: {unexpected}")

    @e2e_test("F9", tier=1, est_seconds=4.0)
    def test_t1_f9_05_existing_cold_start_legacy_tests_still_pass(self) -> None:
        for test_file in ("test_cold_start.py", "test_model_v2.py"):
            proc = subprocess.run(
                [str(VENV_PYTHON), "-m", "unittest", str(COLD_START_DIR / test_file), "-v"],
                cwd=str(REPO_ROOT),
                env=clean_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Legacy {test_file} regressed:\n{proc.stderr}\n{proc.stdout}",
            )

    @e2e_test("F9", tier=1, est_seconds=0.2)
    def test_t1_f9_06_zero_forbidden_leakage_tokens_in_new_model_modules(self) -> None:
        targets = [
            (COLD_START_DIR / "model_v3.py", "PHASE1_MODEL_FORBIDDEN", "F4"),
            (COLD_START_DIR / "robust_kf_evidence.py", "PHASE2_MODEL_FORBIDDEN", "F6"),
            (COLD_START_DIR / "phase2_refiner.py", "PHASE2_MODEL_FORBIDDEN", "F7"),
        ]
        all_violations = []
        for path, profile, feat in targets:
            require_file(path, feat)
            all_violations.extend(scan_source_compliance(path, profile))
        self.assertEqual(all_violations, [], f"Anti-cheating violations: {all_violations}")
