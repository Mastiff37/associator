"""Comprehensive unit & parity tests for Milestone M1 (F1, F2, F3):
  - cold_start/roots.py
  - cold_start/eval_harness.py
  - cold_start/plot_checkin.py

Runnable both directly (`python cold_start/test_infra_0_6.py`) and via pytest/unittest.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT), str(ROOT / "raw_operator"), str(ROOT / "cold_start")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from cold_start import eval_harness, plot_checkin, roots
from cold_start.eval_and_plot import varying_j_scene as legacy_varying_j_scene
from cold_start.markov_scene import MARKOV_EVAL_MOTION, markov_scene
from cold_start.model_v2 import TraceSlotAssociatorV2
from core import Report, pack
from maneuver import MOTION
from sensor_scene import draw
from threeway_scene import scene as threeway_scene_fn
from tracklet_rms import evaluate_paths as legacy_evaluate_paths
from tracklet_rms import oracle_paths as legacy_oracle_paths

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class TestRootsF1(unittest.TestCase):
    def test_root_registry_and_disjoint_sets(self):
        expected_roots = {
            77001, 77002, 77003, 77004,
            88001, 88002, 88003, 88004,
            99001, 99002, 99003, 99004, 99005,
            110001, 110002,
        }
        self.assertEqual(set(roots.ROOT_REGISTRY.keys()), expected_roots)
        self.assertEqual(roots.RESERVED_ROOTS, frozenset(expected_roots))
        self.assertTrue((roots.TRAIN_ROOTS | roots.LEGACY_TRAIN_ROOTS).isdisjoint(roots.EVAL_AND_PLOT_ROOTS))
        self.assertTrue(roots.FROZEN_TEST_ROOTS.isdisjoint(roots.DEV_ROOTS | roots.PLOT_ROOTS))
        self.assertTrue(roots.DEV_ROOTS.isdisjoint(roots.PLOT_ROOTS))
        roots.validate_disjoint_root_specs()

    def test_decode_draw_seed_roundtrip(self):
        for r, d, b, cnt in [
            (roots.TEST_THREEWAY_FIXED_ROOT, 7, 0, 12),
            (roots.TRAIN_PHASE1C_ROOT, 2, 12345, 8),
            (roots.DEV_PHASE2_ROOT, 9, 0, 14),
        ]:
            seeds = draw(r, d, b, cnt)
            for i, s in enumerate(seeds):
                dr, dd, db, mod4 = roots.decode_draw_seed(s)
                self.assertEqual((dr, dd, db, mod4), (r, d, b, i % 4))
                self.assertEqual(s % 4, i % 4)
        with self.assertRaises(ValueError):
            roots.decode_draw_seed(-1)
        with self.assertRaises(ValueError):
            roots.decode_draw_seed(True)

    def test_allocate_branch_root(self):
        self.assertEqual(roots.allocate_branch_root(roots.TRAIN_PHASE1C_ROOT, 1), 99011)
        self.assertEqual(roots.allocate_branch_root(roots.TRAIN_PHASE1C_ROOT, 2), 99021)
        self.assertEqual(roots.allocate_branch_root(roots.TRAIN_PHASE2_ROOT, 1), 110011)
        self.assertEqual(roots.allocate_branch_root(roots.TRAIN_PHASE2_ROOT, 2), 110021)

        with self.assertRaises(ValueError):
            roots.allocate_branch_root(roots.TEST_MARKOV06_FIXED_ROOT, 1)
        with self.assertRaises(ValueError):
            roots.allocate_branch_root(roots.DEV_MARKOV06_ROOT, 1)
        with self.assertRaises(ValueError):
            roots.allocate_branch_root(roots.PLOT_MARKOV06_ROOT, 1)
        with self.assertRaises(ValueError):
            roots.allocate_branch_root(roots.TRAIN_PHASE1C_ROOT, 0)
        with self.assertRaises(ValueError):
            roots.allocate_branch_root(roots.TRAIN_PHASE1C_ROOT, 1, used_roots=[99011])

    def test_validate_disjoint_root_specs_and_assert_disjoint_seeds(self):
        roots.validate_disjoint_root_specs([
            (99001, 1),
            (99001, 2, 0),
            (99001, 2, 1),
            (99002, 7, 0),
            (99002, 8, 0),
        ])
        with self.assertRaises(ValueError):
            roots.validate_disjoint_root_specs([(99001, 1), (99001, 1)])
        with self.assertRaises(ValueError):
            roots.validate_disjoint_root_specs([(99001, 1), (99001, 1, 0)])
        with self.assertRaises(ValueError):
            roots.validate_disjoint_root_specs([(99001, 1, 5), (99001, 1)])
        with self.assertRaises(ValueError):
            roots.validate_disjoint_root_specs([(99001, 1, 5), (99001, 1, 5)])
        with self.assertRaises(ValueError):
            roots.validate_disjoint_root_specs([(99001, 16)])

        g1 = draw(roots.TEST_THREEWAY_FIXED_ROOT, 7, 0, 8)
        g2 = draw(roots.TEST_MARKOV06_FIXED_ROOT, 7, 0, 8)
        g3 = draw(roots.DEV_MARKOV06_ROOT, 8, 0, 8)
        roots.assert_disjoint_seeds(g1, g2, g3)

        # Same exact seed overlap
        with self.assertRaises(ValueError):
            roots.assert_disjoint_seeds(g1, [g1[0]])
        # Different seeds from the same (root, domain, batch) block must be caught when check_blocks=True
        same_block = draw(roots.TEST_THREEWAY_FIXED_ROOT, 7, 0, 16)
        with self.assertRaises(ValueError):
            roots.assert_disjoint_seeds(same_block[:4], same_block[4:8], check_blocks=True)

    def test_sample_training_scene_uniqueness_and_guards(self):
        for bad_root in sorted(roots.EVAL_AND_PLOT_ROOTS):
            with self.assertRaises(ValueError):
                roots.sample_training_scene(bad_root, 0, 0, "markov_fixed", 3)

        with self.assertRaises(ValueError):
            roots.sample_training_scene(roots.TRAIN_PHASE1C_ROOT, 0, 0, "threeway_fixed", 4)
        with self.assertRaises(ValueError):
            roots.sample_training_scene(roots.TRAIN_PHASE1C_ROOT, 0, 0, "unknown_regime", 2)
        with self.assertRaises(ValueError):
            roots.sample_training_scene(roots.TRAIN_PHASE1C_ROOT, -1, 0, "markov_fixed", 2)
        with self.assertRaises(ValueError):
            roots.sample_training_scene(roots.TRAIN_PHASE1C_ROOT, 0, 32, "markov_fixed", 2)

        self.assertEqual(roots.normalize_regime("markov5_varying_j"), "markov_varyj")
        self.assertEqual(roots.normalize_regime("threeway"), "threeway_fixed")

        seen_seeds: set[int] = set()
        seen_blocks: set[tuple[int, int, int]] = set()
        batches_by_domain: dict[int, list[int]] = {}

        cases = [
            (0, 0, "threeway_fixed", 0),
            (0, 1, "threeway_fixed", 3),
            (0, 2, "threeway_varyj", 2),
            (0, 0, "markov_fixed", 0),
            (0, 1, "markov_fixed", 6),
            (1, 0, "markov_fixed", 5),
            (1, 1, "markov_varyj", 6),
            (2, 0, "markov_varyj", 4),
        ]
        for step_i, accum_i, reg, nc in cases:
            seed, data, motion = roots.sample_training_scene(
                roots.TRAIN_PHASE1C_ROOT, step_i, accum_i, reg, nc
            )
            self.assertEqual(int(data[5].shape[1]), nc)
            expected_motion = MOTION if reg.startswith("threeway") else MARKOV_EVAL_MOTION
            self.assertEqual(motion, expected_motion)
            r, d, b, _ = roots.decode_draw_seed(seed)
            self.assertEqual(r, roots.TRAIN_PHASE1C_ROOT)
            self.assertEqual(d, roots.REGIME_DOMAINS[reg])
            self.assertEqual(b, step_i * roots.DEFAULT_ACCUM_STRIDE + accum_i)
            self.assertNotIn(seed, seen_seeds)
            self.assertNotIn((r, d, b), seen_blocks)
            seen_seeds.add(seed)
            seen_blocks.add((r, d, b))
            batches_by_domain.setdefault(d, []).append(b)

        for batches in batches_by_domain.values():
            self.assertEqual(batches, sorted(batches))
            self.assertEqual(len(batches), len(set(batches)))

    def test_varying_j_scene_byte_for_byte_parity_77004(self):
        seeds = draw(roots.TEST_THREEWAY_VARYJ_ROOT, roots.EVAL_DOMAIN, 0, 8)
        for s in seeds:
            ref = legacy_varying_j_scene(s, drift_rad=0.35, sd=0.004)
            got = roots.varying_j_scene(s, drift_rad=0.35, sd=0.004)
            self.assertEqual(len(ref[0]), len(got[0]))
            for r_ref, r_got in zip(ref[0], got[0]):
                self.assertEqual(r_ref.time, r_got.time)
                np.testing.assert_array_equal(r_ref.z, r_got.z)
                np.testing.assert_array_equal(r_ref.J, r_got.J)
            for t_ref, t_got in zip(ref[1], got[1]):
                self.assertTrue(torch.equal(t_ref, t_got))
            np.testing.assert_array_equal(ref[4], got[4])
            np.testing.assert_array_equal(ref[5], got[5])

    def test_backward_compatible_and_0_6_banks(self):
        # 77003 fixed-J (sample first 8 = 2 per car count 0..3)
        b_3w = roots.build_threeway_bank(roots.TEST_THREEWAY_FIXED_ROOT, 8, varying_j=False)
        self.assertEqual([int(d[5].shape[1]) for _, d, _ in b_3w], [0, 1, 2, 3, 0, 1, 2, 3])
        for seed, d, motion in b_3w[:4]:
            self.assertEqual(motion, MOTION)
            ref = threeway_scene_fn(seed, 0.15, measurement_sd=0.004)
            np.testing.assert_array_equal(d[4], ref[4])
            np.testing.assert_array_equal(d[5], ref[5])

        # 88003 / 88004 backward compatibility (max_cars=3 -> n_cars=None -> seed % 4)
        b_m3 = roots.build_markov_bank(roots.TEST_MARKOV03_FIXED_ROOT, 8, varying_j=False, max_cars=3)
        self.assertEqual([int(d[5].shape[1]) for _, d, _ in b_m3], [0, 1, 2, 3, 0, 1, 2, 3])
        for seed, d, motion in b_m3[:4]:
            self.assertEqual(motion, MARKOV_EVAL_MOTION)
            ref = markov_scene(seed, n_cars=None, measurement_sd=0.004, varying_j=False)
            np.testing.assert_array_equal(d[4], ref[4])
            np.testing.assert_array_equal(d[5], ref[5])

        b_m3v = roots.build_markov_bank(roots.TEST_MARKOV03_VARYJ_ROOT, 4, varying_j=True, max_cars=3)
        self.assertEqual([int(d[5].shape[1]) for _, d, _ in b_m3v], [0, 1, 2, 3])
        for seed, d, _ in b_m3v:
            self.assertTrue(d[7]["varying_j"])
            ref = markov_scene(seed, n_cars=None, measurement_sd=0.004, varying_j=True)
            np.testing.assert_array_equal(d[4], ref[4])

        # Balanced 0..6 car banks on 99002 (domains 7 & 8), 99003 (56), 99004 (28)
        b_99002_fix = roots.build_markov_bank(
            roots.DEV_MARKOV06_ROOT, 14, varying_j=False, max_cars=6, domain=roots.DEV_MARKOV06_FIXED_DOMAIN
        )
        b_99002_var = roots.build_markov_bank(
            roots.DEV_MARKOV06_ROOT, 14, varying_j=True, max_cars=6, domain=roots.DEV_MARKOV06_VARYJ_DOMAIN
        )
        b_99003 = roots.build_markov_bank(roots.TEST_MARKOV06_FIXED_ROOT, 14, varying_j=False, max_cars=6)
        b_99004 = roots.build_markov_bank(roots.TEST_MARKOV06_VARYJ_ROOT, 14, varying_j=True, max_cars=6)
        for bank in (b_99002_fix, b_99002_var, b_99003, b_99004):
            counts = [int(d[5].shape[1]) for _, d, _ in bank]
            self.assertEqual(counts, [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6])

        roots.assert_disjoint_seeds(
            [s for s, _, _ in b_3w],
            [s for s, _, _ in b_m3],
            [s for s, _, _ in b_m3v],
            [s for s, _, _ in b_99002_fix],
            [s for s, _, _ in b_99002_var],
            [s for s, _, _ in b_99003],
            [s for s, _, _ in b_99004],
        )

        # Custom n_cars_cycle
        b_custom = roots.build_markov_bank(roots.PLOT_MARKOV06_ROOT, 4, max_cars=6, domain=roots.PLOT_DOMAIN, n_cars_cycle=[6, 4])
        self.assertEqual([int(d[5].shape[1]) for _, d, _ in b_custom], [6, 4, 6, 4])


class TestEvalHarnessF2(unittest.TestCase):
    def test_evaluate_paths_with_motion_exact_parity_vs_tracklet_rms(self):
        seeds = draw(roots.DEV_THREEWAY_ROOT, roots.EVAL_DOMAIN, 0, 4)  # n=0,1,2,3
        rng = np.random.default_rng(42)
        for s in seeds:
            d = threeway_scene_fn(s, 0.15, measurement_sd=0.004)
            src = np.asarray(d[4], dtype=np.int64)
            oracle = legacy_oracle_paths(d)
            oracle_h = eval_harness.oracle_paths_with_motion(d, MOTION)
            self.assertEqual(set(oracle.keys()), set(oracle_h.keys()))

            # 1) Oracle, 2) All-clutter, 3) Corrupted (10% swaps + clutter FP)
            corrupted = src.copy()
            if len(corrupted):
                flip_idx = rng.choice(len(corrupted), size=max(1, len(corrupted) // 10), replace=False)
                for idx in flip_idx:
                    if corrupted[idx] >= 0:
                        corrupted[idx] = (corrupted[idx] + 1) % max(1, int(d[5].shape[1]))
                    else:
                        corrupted[idx] = 0

            for pred in (src, np.full_like(src, -1), corrupted):
                ref = legacy_evaluate_paths(d, pred, oracle)
                got = eval_harness.evaluate_paths_with_motion(d, pred, oracle_h, MOTION)
                self.assertEqual(got, ref)
                # Also verify oracle=None auto-computation matches
                got_auto = eval_harness.evaluate_paths_with_motion(d, pred, None, MOTION)
                self.assertEqual(got_auto, ref)

        with self.assertRaises(ValueError):
            eval_harness.evaluate_paths_with_motion(d, np.zeros(len(d[0]) + 1, dtype=int), oracle_h, MOTION)

    def test_phase1b_checkpoint_exact_parity_77003_and_88003(self):
        ckpt_path = ROOT / "runs" / "cold_start_phase1b" / "best.pt"
        ref_path = ROOT / "runs" / "cold_start_phase1b" / "eval_best" / "eval_summary.json"
        self.assertTrue(ckpt_path.exists(), f"Missing checkpoint {ckpt_path}")
        self.assertTrue(ref_path.exists(), f"Missing reference summary {ref_path}")

        torch.set_num_threads(1)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = TraceSlotAssociatorV2(**ck["config"]).eval()
        model.load_state_dict(ck["model"])
        ref_all = json.loads(ref_path.read_text(encoding="utf-8"))

        checks = [
            ("threeway_fixed_j", roots.build_threeway_bank(roots.TEST_THREEWAY_FIXED_ROOT, 48, varying_j=False)),
            ("markov5_fixed_j", roots.build_markov_bank(roots.TEST_MARKOV03_FIXED_ROOT, 48, varying_j=False, max_cars=3)),
        ]
        scalar_keys = [
            "cars_covered", "cars_total", "epoch_coverage", "purity",
            "real_accuracy", "real_assigned_rate", "clutter_fp_rate",
            "clutter_admitted", "clutter_total", "empty_fp", "fragments",
            "flagged_cars", "pooled_rts_rms", "oracle_rts_rms",
            "median_car_rms", "oracle_median_rms",
        ]
        for key, bank in checks:
            ref = ref_all[key]
            got = eval_harness.evaluate_model_bank(model, bank)
            self.assertEqual(got["scenes"], len(bank))
            self.assertEqual(got["empty_clean_str"], ref["empty_clean"])
            e_c, e_t = (int(x) for x in ref["empty_clean"].split("/"))
            self.assertEqual((got["empty_clean"], got["empty_total"]), (e_c, e_t))
            for k in scalar_keys:
                if isinstance(ref[k], float):
                    self.assertAlmostEqual(got[k], ref[k], places=5, msg=f"{key}.{k}: {got[k]} vs {ref[k]}")
                else:
                    self.assertEqual(got[k], ref[k], msg=f"{key}.{k}: {got[k]} vs {ref[k]}")
            for n_str, ref_bn in ref["by_n"].items():
                got_bn = got["by_n"][n_str]
                self.assertEqual(got_bn["covered"], ref_bn["covered"])
                self.assertAlmostEqual(got_bn["purity"], ref_bn["purity"], places=5)
                self.assertEqual(got_bn["fragments"], ref_bn["fragments"])
                self.assertEqual(got_bn["flagged"], ref_bn["flagged"])
            # Strict JSON safety
            dumped = json.dumps(got, allow_nan=False)
            self.assertEqual(json.loads(dumped), got)

    def test_dynamic_by_n_0_to_6_sparse_slots_and_edge_cases(self):
        bank = roots.build_markov_bank(
            roots.DEV_MARKOV06_ROOT, 7, varying_j=False, max_cars=6, domain=roots.DEV_MARKOV06_FIXED_DOMAIN
        )
        # Sparse slot IDs in 0..11: {0, 2, 4, 6, 8, 10}
        def oracle_sparse(data, _motion):
            src = np.asarray(data[4], dtype=np.int64)
            return np.where(src >= 0, 2 * src, -1)

        res3 = eval_harness.evaluate_predictions_bank(bank, oracle_sparse)
        bank4 = eval_harness.precompute_bank_oracles(bank)
        res4 = eval_harness.evaluate_predictions_bank(bank4, oracle_sparse)
        self.assertEqual(res3, res4)

        self.assertEqual(res3["scenes"], 7)
        self.assertEqual(list(res3["by_n"].keys()), [str(i) for i in range(7)])
        self.assertEqual(res3["cars_covered"], 21)
        self.assertEqual(res3["cars_total"], 21)
        self.assertEqual(res3["car_coverage"], 1.0)
        self.assertEqual(res3["purity"], 1.0)
        self.assertEqual(res3["real_accuracy"], 1.0)
        self.assertEqual(res3["clutter_fp_rate"], 0.0)
        self.assertEqual(res3["empty_clean"], 1)
        self.assertEqual(res3["empty_total"], 1)
        self.assertEqual(res3["empty_clean_str"], "1/1")
        self.assertEqual(res3["empty_fp"], 0)
        self.assertEqual(res3["median_rms_ratio"], 1.0)
        self.assertEqual(json.loads(json.dumps(res3, allow_nan=False)), res3)

        # All-clutter predictor
        res_cl = eval_harness.evaluate_predictions_bank(
            bank4, lambda data, _motion: np.full(len(data[0]), -1, dtype=np.int64)
        )
        self.assertEqual(res_cl["cars_covered"], 0)
        self.assertEqual(res_cl["empty_clean"], 1)
        for rms_k in ("pooled_rts_rms", "oracle_rts_rms", "median_car_rms", "oracle_median_rms", "median_rms_ratio"):
            self.assertIsNone(res_cl[rms_k])
        self.assertAlmostEqual(eval_harness.dev_score(res_cl), -1.5, places=6)
        self.assertEqual(json.loads(json.dumps(res_cl, allow_nan=False)), res_cl)

        # All-empty bank (clean vs FP)
        empty_only = [bank4[0]]
        res_empty_clean = eval_harness.evaluate_predictions_bank(
            empty_only, lambda data, _motion: np.full(len(data[0]), -1, dtype=np.int64)
        )
        self.assertEqual(res_empty_clean["cars_total"], 0)
        self.assertEqual((res_empty_clean["empty_clean"], res_empty_clean["empty_total"]), (1, 1))
        self.assertEqual(res_empty_clean["empty_fp"], 0)
        self.assertIsNone(res_empty_clean["median_car_rms"])
        self.assertEqual(eval_harness.dev_score(res_empty_clean), 0.0)

        res_empty_fp = eval_harness.evaluate_predictions_bank(
            empty_only, lambda data, _motion: np.zeros(len(data[0]), dtype=np.int64)
        )
        self.assertEqual(res_empty_fp["empty_clean"], 0)
        self.assertGreater(res_empty_fp["empty_fp"], 0)
        self.assertLess(eval_harness.dev_score(res_empty_fp), eval_harness.dev_score(res_empty_clean))

        # Empty bank
        res_zero = eval_harness.evaluate_predictions_bank([], oracle_sparse)
        self.assertEqual(res_zero["scenes"], 0)
        self.assertEqual(res_zero["by_n"], {})
        self.assertIsNone(res_zero["median_rms_ratio"])
        self.assertEqual(json.loads(json.dumps(res_zero, allow_nan=False)), res_zero)

    def test_dev_score_monotonicity_and_markdown_tables(self):
        oracle_sum = {
            "scenes": 28, "cars_covered": 84, "cars_total": 84, "car_coverage": 1.0,
            "epoch_coverage": 1.0, "purity": 1.0, "real_accuracy": 1.0,
            "clutter_fp_rate": 0.0, "empty_clean": 4, "empty_total": 4,
            "fragments": 0, "flagged_cars": 0, "median_car_rms": 0.0031,
            "oracle_median_rms": 0.0031, "median_rms_ratio": 1.0, "pooled_rts_rms": 0.015,
        }
        target_sum = {
            "scenes": 28, "cars_covered": 81, "cars_total": 84, "car_coverage": 0.9643,
            "epoch_coverage": 0.96, "purity": 0.92, "real_accuracy": 0.93,
            "clutter_fp_rate": 0.05, "empty_clean": 4, "empty_total": 4,
            "fragments": 2, "flagged_cars": 2, "median_car_rms": 0.0078,
            "oracle_median_rms": 0.0031, "median_rms_ratio": 2.5, "pooled_rts_rms": 0.04,
        }
        ref_path = ROOT / "runs" / "cold_start_phase1b" / "eval_best" / "eval_summary.json"
        ref_all = json.loads(ref_path.read_text(encoding="utf-8"))
        p1b_88003 = ref_all["markov5_fixed_j"]
        p1b_77003 = ref_all["threeway_fixed_j"]
        collapse_sum = {
            "scenes": 28, "cars_covered": 0, "cars_total": 84, "car_coverage": 0.0,
            "epoch_coverage": 0.0, "purity": 0.0, "real_accuracy": 0.0,
            "clutter_fp_rate": 0.0, "empty_clean": 4, "empty_total": 4,
            "fragments": 0, "flagged_cars": 0, "median_car_rms": None,
            "oracle_median_rms": None, "median_rms_ratio": None,
        }

        s_ora = eval_harness.dev_score(oracle_sum)
        s_tgt = eval_harness.dev_score(target_sum)
        s_88003 = eval_harness.dev_score(p1b_88003)
        s_77003 = eval_harness.dev_score(p1b_77003)
        s_col = eval_harness.dev_score(collapse_sum)

        self.assertAlmostEqual(s_ora, 7.5, places=6)
        self.assertAlmostEqual(s_col, -1.5, places=6)
        self.assertGreater(s_ora, s_tgt)
        self.assertGreater(s_tgt, s_88003)
        self.assertGreater(s_88003, s_77003)
        self.assertGreater(s_77003, s_col)

        # Empty-scene failure strictly lowers dev_score
        target_bad_empty = dict(target_sum, empty_clean=2)
        self.assertLess(eval_harness.dev_score(target_bad_empty), s_tgt)

        # Bank-size invariance: doubling all raw counts leaves dev_score unchanged
        target_2x = dict(
            target_sum,
            scenes=56,
            cars_covered=162,
            cars_total=168,
            empty_clean=8,
            empty_total=8,
            fragments=4,
            flagged_cars=4,
        )
        self.assertAlmostEqual(eval_harness.dev_score(target_2x), s_tgt, places=6)

        # Markdown formatters (new + legacy dicts)
        tbl = eval_harness.format_metrics_markdown_table(
            [("Oracle", oracle_sum), ("P1B 77003 (legacy)", p1b_77003), ("Collapse", collapse_sum)],
            include_dev_score=True,
        )
        self.assertIn("| Regime |", tbl)
        self.assertIn("Dev Score", tbl)
        self.assertIn("10/12", tbl)
        self.assertIn("—", tbl)

        tbl_dict = eval_harness.format_metrics_markdown_table({"Oracle": oracle_sum})
        self.assertNotIn("Dev Score", tbl_dict)

        by_n_tbl = eval_harness.format_by_n_markdown_table(p1b_88003)
        self.assertIn("| n_cars |", by_n_tbl)
        self.assertIn("30/36", by_n_tbl)


class TestPlotCheckinF3(unittest.TestCase):
    def test_colors_12_palette(self):
        self.assertEqual(len(plot_checkin.COLORS_12), 12)
        self.assertEqual(len(set(plot_checkin.COLORS_12)), 12)
        hex_re = re.compile(r"^#[0-9a-fA-F]{6}$")
        for c in plot_checkin.COLORS_12:
            self.assertRegex(c, hex_re)
        reserved = {plot_checkin.GRAY.lower(), plot_checkin.CLUTTER_PURPLE.lower(), plot_checkin.RTS_BLACK.lower()}
        for c in plot_checkin.COLORS_12:
            self.assertNotIn(c.lower(), reserved)

    def _assert_valid_png(self, p: Path):
        self.assertTrue(p.exists(), f"Missing PNG {p}")
        data = p.read_bytes()
        self.assertGreater(len(data), 5000, f"PNG too small: {len(data)} bytes")
        self.assertTrue(data.startswith(PNG_MAGIC), f"Invalid PNG header for {p}")

    def test_plot_empty_6car_and_multirow_and_artifact(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1) 0-car clean empty scene
            _, d0, m0 = roots.build_markov_bank(
                roots.PLOT_MARKOV06_ROOT, 1, varying_j=False, max_cars=6, domain=roots.PLOT_DOMAIN, n_cars_cycle=[0]
            )[0]
            pred_clean = np.full(len(d0[0]), -1, dtype=int)
            mp0, tp0 = plot_checkin.plot_scene_checkin(d0, pred_clean, m0, tmp / "empty_clean", "Empty Clean")
            self._assert_valid_png(mp0)
            self._assert_valid_png(tp0)

            # 2) 0-car scene with clutter FP in slots 0 and 11
            pred_fp = np.full(len(d0[0]), -1, dtype=int)
            if len(pred_fp) >= 4:
                pred_fp[0] = 0
                pred_fp[1] = 0
                pred_fp[2] = 11
                pred_fp[3] = 11
            mp0f, tp0f = plot_checkin.plot_scene_checkin(d0, pred_fp, m0, tmp / "empty_fp", "Empty FP")
            self._assert_valid_png(mp0f)
            self._assert_valid_png(tp0f)

            # 3) 6-car fixed-J (2-col, slots 0..11, wrong-car & FP)
            _, d6_fix, m6 = roots.build_markov_bank(
                roots.PLOT_MARKOV06_ROOT, 1, varying_j=False, max_cars=6, domain=roots.PLOT_DOMAIN, n_cars_cycle=[6]
            )[0]
            src6 = np.asarray(d6_fix[4], dtype=int)
            pred6 = np.where(src6 >= 0, (src6 + 6) % 12, -1)
            real_idx = np.flatnonzero(src6 >= 0)
            cl_idx = np.flatnonzero(src6 < 0)
            if len(real_idx) >= 5:
                pred6[real_idx[:5]] = (pred6[real_idx[:5]] + 1) % 12
            if len(cl_idx) >= 3:
                pred6[cl_idx[:3]] = 11
            mp6, tp6 = plot_checkin.plot_scene_checkin(d6_fix, pred6, m6, tmp / "mk6_fix", "Markov 6-Car Fixed-J")
            self._assert_valid_png(mp6)
            self._assert_valid_png(tp6)

            # 4) 6-car varying-J (3-col with pred_phase1)
            _, d6_var, m6v = roots.build_markov_bank(
                roots.PLOT_MARKOV06_ROOT, 1, varying_j=True, max_cars=6, domain=roots.PLOT_DOMAIN, n_cars_cycle=[6]
            )[0]
            src6v = np.asarray(d6_var[4], dtype=int)
            pred6v_p1 = np.where(src6v >= 0, src6v * 2, -1)
            pred6v_p2 = np.where(src6v >= 0, src6v * 2, -1)
            cl_v = np.flatnonzero(src6v < 0)
            if len(cl_v) >= 4:
                pred6v_p1[cl_v[:4]] = 9
            mp6v, tp6v = plot_checkin.plot_scene_checkin(
                d6_var, pred6v_p2, m6v, tmp / "mk6_var", "Markov 6-Car Vary-J", pred_phase1=pred6v_p1
            )
            self._assert_valid_png(mp6v)
            self._assert_valid_png(tp6v)

            # 5) Multi-row report edge case (r.z shape (2,), r.J shape (2, 4))
            rng = np.random.default_rng(7)
            reports_mr = []
            sigmas_mr = []
            for r, s in zip(d6_fix[0][:24], d6_fix[6][:24]):
                z2 = np.array([float(r.z[0]), float(r.z[0]) + 0.01], dtype=float)
                j2 = np.vstack([r.J, r.J * 0.5])
                reports_mr.append(Report(r.time, z2, j2))
                sigmas_mr.append(np.full(2, float(s[0]), dtype=float))
            info_mr = dict(d6_fix[7], view=np.asarray(d6_fix[7]["view"])[:24])
            data_mr = (
                reports_mr,
                pack(reports_mr),
                d6_fix[2][:24],
                d6_fix[3][:24],
                d6_fix[4][:24],
                d6_fix[5],
                sigmas_mr,
                info_mr,
            )
            pred_mr = np.asarray(d6_fix[4][:24], dtype=int)
            mp_mr, tp_mr = plot_checkin.plot_scene_checkin(data_mr, pred_mr, m6, tmp / "multirow", "Multi-Row")
            self._assert_valid_png(mp_mr)
            self._assert_valid_png(tp_mr)

            # Validation guards
            with self.assertRaises(ValueError):
                plot_checkin.plot_scene_checkin(d0, np.zeros(len(d0[0]) + 1, dtype=int), m0, tmp / "bad")
            with self.assertRaises(ValueError):
                plot_checkin.plot_scene_checkin(
                    d0, pred_clean, m0, tmp / "bad2", pred_phase1=np.zeros(len(d0[0]) + 1, dtype=int)
                )

            # 6) Atomic write_checkin_artifact check
            art_path = tmp / "checkin_report.md"
            written = plot_checkin.write_checkin_artifact(
                art_path,
                "Milestone M1 Check-In",
                "Summary table body.",
                [mp6, ("6-Car Vary-J Tracks", tp6v)],
            )
            self.assertEqual(written, art_path)
            self.assertTrue(art_path.exists())
            self.assertFalse(art_path.with_name(art_path.name + ".tmp").exists())
            text = art_path.read_text(encoding="utf-8")
            self.assertIn("# Milestone M1 Check-In", text)
            self.assertIn("Summary table body.", text)
            self.assertIn(f"![Mk6 Fix Measurements]({mp6.resolve()})", text)
            self.assertIn(f"![6-Car Vary-J Tracks]({tp6v.resolve()})", text)


if __name__ == "__main__":
    unittest.main()
