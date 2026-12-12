# E2E Test Infrastructure (`TEST_INFRA.md`)

**Owner:** E2E Testing Track (`e2e_orch`)
**Target System:** Cold-Start Fully ML Multi-Sensor Vehicle Measurement Association (0–6 Cars + Phase 2 Robust Bidirectional KF/RTS Refinement)
**Specification Sources:** `.agents/teamwork/ORIGINAL_REQUEST.md` and `PROJECT.md` (`F1`–`F9` & `§ Interface Contracts`)

---

## 1. Test Philosophy & Opaque-Box Contract

1. **Requirement-Driven & Strictly Opaque-Box:** Every test under `cold_start/e2e_tests/` is derived exclusively from `ORIGINAL_REQUEST.md` and the public interface contracts in `PROJECT.md`. Tests interact ONLY through public module imports, documented function/method signatures, CLI entrypoints, saved checkpoints, and filesystem artifacts (`EXPERIMENTS.md`, brain check-in PNGs & markdown reports). Zero coupling to private helpers or internal layer names.
2. **Progressive Fail-Loud Testability (Zero Silent Skips, Zero Mocked Passes):**
   - Because Milestones M1–M4 are implemented progressively, `tier1_features.py`–`tier4_acceptance.py` perform **zero top-level imports** of unbuilt system-under-test (SUT) modules.
   - Instead, each test lazily resolves required modules, attributes, files, and checkpoints inside the test body via `helpers.require_module`, `require_attr`, `require_file`, and `require_checkpoint`.
   - When a target module or checkpoint does not yet exist, the test **FAILS cleanly with an explicit `AssertionError`** (e.g., `[F4 NOT IMPLEMENTED] Missing module 'model_v3'`). It NEVER skips (`unittest.SkipTest` is forbidden and treated as exit-code `1` by `run_e2e.py`), NEVER mocks away missing product code as passing, and NEVER crashes test collection.
3. **Zero Pre-Saved Prediction Shortcuts:** Tier 4 acceptance scenarios execute **100% live inference** from `runs/cold_start_phase1c/best.pt` and `runs/cold_start_phase2/best.pt` through `run_cold_start_pipeline` and evaluate strictly via the unmodified `raw_operator/tracklet_rms.py` / `eval_harness.py` RTS harness. Pre-saved `eval_summary.json` files are NEVER read as substitutes for live evaluation.
4. **Zero-Init Residual Blind-Spot Protection:** Untrained residual neural layers (e.g., propagation/keep-edit heads in `TraceSlotAssociatorV3` and `ClosedLoopKFRefiner`) are often zero-initialized, which can mask invariance/equivariance bugs on fresh models. Invariance tests use `helpers.activate_zero_linear_layers(module, seed=123)` (perturbing only zero-initialized `nn.Linear` layers, which are shared across reports/slots) on fresh models AND separately verify invariances on trained checkpoints (`best.pt`).
5. **Read-Only Protection & Hygiene:** The test suite NEVER modifies `raw_operator/`, `baseline.pt`, `motion_family/`, or M1–M4 implementation files, and writes any temporary test files strictly inside `tempfile.TemporaryDirectory()`.

---

## 2. Directory Layout & Unit-Test Discovery Isolation

```text
cold_start/e2e_tests/
├── __init__.py               # FEATURES ("F1".."F9"), TIERS (1..4), @e2e_test(...) decorator
├── protected_manifest.json   # Immutable SHA-256 manifest of all 99 read-only baseline files
├── helpers.py                # Lazy fail-loud importers, AST anti-cheat scanner, symmetry & PNG/MD validators, Tier4SessionCache
├── tier1_features.py         # Tier 1: Feature Coverage (>=5 tests per feature F1–F9; 57 tests)
├── tier2_boundaries.py       # Tier 2: Boundary & Corner Cases (>=5 tests per feature F1–F9; 54 tests)
├── tier3_combinations.py     # Tier 3: Cross-Feature Combinations (15 composition tests C01–C15)
├── tier4_acceptance.py       # Tier 4: Full Campaign Acceptance Scenarios (8 scenarios S1–S8)
└── run_e2e.py                # CLI runner (--tier, --all, --feature, --scenario, --json-out, --merge-json)
```

### Unittest Isolation & Runtime Conventions
- **Zero interference with unit-test discovery:** Because `cold_start/e2e_tests/` contains **zero** `test_*.py` files, `.venv/bin/python -m unittest discover -s cold_start -p 'test_*.py'` discovers ONLY fast unit tests and never triggers unbuilt Tier 1–4 E2E tests.
- **Interpreter & Environment:** Always run with `/home/antigravity/vehicle_association_minimal/.venv/bin/python` (stdlib `unittest` + `PIL`; `pytest` is not installed) and `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg`.
- **`sys.path` Bootstrap:** `helpers.bootstrap_runtime()` idempotently prepends `raw_operator/` and `cold_start/` to `sys.path`, sets `MPLBACKEND=Agg`, and calls `torch.set_num_threads(1)`.

---

## 3. Protected Read-Only Manifest (`protected_manifest.json`)

The workspace `/home/antigravity/vehicle_association_minimal` is **not a git repository**. Therefore, read-only integrity cannot rely on `git status` or `git diff`. Instead, `protected_manifest.json` pins exact per-file SHA-256 digests and file counts for all **99 protected read-only files** (excluding `__pycache__` and `*.pyc` so normal Python imports never trigger false failures):

| Protected Path | Non-Cache Files | Pinned Canonical Tree / File SHA-256 |
|---|---:|---|
| `baseline.pt` | 1 | `fcc0e53d855dbb76d7280c431d572427439ad4dedf30e0fbb68ec23ae11cf4ed` |
| `raw_operator/` | 96 | `8d62d2ed5cad79688707c1a772e827350ccfb2cd03ef0b69570792b4648db631` |
| `motion_family/` | 2 | `f3c400d3e540c981e58523c749c3454a3746bdb245e807a36bdb4f5635b9048c` |
| **All 99 Protected Files Combined** | **99** | `0f6ed37b1ee5d48b4f4e0bd6f781bc0ef7faf92945f97be4c313ad913189eca6` |

`helpers.verify_protected_files_intact()` verifies zero missing files, zero unexpected additions, and exact SHA-256 match on all 99 files.

---

## 4. Feature Inventory Coverage Matrix (`F1`–`F9` × Tiers 1–4)

| Feature | Description | Target Milestone | Tier 1 (Feature) | Tier 2 (Boundary) | Tier 3 (Combinations) | Tier 4 (Acceptance) |
|---|---|---:|---:|---:|---|---|
| **F1** | Disjoint Root Registry & 0–6 Car Scene/Bank Builders (`roots.py`) | M1 | 6 | 6 | C01, C02, C03, C12 | S1, S2, S3, S4, S8 |
| **F2** | Generalized 0–6 Car RTS Evaluation Harness (`eval_harness.py`) | M1 | 6 | 7 | C01, C02, C08, C13, C14 | S1, S2, S3, S4, S5, S6 |
| **F3** | 12-Color Visual Check-In Plotter & Append-Only `EXPERIMENTS.md` (`plot_checkin.py`) | M1 | 6 | 6 | C02, C13, C15 | S7 |
| **F4** | Phase 1C/V3 Pure-ML Cold-Start Model (`model_v3.py`, `num_slots=12`) | M2 | 7 | 7 | C03, C04, C05, C06, C07, C14 | S1, S2, S3, S4, S5, S8 |
| **F5** | Phase 1C/V3 Resumable 0–6 Training, Held-Out Eval & Milestone 1 (`train_v3.py`, `eval_v3.py`) | M2 | 6 | 5 | C08, C09, C10, C11, C12, C15 | S5, S7, S8 |
| **F6** | Fast Analytical Vectorized Robust Bidirectional KF + LOO-RTS (`robust_kf_evidence.py`) | M3 | 7 | 7 | C04, C05, C06, C07, C09, C14 | S1, S2, S3, S4, S6, S8 |
| **F7** | Phase 2 Closed-Loop "Try-and-Check" Refiner & Pipeline (`phase2_refiner.py`) | M4 | 7 | 6 | C05, C06, C07, C10, C14 | S1, S2, S3, S4, S5, S6, S8 |
| **F8** | Phase 2 Multi-Pass Training on Real P1 Outputs & Target Attainment (`train_phase2.py`, `eval_phase2.py`) | M4 | 6 | 5 | C10, C11, C12, C13, C15 | S1, S2, S3, S4, S5, S6, S7, S8 |
| **F9** | Read-Only Protection, Anti-Cheating & Hygiene Guardrails | M5 | 6 | 5 | C07, C15 | S8 |
| **TOTAL** | **All 9 Features (`F1`–`F9`)** | **M1–M5** | **57** | **54** | **15 (`C01`–`C15`)** | **8 (`S1`–`S8`)** |

**Grand Total:** **134 opaque-box E2E tests** (`>= 5` Tier 1 and `>= 5` Tier 2 tests for every single feature `F1`–`F9`, 15 Tier 3 cross-feature compositions, and 8 Tier 4 end-to-end acceptance scenarios).

---

## 5. Tier 1 & Tier 2 Test Summary

### Tier 1 — Feature Coverage (`cold_start/e2e_tests/tier1_features.py`, 57 tests)
- **F1 (6):** Exact 13 root constants & pairwise distinctness; zero-overlap disjoint seed map across all 22 allocations; balanced 0–6 `markov5` fixed-$J$ bank contract; `markov5` varying-$J$ unit-norm rotating-$J$ contract; `threeway` fixed & varying-$J$ banks; monotonic unique `sample_training_scene` across all 4 regimes.
- **F2 (6):** Exact parity with `raw_operator/tracklet_rms.py`; oracle prediction 0–6 perfect metrics (`purity=1.0`, `car_coverage=1.0`, `median_rms_ratio=1.0`); full schema + dynamic `by_n` (`0..6`) + strict JSON serializability; legacy `runs/cold_start_phase1b/best.pt` reproduction parity against `eval_summary.json`; `dev_score` penalty monotonicity; 12-slot relabeling invariance.
- **F3 (6):** `COLORS_12` 12 distinct valid `#RRGGBB` hex colors; 6-car `markov5` `plot_scene_checkin` valid non-blank PNGs (zero 3-color `IndexError`); 3-car `threeway` valid PNGs; 3-column Phase 1 vs Phase 2 comparison (`pred_phase1`); `write_checkin_artifact` markdown + image embed contract; `EXPERIMENTS.md` existence & structured table check.
- **F4 (7):** Pure `(t,z,J,valid)` input signature + AST anti-cheat check + `num_slots=12` default; `return_aux=True` contract (`logits`, `iter_logits`, `h`, sparse windowed `prop_edges`, `real_logits`, affinities); row sign-flip invariance `(z,J) -> (-z,-J)`; report permutation equivariance (including 0.25 s ties); `eval()` determinism + `train()` stochasticity + `K=12` slot permutation equivariance; multi-row ragged sign & row-order invariance; `load_phase1_checkpoint` compatibility with both V3 and legacy Phase 1B V2.
- **F5 (6):** Disjoint roots & zero held-out test roots in `train_v3.py`, 6-regime coverage in `eval_v3.py`; zero scene repetition across 400 samples + 0–6 & 4-regime coverage; atomic checkpoint (`resume.pt`/`best.pt`/`history.jsonl`) smoke training & reload parity; resumable step monotonicity & append-only history; canonical `runs/cold_start_phase1c/best.pt` contract & trained-weight invariances; trained 12-slot utilization (no dead-slot collapse).
- **F6 (7):** Analytical `singer_fq_batch` exact parity (`< 1e-10`) vs `VehicleMotion.transition` + symmetry & PSD across `dt ∈ [0, 50]`; `compute_robust_kf_evidence` output contract & AST/signature zero-leakage audit; **4-part mathematical zero-self-leakage proof** (`probs[i]` weight/reassignment invariance, exact quadratic NIS second-difference ratio `25.0`, exact `S_quad == S_llr` cross-identity catching both linear self-leakage and hidden `clutter_shift`, and `z_i + 10.0` outlier drop + sibling isolation); equal-time tie permutation equivariance under `contamination > 0` across all later timestamps; row sign-flip invariance & `K=12` slot permutation equivariance; poisoned swapped-segment robustness (`contamination=0.15` beats `0.0`) & unrobust reference parity vs `fit_evidence.predictive_llr`; `< 250 ms/pass` 1-vCPU timing budget on 6-car `markov5`.
- **F7 (7):** `ClosedLoopKFRefiner.step` & `run_cold_start_pipeline` API contract + zero-leakage AST/signature audit; end-to-end multi-pass row sign-flip invariance; end-to-end multi-pass report permutation equivariance with equal-time ties; `K=12` slot permutation equivariance on `step`; empty-slot birth capability & gradient flow; multi-pass `eval()` determinism & zero-init residual stability; active sensitivity to `kf_evidence`.
- **F8 (6):** Disjoint Phase 2 roots (`110001`/`110002`, zero Phase 1 train or test roots) & real Phase 1 input audit; multi-pass smoke train + atomic `resume.pt`/`best.pt` reload parity; resumability & 200-scene zero-overlap proof; `eval_phase2.py` 6-regime + 6-pass oscillation audit contract; canonical `runs/cold_start_phase2/best.pt` contract & trained-weight invariances; trained multi-pass non-degradation & empty-scene cleanliness.
- **F9 (6):** `baseline.pt` exact SHA-256; `raw_operator/` 96-file manifest SHA-256; `motion_family/` 2-file manifest SHA-256; top-level repo placement hygiene allowlist; legacy `test_cold_start.py` & `test_model_v2.py` regression pass; zero forbidden leakage tokens across new model modules (`model_v3.py`, `robust_kf_evidence.py`, `phase2_refiner.py`).

### Tier 2 — Boundary & Corner Cases (`cold_start/e2e_tests/tier2_boundaries.py`, 54 tests)
- **F1 (6):** Backward compatibility of `build_markov_bank(..., max_cars=3)` on `88003` (`seed % 4`); `n=0` empty & `n=6` full-car bounds (`V_MIN=0.008` no full stops); `core.pack([])`, ragged rows, and `+1e7` wall-clock timestamp precision; invalid `pack` inputs raising `ValueError`; `sensor_scene.draw` range boundaries & adjacent batch/domain disjointness; non-multiple-of-7 bank count (`count=10`) & determinism.
- **F2 (7):** All-empty 0-car bank (clean & dirty) with JSON-safe `None` RMS; all-clutter prediction on 6-car bank (no `NaN`/exception); singleton off-grid `markov5` report (0 RTS tracklets yet counted in `clutter_fp_rate`/`empty_fp`); tracklet fragmentation via split slots & `>30 s` gap; clutter-only slot purity dilution; sustained `broken_cars` flag detection; single-scene `n=6` bank (`empty_total=0`).
- **F3 (6):** 0-car clean scene plot (guards against `xy.min(0)` `ValueError` crash); 0-car scene with FP tracklet; all-clutter prediction on 6-car scene; high slot indices `6..11`; singleton off-grid slot on varying-$J$ 6-car scene; 2-sensor & 4-sensor layouts + empty `plot_paths=[]` artifact handling.
- **F4 (7):** Empty capture `N=0`; singleton `N=1` (`E=0` edges); 0-car all-clutter scene forward+backward; high-`N` 6-car 4-sensor stress (`seed=990513`, `N=1,315`, `<6.0 s` fwd+bwd); extreme scaling (`1e-4`..`1e4`), near-zero `J`, and identical `t=0` timestamps; disconnected sparse graph with isolated nodes (`|dt| > W`); `+1e7` wall-clock timestamp shift invariance.
- **F5 (5):** `--max-minutes` clean early exit & atomic resume; missing/malformed checkpoint fails loudly; `dev_score` rejects all-clutter collapse; loss edge cases (0-car, 0-clutter, `N=1315` anchor subsampling, `N=2`); LR schedule continuity & step-overshoot safety.
- **F6 (7):** `N=0` & all-clutter `K=12` inactive slots; `N=1` & 12 singleton slots (`ok_s` all False); singular zero-row `J` & multi-row ragged rank-1 `J`; PSD guard under alternating `±50` outlier bursts (`contamination=0.45`); all-simultaneous timestamps (`B=1`) & `48 s` gap; weight modes & invalid `contamination ∈ {-0.1, 1.0, 1.5}` rejection (`ValueError`); all 12 slots active + mid-track swap seam `d2_fb` (>5× clean) & split-fragment `E_ss` stitch signal.
- **F7 (6):** Full pipeline on `N=0` empty capture; `N=1` & 0-car all-clutter pipeline + backward; `n_passes=0, 1, 6` stability & boundedness; extreme `sigmas` (`1e-4` & `1.0`); `N=1,315` 6-car pipeline stress (`<6.0 s` inf); all-12-slots-active vs 0-slots-active `step` forward+backward.
- **F8 (5):** `--max-minutes` clean early exit in `train_phase2.py`; Phase 1 parameters strictly bitwise frozen (`max diff == 0.0`) during default Phase 2 training while Phase 2 updates; degenerate Phase 1 initial partitions (all-clutter / all-slot-0); 0-car & `N=1,315` 6-car Phase 2 loss+backward finiteness; missing Phase 1 checkpoint / incompatible slot-count failure loudness.
- **F9 (5):** `__pycache__/*.pyc` creation after importing `raw_operator` does not false-fail manifest check; zero leftover `*.pt.tmp`/`*.json.tmp`/stray root PNGs; 11 critical `raw_operator/*.py` individual SHA-256 checks; `EXPERIMENTS.md` UTF-8 & append-only non-truncation check; brain check-in artifact PNG link resolution & Pillow decode check.

---

## 6. Tier 3 Cross-Feature Combination Matrix (`cold_start/e2e_tests/tier3_combinations.py`, 15 tests)

| ID | Features | Composition Verified |
|---|---|---|
| `C01` | `F1 + F2` | Full 0–3 `threeway` & 0–6 `markov5` (fixed/varying-$J$) banks through `eval_harness` with oracle & empty scenes |
| `C02` | `F1 + F2 + F3` | 6-car `PLOT_MARKOV06_ROOT` (`99005`) varying-$J$ scene -> RTS eval -> 12-color `plot_checkin` PNG validation |
| `C03` | `F1 + F4` | `TraceSlotAssociatorV3(num_slots=12)` across all 4 regimes (`3way`/`mk5`, fixed/varying-$J$, `n=0..6`) |
| `C04` | `F4 + F6` | Live Phase 1C softmax `probs [N, 13]` piped into `compute_robust_kf_evidence` on 5-car varying-$J$ `markov5` |
| `C05` | `F4 + F6 + F7` | End-to-end 3-pass `run_cold_start_pipeline` sign-flip invariance & report permutation equivariance with equal-time ties |
| `C06` | `F4 + F6 + F7` | Multi-pass `K=12` slot permutation equivariance across `logits_p1 -> robust_kf -> ClosedLoopKFRefiner` |
| `C07` | `F4 + F6 + F7 + F9` | `threeway` scene with `info['clutter_shift']` & `info['view']` mutated produces bitwise-identical pipeline output (`0.0`) |
| `C08` | `F5 + F2` | Trained `runs/cold_start_phase1c/best.pt` evaluated through `eval_harness` on 0–6 `markov5` dev bank (`99002`) |
| `C09` | `F5 + F6` | Robust KF (`contamination=0.15, conf_argmax`) achieves clean inlier/error LOO-NIS separation on real Phase 1C outputs |
| `C10` | `F5 + F7 + F8` | Trained Phase 1C + Trained Phase 2 full pipeline (`n_passes=3`) on 0–6 dev slice (`99002`) with clean empty scene & high purity/coverage |
| `C11` | `F5 + F8` | Atomic checkpoint consistency across `runs/cold_start_phase1c/{best,resume}.pt` and `runs/cold_start_phase2/{best,resume}.pt` |
| `C12` | `F1 + F5 + F8` | End-to-end exact set-disjointness proof across Phase 1C train, Phase 2 train, dev, plot, and all 6 frozen test roots |
| `C13` | `F8 + F3 + F2` | Trained Phase 1C vs Phase 2 3-col visual check-in plot on 6-car `99005` scene -> valid non-blank PNGs |
| `C14` | `F4 + F6 + F7 + F2` | Full closed-loop pipeline + RTS eval on `N=0`, `n=0` clutter-only, and `n=1` edge scenes |
| `C15` | `F3 + F5 + F8 + F9` | Cross-consistency across `EXPERIMENTS.md`, brain check-in markdown/PNGs, canonical checkpoints, and protected SHA-256 manifest |

---

## 7. Tier 4 Full Campaign Acceptance Scenarios (`cold_start/e2e_tests/tier4_acceptance.py`, 8 scenarios)

All performance scenarios run **100% live cold-start inference** (`runs/cold_start_phase1c/best.pt` + `runs/cold_start_phase2/best.pt`) cached solely in process RAM (`Tier4SessionCache`) and cross-check every bank's seed list directly against `raw_operator/sensor_scene.py::draw`.

| Scenario | Scope & Frozen Root(s) | Live Acceptance Criteria |
|---|---|---|
| **`S1`** | Held-out `threeway` fixed-$J$ (`77003`, 48 scenes) & varying-$J$ (`77004`, 24 scenes) | Both banks: `purity > 0.90`, `car_coverage > 0.95`, `median_car_rms <= 3.0 * oracle_median_rms`, `empty_clean == empty_total` (`empty_fp == 0`), `epoch_coverage > 0.90` |
| **`S2`** | Held-out `markov5` 0–3 fixed-$J$ (`88003`, 48 scenes) & varying-$J$ (`88004`, 24 scenes) | Both banks (with generic mismatched `MARKOV_EVAL_MOTION`): `purity > 0.90`, `car_coverage > 0.95`, `median_car_rms <= 3.0 * oracle_median_rms`, `empty_clean == empty_total`, `epoch_coverage > 0.90` |
| **`S3`** | Held-out `markov5` 0–6 fixed-$J$ (`99003`, 56 scenes = 8×7) | `purity > 0.90`, `car_coverage > 0.95`, `median_car_rms <= 3.0 * oracle_median_rms`, `empty_clean == 8` (`empty_fp == 0`), `epoch_coverage > 0.90`, plus `by_n` `n ∈ {4,5,6}` each `car_coverage >= 0.90` & `purity >= 0.85` |
| **`S4`** | Held-out `markov5` 0–6 varying-$J$ (`99004`, 28 scenes = 4×7) | `purity > 0.90`, `car_coverage > 0.95`, `median_car_rms <= 3.0 * oracle_median_rms`, `empty_clean == 4` (`empty_fp == 0`), `epoch_coverage > 0.90`, plus `by_n` `n ∈ {4,5,6}` each `car_coverage >= 0.90` & `purity >= 0.85` |
| **`S5`** | Live apples-to-apples Phase 1C vs Phase 1C+Phase 2 across all 6 regimes (42 scenes) | Phase 2 strictly improves pooled `purity` (`>+0.02`), lowers `clutter_fp_rate`, lowers `median_car_rms`, and preserves `car_coverage` (`>= P1C - 0.01`) |
| **`S6`** | 6-pass closed-loop stability across 10 diverse 0–6 held-out scenes | Zero NaN/Inf across passes 1–6; pass 5→6 flip rate `< 0.03`; period-2 oscillation rate `< 0.02`; pass 6 purity & coverage within `0.02` of pass 3 |
| **`S7`** | `EXPERIMENTS.md` & Brain Visual Check-In Artifacts | Complete `EXPERIMENTS.md` (Phase 1C + Phase 2 + all 6 held-out regimes + RTS tables + hypotheses/ablations) + fresh brain check-in `.md` referencing valid non-blank `*_measurements.png` & `*_tracks.png` |
| **`S8`** | Whole-Repo Forensic Anti-Cheating & Read-Only Integrity | Exact 99-file SHA-256 match on `baseline.pt`, `raw_operator/`, `motion_family/`; AST + signature zero-leakage pass across all new `cold_start/` modules; trained-checkpoint sign-flip & permutation invariance `< 1e-3` |

---

## 8. CLI Runner Architecture & 1-vCPU Timeout-Safe Execution

```bash
cd /home/antigravity/vehicle_association_minimal
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg

# Run individual or combined tiers
.venv/bin/python cold_start/e2e_tests/run_e2e.py --tier 1
.venv/bin/python cold_start/e2e_tests/run_e2e.py --tier 2
.venv/bin/python cold_start/e2e_tests/run_e2e.py --tier 3
.venv/bin/python cold_start/e2e_tests/run_e2e.py --tier 1 --tier 2 --tier 3 --json-out runs/e2e_t123.json

# Filter by milestone feature(s) (e.g., M1 = F1,F2,F3; M3 = F6)
.venv/bin/python cold_start/e2e_tests/run_e2e.py --tier 1 --tier 2 --feature F1,F2,F3

# Timeout-safe Tier 4 execution on 1 vCPU (< 360 s per chunk, 100% live 228-scene coverage)
.venv/bin/python cold_start/e2e_tests/run_e2e.py --tier 4 --scenario S1,S2 --json-out /tmp/e2e_t4_a.json
.venv/bin/python cold_start/e2e_tests/run_e2e.py --tier 4 --scenario S3 --json-out /tmp/e2e_t4_b.json
.venv/bin/python cold_start/e2e_tests/run_e2e.py --tier 4 --scenario S4,S5,S6,S7,S8 --json-out /tmp/e2e_t4_c.json
.venv/bin/python cold_start/e2e_tests/run_e2e.py --merge-json /tmp/e2e_t4_a.json /tmp/e2e_t4_b.json /tmp/e2e_t4_c.json

# Full monolithic run (recommended inside detached tmux due to ~820–900 s 1-vCPU Tier 4 budget)
.venv/bin/python cold_start/e2e_tests/run_e2e.py --all --json-out runs/e2e_all.json
```

### Exit Code & JSON Schema Contract
- **Exit Code:** Strictly `0` **IFF** `total > 0 and passed == total and failed == 0 and errors == 0 and skipped == 0`. Returns `1` on any failure, error, forbidden skip, or empty filter match (and `2` on invalid CLI args).
- **JSON Report Schema (`--json-out`):**
  `{timestamp, selected_tiers, total, passed, failed, errors, skipped, wall_s, by_tier, by_feature, tests: [{id, tier, features, primary_feature, scenario, status, wall_s, message}]}`.

### Progressive Milestone Readiness Expectations
- **Pre-M1 (Current Baseline):** F9 read-only integrity & legacy regression tests PASS immediately; F1–F8 unbuilt feature/checkpoint tests FAIL cleanly with explicit `[F* NOT IMPLEMENTED]` / `[F* MISSING]` messages (`0` skips, `0` collection crashes).
- **Post-M1:** F1, F2, F3 Tier 1 & Tier 2 + `C01`, `C02` PASS.
- **Post-M2:** F4, F5 Tier 1 & Tier 2 + `C03`, `C08` PASS.
- **Post-M3:** F6 Tier 1 & Tier 2 + `C04`, `C09` PASS.
- **Post-M4:** F7, F8 Tier 1 & Tier 2 + all Tier 3 (`C01`–`C15`) + all Tier 4 (`S1`–`S8`) PASS.
- **Post-M5:** 100% E2E Tiers 1–4 PASS + Tier 5 Adversarial Hardening PASS.
