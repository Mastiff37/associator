# Cold-Start Multi-Sensor Vehicle Measurement Association — Campaign Experiment Log

> **Append-Only Policy:** Never delete, rewrite, or overwrite prior entries in this log. Every new hypothesis, architecture or loss change, controlled ablation, negative result, and milestone evaluation MUST be appended as a new numbered entry (`Entry 002`, `Entry 003`, ...) with exact checkpoint paths, root/domain provenance, and full RTS metrics produced by `cold_start/eval_harness.py`.

---

## 1. Campaign Success Targets & Hard Cold-Start Constraints

### Success Targets (Held-Out `threeway_scene` 0–3 & `markov5` 0–3 / 0–6, Fixed & Varying $J$)
- **Track Purity:** `> 90%`
- **Car Coverage:** `> 95%`
- **Median Car RTS RMS:** `≤ 2–3×` oracle median car RTS RMS
- **Empty Scenes (0 Cars):** Clean rejection (`0` false-positive tracks / `100%` empty scenes clean)
- **Visual Quality:** Visually clean per-sensor measurement traces and 2D Oracle-vs-ML RTS tracks saved to `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/33fbc9b9-532a-4f47-9d06-9065bcb9472a/` with a user-facing check-in markdown artifact.

### Hard Constraints (Zero-Leakage & Pure-ML Invariants)
- **100% Cold-Start:** All-null initialization, zero oracle seeds, zero `clutter_shift`, zero sensor IDs (`info["view"]`), zero truth leakage, zero hand-coded association/gating heuristics.
- **Phase 1 Pure-ML Contract:** Input is `(t, z, J, valid)` ONLY — no KF, no `R` (`sigmas`), no `MOTION`, no explicit $x(t)$. Strictly invariant to row sign flips `(z, J) -> (-z, -J)` and equivariant to report and slot permutations. Scales to **0–6 cars (`num_slots = 12`)**.
- **Phase 2 Closed-Loop KF/RTS Refinement Contract:** Allowed inputs ONLY: `(t, z, J, valid)`, per-report `sigmas` (`R`), generic approximate motion prior (`MOTION` on `threeway_scene`, generic mismatched `MARKOV_EVAL_MOTION` on `markov5`), and cold-start Phase 1 outputs. Strictly ZERO `clutter_shift`, ZERO oracle seeds, ZERO sensor IDs, ZERO truth leakage, and strict leave-one-epoch-out (zero self-leakage).
- **On-the-Fly Training & Disjoint Roots:** Always generate 100% brand-new scenes on the fly during training with zero overlap against dev, held-out test, or plot roots.
- **Protected Read-Only Paths:** NEVER modify `raw_operator/*`, `baseline.pt`, or `motion_family/*`.
- **Compute & Checkpointing:** 1 vCPU, 7.8 GiB RAM, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg`, atomic resumable checkpoints (`resume.pt` + `best.pt`), ≤7.5–8 min chunks.

---

## 2. Disjoint Root Allocation Map

Verified via `raw_operator/sensor_scene.py:draw()` bijective $2^{18}$-wide `(root, domain, batch)` seed blocks and enforced by `cold_start/roots.py`:

| Root | Domain(s) | Purpose | Car Range | Count | Status |
|---:|---:|---|---:|---|---|
| `77001` | `1` | Legacy Phase 1 V1 train (`threeway` fixed-$J$) | 0–3 | 2,400 scenes | Archived |
| `77002` | `7` | Dev `threeway` fixed-$J$ | 0–3 | 24 | Preserved |
| `77003` | `7` | **Held-Out Test `threeway` fixed-$J$** | 0–3 | 48 | **FROZEN** |
| `77004` | `7` | **Held-Out Test `threeway` varying-$J$** (`drift_rad=0.35`) | 0–3 | 24 | **FROZEN** |
| `88001` | `1` | Legacy Phase 1B V2 train (mixed 0–3) | 0–3 | 3,528 scenes | Archived |
| `88002` | `7` | Dev `markov5` fixed-$J$ | 0–3 | 24 | Preserved |
| `88003` | `7` | **Held-Out Test `markov5` fixed-$J$** | 0–3 | 48 | **FROZEN** |
| `88004` | `7` | **Held-Out Test `markov5` varying-$J$** | 0–3 | 24 | **FROZEN** |
| `99001` | `1` (3w fix), `2` (mk5 fix), `3` (mk5 vary), `4` (3w vary) | **Phase 1C/V3 (0–6) Train** (on-the-fly) | 0–3 / 0–6 | monotonic `batch=idx` | NEW |
| `99002` | `7` (mk5 fix), `8` (mk5 vary) | **Phase 1C Dev `markov5` (0–6)** | 0–6 | 28 each (4×7) | NEW |
| `99003` | `7` | **Held-Out Test `markov5` fixed-$J$ (0–6)** | 0–6 | 56 (8×7) | **NEW FROZEN** |
| `99004` | `7` | **Held-Out Test `markov5` varying-$J$ (0–6)** | 0–6 | 28 (4×7) | **NEW FROZEN** |
| `99005` | `10` | **Plot-only scene selection (0–6)** | 0–6 | plot only | NEW |
| `110001` | `1` (3w fix), `2` (mk5 fix), `3` (mk5 vary), `4` (3w vary) | **Phase 2 Refiner Train** (real P1 outputs) | 0–3 / 0–6 | monotonic `batch=idx` | NEW |
| `110002` | `7` (3w), `8` (mk5 0–6 fix), `9` (mk5 0–6 vary) | **Phase 2 Dev Bank** | 0–3 / 0–6 | 24 / 28 / 28 | NEW |

*Branching rule:* Any ablation branching from a checkpoint MUST allocate a fresh disjoint sub-root via `roots.allocate_branch_root(base_root, branch_idx)` (e.g., `99011`, `99021`, `110011`, `110021`) so no training scene is ever repeated.

---

## 3. Verified Historical Baselines

### Baseline 0 — Shipped Seeded `baseline.pt` vs. Cold-Start Collapse
- **Checkpoint:** `baseline.pt` (`62,151` params, `ScoredPass` with `contrast=True, recurrent=True, directional=False, use_future=True, report_presence=True`).
- **Behavior:** Requires forbidden 85–90% oracle seeds and `clutter_shift`; collapses completely to `0/3` cars (`0.0%` coverage, `0.0%` purity) under 100% all-null cold start (`seed 987328041328375422107`).

### Baseline 1 — Phase 1 V1 (`runs/cold_start_phase1/resume.pt`, Step 600)
- **Model:** `TraceSlotAssociator` (`cold_start/model.py`), `225,126` params (`state_dim=4, d_model=64, n_heads=4, n_layers=4, num_slots=8, slot_iters=4, d_aff=32`).
- **Training:** `TRAIN_ROOT=77001`, `threeway` fixed-$J$ (0–3 cars) only, `600` steps / `2,400` scenes (`520.6 s` on 1 CPU thread).
- **Negative Result Recorded:** `runs/cold_start_phase1/best.pt` was saved at step `50` (`200` scenes) due to an all-clutter collapse scoring `0.0` under the legacy `dev_score` formula, beating all subsequent non-collapsed steps (`-0.20` to `-1.08`). Fixed in `cold_start/eval_harness.py:dev_score` where all-clutter collapse scores `-1.500`. Canonical V1 reference is `resume.pt` (step `600`).

### Baseline 2 — Phase 1B V2 (`runs/cold_start_phase1b/best.pt`, Step 850)
- **Model:** `TraceSlotAssociatorV2` (`cold_start/model_v2.py`), `339,462` params (`state_dim=4, d_model=72, n_heads=4, n_layers=5, num_slots=8, slot_iters=5, prop_heads=6, d_aff=32, edge_hidden=20`) with learned slot-equivariant soft-assignment propagation.
- **Training:** `TRAIN_ROOT_V2=88001`, mixed 0–3 regimes (`3,400` scenes at `best.pt` step `850`, `1,425.6 s`, legacy combined DEV score `3.4298`; `resume.pt` continued to step `882` / `3,528` scenes, `1,484.2 s`, DEV score `3.2206`).

#### Held-Out 4-Regime Benchmark Table — Phase 1 V1 vs. Phase 1B V2
(Primary sources: `runs/cold_start_phase1/eval_step600/eval_summary.json` and `runs/cold_start_phase1b/eval_best/eval_summary.json`)

| Held-Out Regime (Root, Scenes) | Model | Cars Cov | Epoch Cov | Purity | Real Acc | Real Asgn | Clutter FP | Empty Clean (FP) | Frags | Flags | Pooled RMS (Oracle) | Med Car RMS (Oracle, Ratio) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3WAY Fixed-$J$** (`77003`, 48) | Phase 1 V1 (step 600) | 60/72 (83.3%) | 81.37% | 60.34% | 66.15% | 97.60% | 42.72% (1159/2713) | 12/12 (0) | 12 | 57 | 1.01182 (0.14243) | 0.31659 (0.00305, 103.8×) |
| **3WAY Fixed-$J$** (`77003`, 48) | **Phase 1B V2** (step 850) | **64/72 (88.9%)** | **87.70%** | **66.73%** | **71.07%** | 97.92% | **30.45%** (826/2713) | 10/12 (20) | 15 | 54 | 1.29659 (0.13733) | 0.31024 (0.00307, 101.2×) |
| **3WAY Varying-$J$** (`77004`, 24) | Phase 1 V1 (step 600) | 31/36 (86.1%) | 85.66% | 60.79% | 67.20% | 98.92% | 49.08% (560/1141) | 6/6 (0) | 5 | 28 | 0.57570 (0.01538) | 0.12039 (0.00327, 36.8×) |
| **3WAY Varying-$J$** (`77004`, 24) | **Phase 1B V2** (step 850) | **35/36 (97.2%)** | **95.11%** | **68.45%** | **72.70%** | 97.80% | **35.50%** (405/1141) | **6/6 (0)** | **4** | 28 | **0.47293** (0.01423) | **0.10110** (0.00306, 33.0×) |
| **Markov5 Fixed-$J$** (`88003`, 48) | **Phase 1B V2** (step 850) | **66/72 (91.7%)** | **90.77%** | **69.38%** | **72.66%** | 96.38% | **33.37%** (972/2913) | **12/12 (0)** | 15 | 61 | 1.04726 (0.01640) | 0.18292 (0.00308, 59.4×) |
| **Markov5 Varying-$J$** (`88004`, 24) | **Phase 1B V2** (step 850) | **32/36 (88.9%)** | **88.28%** | **62.38%** | **65.86%** | 96.48% | **32.26%** (473/1466) | **6/6 (0)** | 7 | 30 | 0.48777 (0.00983) | 0.26263 (0.00317, 83.0×) |

#### Per-Car-Count Held-Out Breakdown (Phase 1B V2, Step 850)
| Regime | `n=1` Cov / Pur / Frags / Flags | `n=2` Cov / Pur / Frags / Flags | `n=3` Cov / Pur / Frags / Flags |
|---|---|---|---|
| **3WAY Fixed-$J$** (`77003`) | `12/12` · `88.08%` · `0` · `5` | `24/24` · `65.96%` · `7` · `19` | `28/36` · `59.12%` · `8` · `30` |
| **3WAY Varying-$J$** (`77004`) | `6/6` · `89.00%` · `0` · `1` | `12/12` · `72.89%` · `3` · `12` | `17/18` · `56.21%` · `1` · `15` |
| **Markov5 Fixed-$J$** (`88003`) | `12/12` · `88.68%` · `0` · `6` | `24/24` · `68.14%` · `9` · `22` | `30/36` · `63.15%` · `6` · `33` |
| **Markov5 Varying-$J$** (`88004`) | `6/6` · `85.88%` · `0` · `3` | `12/12` · `69.51%` · `3` · `11` | `14/18` · `49.89%` · `4` · `16` |

*(Phase 1 V1 `77003` per-`n`: `n=1` `12/12 · 82.82% · 0 · 6`, `n=2` `22/24 · 58.05% · 2 · 20`, `n=3` `26/36 · 52.28% · 10 · 31`; `77004` per-`n`: `n=1` `6/6 · 83.15% · 0 · 4`, `n=2` `12/12 · 66.30% · 1 · 11`, `n=3` `13/18 · 45.85% · 4 · 13`.)*

#### Phase 1B V2 DEV Error Decomposition (`77002` & `88002`, 24 Scenes Each)
| Diagnostic Metric (DEV, 24 scenes each) | 3WAY Fixed-$J$ (`77002`) | MARKOV5 Fixed-$J$ (`88002`) |
|---|---:|---:|
| **Near-clutter (glint, $\sigma=0.018$) FP rate** | **67.5%** (410/607) | **58.5%** (414/708) |
| **Broad-clutter ($\mathcal{N}(0,1)$) FP rate** | **11.2%** (69/618) | **8.7%** (63/724) |
| `real_aux (>0)` recall / near FP / broad FP | 95.5% / 64.3% / 9.4% | 95.0% / 54.5% / 8.7% |
| `aff_logits (>0)` **within-view** TPR / TNR / BalAcc | 80.1% / 62.0% / **71.0%** | 79.2% / 61.9% / **70.5%** |
| `aff_logits (>0)` **cross-view** TPR / TNR / BalAcc | 59.8% / 60.5% / **60.2%** | 59.9% / 57.2% / **58.6%** |
| Multi-car ($\ge 2$) **within-view** Hungarian real acc | **77.1%** | **74.9%** |
| Multi-car ($\ge 2$) **global** Hungarian real acc | **65.5%** (**-11.6 pp** swap gap) | **60.4%** (**-14.6 pp** swap gap) |
| Near-time (`<0.35s`) same-view diff-car same-slot collisions | **14.6%** (372/2552) | **16.2%** (394/2427) |
| **Slot usage counts across 24 scenes (`num_slots=8`)** | `[20, 0, 0, 11, 0, 0, 0, 11]` (5/8 dead) | `[19, 0, 0, 8, 0, 0, 0, 12]` (5/8 dead) |
| Per-iteration `real_acc` (iter 0→1→2→3→4) | 66.0→68.5→69.3→70.2→70.5% | 64.4→66.4→66.4→65.2→65.6% |
| Per-iteration `clutter_fp` (iter 0→1→2→3→4) | 41.2→38.4→39.2→38.9→39.1% | 35.5→32.8→33.1→32.5→33.3% |

- **6-Car Compute/RAM Scaling Baseline (`TraceSlotAssociatorV2(num_slots=12)`, 1 vCPU):** Worst-case 4-sensor 6-car `markov5` scene (`N = 1,249`) requires `10.93 s` fwd+bwd (`7.30 s` fwd + `3.62 s` bwd), `2.75 s` eval, `1,651 MB` max RSS — motivating sparse temporal-window edge MP (`|dt| <= 5.5s`) and anchor-subsampled affinity loss in Phase 1C/V3.

### Baseline 3 — Phase 2 Unrobust vs. Robust Bidirectional KF / LOO-RTS DEV Diagnostic (`77002` & `88002`, ZERO `clutter_shift`)
(Primary sources: `cold_start/diagnose_handoff_to_kf.py` on `runs/cold_start_phase1b/best.pt` and controlled DEV ablation; counts: 3WAY `n_corr=3132, n_wrong=1191, n_clutter=479`; MARKOV5 `n_corr=3529, n_wrong=1697, n_clutter=476`)

| Variant (ZERO `clutter_shift`) | 3WAY Corr Med (`p25`) | 3WAY Wrong Med | 3WAY Clutter Med | 3WAY True Beats | MKV5 Corr Med (`p25`) | MKV5 Wrong Med | MKV5 Clutter Med | MKV5 True Beats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hard(c=0.00, avg)` *(verbatim `diagnose_handoff_to_kf.py`)* | `+3.99` (`-13.52`) | `-7.63` | `-5.10` | `27.3%` (325/1191) | `+2.03` (`-41.66`) | `-18.74` | `-3.36` | `23.2%` (394/1697) |
| `hard(c=0.05, avg)` | `+4.39` (`+1.83`) | `-2.47` | `+0.72` | `30.6%` | `+4.16` (`+1.92`) | `-8.85` | `+1.53` | `32.4%` |
| `hard(c=0.15, avg)` | `+4.36` (`+1.58`) | `-1.11` | `+0.85` | `32.8%` | `+4.15` (`+2.12`) | `-5.33` | `+2.28` | `30.2%` |
| `hard(c=0.30, avg)` | `+4.36` (`+2.50`) | `-0.83` | `+0.94` | `33.1%` | `+4.05` (`+1.86`) | `-5.78` | `+2.20` | `31.9%` |
| `hard(c=0.15, LOO-RTS)` | **`+4.98`** (`+3.26`) | `-2.79` | `+0.04` | `32.3%` | **`+4.72`** (`+1.73`) | `-7.26` | `+1.19` | `28.9%` |
| `soft(c=0.00, g=1, avg)` *(negative result: collapses)* | `-10.31` (`-131.97`) | `-25.86` | `-32.52` | `25.7%` | `-29.99` (`-175.90`) | `-71.31` | `-27.09` | `22.3%` |
| `soft(c=0.15, g=1, avg)` | `+1.33` (`-137.24`) | `-15.91` | `-6.43` | `38.0%` | `-0.28` (`-96.70`) | `-56.65` | `-4.15` | `41.1%` |
| `soft(c=0.30, g=2, LOO-RTS)` | `+4.26` (`-86.77`) | `-8.13` | `-3.23` | `33.0%` | `+3.72` (`-24.82`) | `-55.35` | `-1.16` | **`46.8%`** |
| **`conf_argmax(c=0.15, LOO-RTS)`** *(recommended)* | **`+5.00`** | **`-2.68`** | **`+0.42`** | **`34.0%`** | **`+4.76`** | **`-5.18`** | **`+0.85`** | **`30.8%`** |

#### LOO-Smoothed NIS (`r^2 / S`) Separation (ZERO `clutter_shift`)
| Benchmark & Mode | Correct Real Med NIS | Admitted Clutter Med NIS | Wrong-Car Med NIS | Wrong-Car with `no_true_grp` |
|---|---:|---:|---:|---:|
| **3WAY** `hard(c=0.15, LOO-RTS)` | `0.95` | `10.1` (`10.6×`) | `15.3` (`16.1×`) | `98/1191` (`8.2%`) |
| **3WAY** `conf_argmax(c=0.15, LOO-RTS)` | **`0.78`** | **`9.1`** (`11.7×`) | **`15.3`** (`19.6×`) | `98/1191` (`8.2%`) |
| **MARKOV5** `hard(c=0.15, LOO-RTS)` | `1.08` | `7.5` (`6.9×`) | `24.3` (`22.5×`) | `179/1697` (`10.5%`) |
| **MARKOV5** `conf_argmax(c=0.15, LOO-RTS)` | **`0.91`** | **`8.4`** (`9.2×`) | **`20.3`** (`22.3×`) | `179/1697` (`10.5%`) |

- **Analytical Singer/OU Runtime Baseline (6-car `markov5` varying-$J$, `N=956`, 6 active/12, 1 vCPU):** `raw_operator/fit_evidence.py::predictive_llr` takes `1,481.4 ms/pass` (`0%` `lru_cache` hit on continuous timestamps) vs. analytical vectorized Singer/OU + Fraser-Potter LOO-RTS at `282.2 ms/pass` (`5.25×` faster; max error vs `scipy.linalg.expm` is `F = 1.08e-12`, `Q = 1.22e-11`).

---

## 4. Append-Only Campaign Log

### Entry 001 — Milestone M1: 0–6 Car Infrastructure, RTS Eval Harness & 12-Color Check-In Plotting
- **Date (UTC):** 2026-12-12
- **Scope & Deliverables:**
  - `cold_start/roots.py` (F1): Canonical 15-root disjoint registry (`77001–77004`, `88001–88004`, `99001–99005`, `110001–110002`), `decode_draw_seed`, `allocate_branch_root`, `validate_disjoint_root_specs`, `assert_disjoint_seeds`, byte-for-byte `varying_j_scene`, `build_threeway_bank`, `build_markov_bank` (preserving `n_cars=None` on `max_cars=3` and explicit `i % 7` cycling on `max_cars=6`), and strictly monotonic `sample_training_scene`.
  - `cold_start/eval_harness.py` (F2): `oracle_paths_with_motion`, `evaluate_paths_with_motion`, `precompute_bank_oracles`, `evaluate_predictions_bank`, `evaluate_model_bank` with dynamic `by_n` (`0..max_cars`), strict JSON safety (`allow_nan=False`), bank-size-invariant anti-collapse `dev_score`, and Markdown formatters (`format_metrics_markdown_table`, `format_by_n_markdown_table`).
  - `cold_start/plot_checkin.py` (F3): `COLORS_12` 12-color colorblind-safe palette, `plot_scene_checkin` supporting 0–6 cars (`num_slots=12`), empty scenes, multi-row reports, and 2-col/3-col (`pred_phase1`) views, plus atomic `write_checkin_artifact`.
  - `cold_start/test_infra_0_6.py`: 13 comprehensive unit & parity tests covering F1, F2, F3.
- **Verification Results (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg`):**
  - `cold_start/test_infra_0_6.py`: **13/13 PASS** (`76.10 s`).
  - Existing regression suites: `cold_start/test_cold_start.py` **5/5 PASS** (`0.58 s`), `cold_start/test_model_v2.py` **4/4 PASS** (`1.71 s`).
  - **Full 4-Regime Exact Parity Check** (`runs/cold_start_phase1b/best.pt` via `roots.py` + `eval_harness.py` vs. `runs/cold_start_phase1b/eval_best/eval_summary.json`): **exact `0.0` diff** across every scalar metric and every `by_n` bucket (`58.49 s` total on 1 vCPU):

| Regime | Scenes | Cars Cov | Epoch Cov | Purity | Real Acc | Clutter FP | Empty Clean | Frags | Flags | Med Car RMS | Oracle Med RMS | Ratio | Pooled RMS | Dev Score | Wall Time | Max Diff vs Ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `threeway_fixed_j` (`77003`) | 48 | 64/72 (88.9%) | 87.7% | 66.7% | 71.1% | 30.4% | 10/12 | 15 | 54 | 0.3102 | 0.00307 | 101.2× | 1.2966 | 3.111 | 13.26 s | `0.0` |
| `threeway_varying_j` (`77004`) | 24 | 35/36 (97.2%) | 95.1% | 68.5% | 72.7% | 35.5% | 6/6 | 4 | 28 | 0.1011 | 0.00306 | 33.0× | 0.4729 | 3.932 | 6.89 s | `0.0` |
| `markov5_fixed_j` (`88003`) | 48 | 66/72 (91.7%) | 90.8% | 69.4% | 72.7% | 33.4% | 12/12 | 15 | 61 | 0.1829 | 0.00308 | 59.4× | 1.0473 | 3.558 | 25.62 s | `0.0` |
| `markov5_varying_j` (`88004`) | 24 | 32/36 (88.9%) | 88.3% | 62.4% | 65.9% | 32.3% | 6/6 | 7 | 30 | 0.2626 | 0.00317 | 83.0× | 0.4878 | 3.123 | 12.72 s | `0.0` |

- **Protected Files Integrity:** Zero modifications to `raw_operator/*`, `baseline.pt`, `motion_family/*`, or any pre-existing `cold_start/*` file.

---

### Entry 002 — M3 Robust Bidirectional KF Engine Verification & Phase 1C/V3a Negative Ablation (2026-12-12)
- **M3 (`cold_start/robust_kf_evidence.py`) Verification:**
  - Analytical Singer/OU `singer_fq_batch` max error vs. `VehicleMotion.transition`: `F = 5.12e-13`, `Q = 1.52e-14` across `dt in [0, 45s]`.
  - Exact `0.0` sign-flip diff and exact `0.0` equal-time tie-permutation diff on `E_pair`.
  - 6-car `markov5` worst-case (`N=956`, all 12 slots active): `723.9 ms` on 1 vCPU.
  - Phase 1B dev diagnostic (`contamination=0.20`, zero `clutter_shift`):
    - `3WAY`: Correct own-LLR median `+4.82` vs Wrong `-59.71` (`8×` sharper separation vs unrobust KF `-7.63`), `true > inc` jumped `27.3% -> 38.3%`.
    - `MARKOV5`: Correct own-LLR median `+4.87` (`p25 = +3.75`, up from `-41.66` unrobust) vs Wrong `-7.38`.
- **Negative Ablation — Phase 1C/V3a (`runs/cold_start_phase1c`, root `99001`, steps 1–188):**
  - **Hypothesis:** Hard-windowed `|dt| <= 6s` encoder + `12 × 5` Temporal Trajectory Slots + focal clutter overweight (`0.50 * (0.5 + (1 - p_clut))`).
  - **Observed Failure:** While encoder affinities learned cleanly (`w_aff: 1.16 -> 0.67`, `x_aff: 1.09 -> 0.70`), the 12-slot head collapsed to all-clutter (`0/63` cars on MKV0-6 at step 150–188).
  - **Root Causes Identified:** (1) `~0.75` early focal clutter weight vs `0.25` real weight made all-clutter a strong local minimum with 12 slots; (2) hard `-1e4` cutoff at `|dt| > 6s` prevented long-range 50 s car-identity alignment inside the encoder; (3) `12 × 5 = 60` anchor slots fractured early symmetry breaking.
  - **Decision:** Pivoted immediately to **Phase 1C/V3b** (`runs/cold_start_phase1c_v3b`, fresh branch root `99011`): hybrid global analytical bias + sparse `|dt| <= 6s` 18-channel fine glint MLP (full 50 s receptive field at every layer), clean 12-slot time-modulated attention (`q + u * q_time`), and balanced loss (`clutter_weight = 0.30`, `real_weight = 0.35`, `clutter_base` init bias `-0.4`).

---

### Entry 003 — Milestone 1: Phase 1C/V3b Pure-ML Cold-Start (0–6 Cars, `num_slots=12`) (2026-12-12)
- **Checkpoint:** `runs/cold_start_phase1c_v3b/best.pt` (step `825` / `3,300` fresh scenes; trained to step `900` / `3,600` scenes on fresh branch root `99011`, `240,658` params, pure `(t, z, J, valid)` only).
- **Invariance & Unit Tests:** `test_model_v3.py` **5/5 PASS**, `test_phase2.py` **4/4 PASS** (sign-flip, report tie-perm, 12-slot perm equivariance).
- **6-Regime Frozen Held-Out Test Results (`runs/cold_start_phase1c_v3b/eval_best/eval_summary.json`):**

| Regime | Scenes | Cars Cov | Epoch Cov | Purity | Real Acc | Clutter FP | Empty Clean | Frags | Flags | Med Car RMS | Oracle Med RMS | Ratio | Pooled RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3WAY 0-3 Fixed-J (`77003`) | 48 | 66/72 (91.7%) | 89.5% | 62.7% | 69.7% | 41.4% | **12/12** | 7 | 58 | 0.3055 | 0.00306 | 99.8× | 0.9080 |
| 3WAY 0-3 Vary-J (`77004`) | 24 | 35/36 (97.2%) | 93.9% | 65.7% | 72.6% | 47.1% | **6/6** | 2 | 32 | 0.1278 | 0.00327 | 39.1× | 0.4397 |
| MKV5 0-3 Fixed-J (`88003`) | 48 | 67/72 (93.1%) | 92.5% | 64.8% | 71.3% | 44.5% | **12/12** | 3 | 59 | 0.2068 | 0.00310 | 66.8× | 0.7235 |
| MKV5 0-3 Vary-J (`88004`) | 24 | 32/36 (88.9%) | 88.4% | 59.6% | 66.4% | 43.0% | **6/6** | 4 | 31 | 0.2722 | 0.00329 | 82.6× | 0.5339 |
| MKV5 0-6 Fixed-J (`99003`) | 56 | 115/168 (68.5%) | 63.8% | 45.8% | 48.7% | 53.0% | **8/8** | 32 | 129 | 0.3256 | 0.00291 | 111.8× | 0.5499 |
| MKV5 0-6 Vary-J (`99004`) | 28 | 56/84 (66.7%) | 61.8% | 41.6% | 43.9% | 57.3% | **4/4** | 13 | 63 | 0.3556 | 0.00280 | 127.0× | 0.4513 |

- **Key Takeaways:**
  - **48/48 empty scenes (100%)** rejected cleanly with zero false positives across all 6 regimes.
  - Even while expanding to 0–6 cars (`num_slots=12`), Phase 1C/V3b improved 0–3 car coverage over Phase 1B (`91.7%` 3WAY, `93.1%` MKV5) and cut fragments by 2–5× (`15->7` 3WAY, `15->3` MKV5).
  - Pure-ML cold start without physics feedback still leaves cross-sensor swaps, 4–6 car merges, and near-car glint clutter (`cl_fp ~41–57%`) — now handing off directly to **Phase 2 (`ClosedLoopKFRefiner`)** trained on real Phase 1C outputs.

---

### Entry 004 — Milestone 2: Phase 2 Closed-Loop Robust Bidirectional KF/LOO-RTS Refiner (`runs/cold_start_phase2/best.pt`) (2026-12-12)
- **Checkpoints:** Frozen Phase 1C/V3b `runs/cold_start_phase1c_v3b/best.pt` (step 825) + Phase 2 `runs/cold_start_phase2/best.pt` (step 600 / 2,400 fresh scenes on disjoint root `110001`, `46,481` params, `n_passes=3`, `contamination=0.20`, `weight_mode='conf_argmax'`).
- **Strict Zero-Leakage Contract:** 100% all-null cold start, zero oracle seeds, zero `clutter_shift`, zero sensor IDs, exact sign-flip + report tie-permutation + 12-slot equivariance verified by `test_phase2.py` (4/4 PASS).
- **6-Pass Oscillation Audit (`99003`, 16 probes):** `1/16` persistent 2-cycles, `4.63%` pass 5→6 flip rate.
- **6-Regime Frozen Held-Out Test Results (`runs/cold_start_phase2/eval_best/eval_summary.json`):**

| Regime | Scenes | Cars Cov | Epoch Cov | Purity | Real Acc | Clutter FP | Empty Clean | Frags | Flags | Med Car RMS | Oracle Med RMS | Ratio | Pooled RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3WAY 0-3 Fixed-J (`77003`) | 48 | 68/72 (**94.4%**) | 93.9% | **81.3%** | 79.8% | **18.1%** | 11/12 | 7 | 33 | **0.0338** | 0.00308 | 11.0× | 0.4689 |
| 3WAY 0-3 Vary-J (`77004`) | 24 | 35/36 (**97.2%**) | 96.7% | **83.5%** | 82.2% | **19.7%** | **6/6** | 3 | 17 | **0.0394** | 0.00315 | 12.5× | 0.3675 |
| MKV5 0-3 Fixed-J (`88003`) | 48 | 70/72 (**97.2%**) | 96.0% | **82.8%** | 78.6% | **21.2%** | **12/12** | 3 | 39 | **0.0301** | 0.00338 | 8.93× | 0.1732 |
| MKV5 0-3 Vary-J (`88004`) | 24 | 34/36 (**94.4%**) | 93.8% | **79.9%** | 77.2% | **20.2%** | **6/6** | 2 | 19 | **0.0260** | 0.00329 | 7.88× | 0.4335 |
| MKV5 0-6 Fixed-J (`99003`) | 56 | 138/168 (**82.1%**) | 79.3% | **65.8%** | 56.7% | **25.7%** | **8/8** | 26 | 108 | **0.1527** | 0.00302 | 50.6× | 0.4139 |
| MKV5 0-6 Vary-J (`99004`) | 28 | 68/84 (**81.0%**) | 78.2% | **67.2%** | 57.2% | **29.5%** | **4/4** | 16 | 59 | **0.1258** | 0.00280 | 44.9× | 0.5287 |

- **MKV5 0-6 Fixed-J (`99003`) Per-Car-Count Breakdown:**
  - `n=0`: `8/8` empty clean (`0.0%` FP).
  - `n=1`: `8/8` (`100%`), `92.1%` purity, `0` flags, `med_rms = 0.00297` vs oracle `0.00272` (**1.09× oracle**).
  - `n=2`: `16/16` (`100%`), `80.5%` purity, `0` frags, `med_rms = 0.00994` vs oracle `0.00403` (**2.47× oracle**).
  - `n=3`: `23/24` (`95.8%`), `78.1%` purity, `2` frags, `med_rms = 0.0401`.
  - `n=4`: `31/32` (`96.9%`, +9 cars birthed vs Phase 1C!), `66.1%` purity.
  - `n=5`: `30/40` (`75.0%`), `63.2%` purity.
  - `n=6`: `30/48` (`62.5%`), `46.2%` purity.
- **Visual Highlights:** On `3WAY 3-Car Turn` (`seed 338664699640046395`), cold-start Phase 2 achieved `3/3` cars, `0` frags, **`92.4%` purity**, **`med_rms = 0.0027` (`1.5×` oracle `0.0018`)** — all three 2D tracks visually overlap oracle truth. On `Markov5 3-Car` (`seed 88003`), Car 1 was completely rescued from a cross-sensor swap across all 4 sensors and tracks every 90° turn dead-on oracle truth.
- **Gap Remaining to Campaign Targets (`>90%` purity, `>95%` car cov, `≤2–3×` oracle med RMS):**
  - 0–3 car coverage is already `94.4–97.2%` (near/above `95%`!), and 1–2 car med RMS is already `1.09×–2.47×` oracle.
  - Main remaining gaps: (a) 3-car purity `80–83.5%` vs `>90%` and med RMS `7.9–12.5×` vs `≤2–3×` (caused by ~18–21% clutter FP and occasional unfinished partial swaps after only 3 passes at loose `contamination=0.20`); (b) 4–6 car cold-start recall & purity (`62–75%` on 5–6 cars) because Phase 1C/V3b was only trained 900 steps on 0–6 cars (`45.8%` purity input to Phase 2).

---

### Entry 005 — Milestone 3A: Phase 2B 5-Pass Annealed Contamination Refiner (`runs/cold_start_phase2_annealed/best.pt`) (2026-12-12)
- **Hypothesis:** Annealing KF mixture contamination `[0.30, 0.20, 0.14, 0.08, 0.05]` across 5 closed-loop passes (paired with progressive clutter loss weight `0.55 -> 0.85` across passes) keeps early passes robust against Phase 1C swaps while tightening later passes to reject near-car glint (`SD=0.018` vs real `0.004`) and finish multi-pass swaps.
- **Checkpoints & Provenance:** Frozen Phase 1C/V3b `runs/cold_start_phase1c_v3b/best.pt` (step 825) + Phase 2B `runs/cold_start_phase2_annealed/best.pt` (warm-started from `runs/cold_start_phase2/best.pt` step 600; trained on fresh disjoint branch root `110011` to step 341 / 1,364 fresh scenes, `best.pt` selected at step 170 with combined DEV score `4.3692`, `46,481` params).
- **6-Pass Oscillation Audit (`99003`, 16 probes):** **`0/16` persistent 2-cycles** (improved from `1/16`), mean pass 5→6 flip rate **`3.06%`** (down from `4.63%`).
- **6-Regime Frozen Held-Out Test Results (`runs/cold_start_phase2_annealed/eval_best/eval_summary.json`):**

| Regime | Scenes | Cars Cov | Epoch Cov | Purity | Real Acc | Clutter FP | Empty Clean | Frags | Flags | Med Car RMS | Oracle Med RMS | Ratio | Pooled RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3WAY 0-3 Fixed-J (`77003`) | 48 | 69/72 (**95.8%**) | 95.4% | **84.0%** | 82.6% | **17.8%** | 11/12 | 5 | 28 | **0.0135** | 0.00309 | **4.38×** | 0.4550 |
| 3WAY 0-3 Vary-J (`77004`) | 24 | 35/36 (**97.2%**) | 96.9% | **86.0%** | 84.9% | **19.3%** | **6/6** | 2 | 15 | **0.00983** | 0.00332 | **2.96×** | 0.3610 |
| MKV5 0-3 Fixed-J (`88003`) | 48 | 70/72 (**97.2%**) | 96.5% | **86.6%** | 82.9% | **20.0%** | **12/12** | 2 | 34 | **0.0196** | 0.00343 | **5.70×** | 0.1640 |
| MKV5 0-3 Vary-J (`88004`) | 24 | 35/36 (**97.2%**) | 96.7% | **83.0%** | 80.1% | **19.2%** | **6/6** | 1 | 17 | **0.0174** | 0.00319 | **5.45×** | 0.4215 |
| MKV5 0-6 Fixed-J (`99003`) | 56 | 148/168 (**88.1%**) | 86.3% | **71.6%** | 61.7% | **22.1%** | **8/8** | 23 | 101 | **0.1101** | 0.00301 | **36.6×** | 0.4062 |
| MKV5 0-6 Vary-J (`99004`) | 28 | 75/84 (**89.3%**) | 88.4% | **76.2%** | 66.6% | **25.1%** | **4/4** | 8 | 55 | **0.0633** | 0.00282 | **22.4×** | 0.3118 |

- **MKV5 0-6 Fixed-J (`99003`) Per-Car-Count Breakdown:**
  - `n=0`: `8/8` empty clean (`0.0%` FP).
  - `n=1`: `8/8` (**100.0%**), `91.7%` pur, `98.0%` acc, `0` frags, `0` flags, `med_rms = 0.00318` vs oracle `0.00272` (**1.17× oracle**).
  - `n=2`: `16/16` (**100.0%**), `88.2%` pur, `89.1%` acc, `0` frags, `3` flags, `med_rms = 0.00916` vs oracle `0.00403` (**2.28× oracle**).
  - `n=3`: `24/24` (**100.0%**), `85.1%` pur, `79.8%` acc, `3` frags, `12` flags, `med_rms = 0.0145` (**5.49× oracle**).
  - `n=4`: `30/32` (**93.8%**), `71.7%` pur, `63.1%` acc, `5` frags, `med_rms = 0.1287`.
  - `n=5`: `33/40` (**82.5%**, +7.5 pp), `62.6%` pur, `7` frags.
  - `n=6`: `37/48` (**77.1%**, +14.6 pp), `56.5%` pur (+10.3 pp), `8` frags.
- **Key Takeaways & Next Bottlenecks Diagnosed:**
  - **ALL FOUR 0–3 car held-out regimes now exceed the `>95%` car coverage target (`95.8%–97.2%`)**, with `3WAY 0-3 Vary-J` already hitting **`2.96×` oracle median car RMS** (`3WAY Fixed-J` dropped `11.0× -> 4.38×`).
  - **MKV5 0–6 jumped `+6.0 to +8.3 pp` car coverage (`88.1% / 89.3%`) and `+5.8 to +9.0 pp` purity (`71.6% / 76.2%`)**, cutting Varying-J median RMS in half (`0.1258 -> 0.0633`).
  - **Two remaining bottlenecks holding back `>90%` purity & `<=2–3×` RMS across all 6 regimes:**
    1. **Near-car glint clutter FP is still `~18–25%`** (Notice `n=1` has `98.0%` real accuracy and `1.17×` oracle RMS, yet `20.1%` clutter FP holds `n=1` purity to `91.7%` and drags `n=2,3` purity down by ~6–8 pp!). Even at `contam=0.05`, the Phase 2 loss still weights clutter relatively softly vs real NLL, and `clutter_head` lacks explicit pass-index/tightness context.
    2. **Frozen Phase 1C input (`45.8%` purity on 0–6 cars) + symmetric empty slots in Phase 2:** On 5–6 car scenes, Phase 1C often misses or merges 1–2 cars, and Phase 2's empty slots all share an identical global `orphan_h` vector so they cannot break symmetry cleanly to birth multiple missed cars simultaneously.

---

### Entry 006 — Milestone 3B: Phase 1D V3c (Slot Wake-Up + 3-Basis Fourier Time) & Phase 2D (6-Pass Annealed Pass-Conditioned + Kinematic Refiner) (2026-12-12)
- **Root-Cause Diagnostics Conducted (DEV `110002`):**
  1. **Error Decomposition of Phase 2B (`runs/cold_start_phase2_annealed/best.pt`):** Clutter FP was already only `5.2%` of assigned reports on 3WAY and `3.8%` on MKV5 0–6; the dominant remaining error was **swaps (`8.6%` 3WAY, `27.7%` MKV5 0–6) and missed real reports (`18.2%` MKV5 0–6)** — with `P1` missing 26/63 cars on MKV5 0–6 dev.
  2. **Dead-Slot Discovery on Phase 1C/V3b:** Only **4 of 12 slots** (`[2, 3, 5, 7]`) were active in `runs/cold_start_phase1c_v3b/best.pt` (`active_slots = [4, 4, 4]` on all 6-car scenes) because V3b stopped at step 900 with cosine decay after seeing only ~250 6-car scenes while slots were waking up one by one (`1 -> 2 -> 3 -> 4` at steps `60 -> 180 -> 389 -> 677`).
- **Negative Ablations Logged:**
  - **Phase 1D-a (`runs/cold_start_phase1d`, root `99021`, steps 1–109, `data_init_slots=True`):** Un-detached 12-step sequential soft farthest-embedding seeding backpropagated noisy gradients from random `slot_seed_proj` into V3b's warm-started encoder (`w_aff: 0.529 -> 0.713`, `x_aff: 0.623 -> 0.817`), collapsing active slots to 2–3 (`combined = 1.173`). Abandoned after chunk 1.
  - **Phase 2C (`runs/cold_start_phase2c`, root `110021`, steps 1–168, from scratch with `clutter_end=0.85`):** With `pass_cond=True`, passes 5–6 over-reacted to the imbalanced `clutter_end=0.85` weight (`2.5×` `real_weight=0.35`), pushing `real_assigned_rate` down to `0.683` (dumping 32% of real reports to clutter; `combined = 3.762`). Fixed by balancing `phase2_unrolled_loss` to `clutter_start=0.35 -> clutter_end=0.55` and using bit-exact zero-padded warm-starting from Phase 2B.
- **Winning Recipe — Phase 1D V3c (`runs/cold_start_phase1d_v3c/best.pt`, step 540, fresh root `99031`, `248,978` params):**
  - Warm-started bit-exact from V3b step 825 + zero-init **3-basis Fourier time-modulated slot queries** (`[u, sin(πu), cos(πu)]`) + heavy `n=4,5,6` car curriculum (`600` steps / `2,400` brand-new scenes).
  - Combined DEV score jumped `2.004 -> 2.445`; Slot 0 woke up cleanly giving **5 rock-solid active slots** (`[5, 0, 15, 12, 0, 18, 0, 8, ...]`) with exact `0..5` active-slot scaling and `5` active slots on all 6-car scenes.
  - On Phase 2 DEV banks (`110002`), Phase 1D alone improved over V3b by `+8` cars on MKV0-6F (`41/63 -> 49/63`), `+4.3 to +4.7 pp` purity across all 3 banks, and `-7.5 to -9.7 pp` clutter FP.
- **Winning Recipe — Phase 2D (`runs/cold_start_phase2d/best.pt`, step 240, fresh root `110031`, `50,161` params):**
  - Frozen Phase 1D V3c + bit-exact zero-padded warm-start from Phase 2B + **6-pass annealed contamination `[0.30, 0.22, 0.15, 0.10, 0.06, 0.04]`** + **pass-annealing conditioning (`pass_cond`)** + **chimera-detecting kinematic `E_slot_kin` (`rms_acc`, `rms_vel`) & slot-specific Phase 1 residual orphan pull (`kin_slot`)** + balanced clutter loss (`0.35 -> 0.55`).
  - Trained 360 steps (`1,440` fresh scenes), peak combined DEV score **`4.8559`** at step 240 (up `+0.487` over Phase 2B's `4.3692`; `9/9` empty clean; strictly monotonic 6-pass training loss `1.656 -> 1.525 -> 1.445 -> 1.397 -> 1.364 -> 1.325`).
- **6-Pass Oscillation Audit (`99003`, 16 probes):** **`0/16` persistent 2-cycles**, pass 5→6 flip rate `3.98%`.
- **6-Regime Frozen Held-Out Test Results (`runs/cold_start_phase2d/eval_best/eval_summary.json`):**

| Regime | Scenes | Cars Cov | Epoch Cov | Purity | Real Acc | Clutter FP | Empty Clean | Frags | Flags | Med Car RMS | Oracle Med RMS | Ratio | Pooled RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3WAY 0-3 Fixed-J (`77003`) | 48 | 69/72 (**95.8%**) | 95.8% | **85.7%** | **88.6%** | 18.6% | **12/12** | 4 | 20 | **0.00459** | 0.00308 | **1.49×** | 0.3885 |
| 3WAY 0-3 Vary-J (`77004`) | 24 | 35/36 (**97.2%**) | 97.1% | **86.3%** | **88.8%** | 20.3% | **6/6** | 1 | 12 | **0.00719** | 0.00332 | **2.17×** | 0.5580 |
| MKV5 0-3 Fixed-J (`88003`) | 48 | **72/72 (100.0%)** | **99.8%** | **91.1%** | **94.0%** | 21.2% | **12/12** | 2 | 16 | **0.00529** | 0.00343 | **1.55×** | **0.0965** |
| MKV5 0-3 Vary-J (`88004`) | 24 | 35/36 (**97.2%**) | 96.4% | **83.1%** | **85.3%** | 21.8% | **6/6** | 3 | 16 | 0.0245 | 0.00325 | 7.55× | 0.4097 |
| MKV5 0-6 Fixed-J (`99003`) | 56 | 151/168 (**89.9%**) | 88.8% | **74.0%** | **71.8%** | 25.2% | **8/8** | 22 | 106 | 0.1111 | 0.00304 | 36.5× | 0.4522 |
| MKV5 0-6 Vary-J (`99004`) | 28 | 77/84 (**91.7%**) | 89.8% | **74.9%** | **71.8%** | 28.5% | **4/4** | 8 | 49 | **0.0598** | 0.00282 | **21.2×** | 0.3139 |

- **MKV5 0-6 Fixed-J (`99003`) Per-Car-Count Breakdown:**
  - `n=0`: **`8/8` empty clean (`0.0%` FP)**.
  - `n=1`: **`8/8 (100.0%)`**, `91.2%` pur, `98.8%` acc, `0` frags, `0` flags, `med_rms = 0.00327` (**1.20× oracle**).
  - `n=2`: **`16/16 (100.0%)`**, `89.4%` pur, `93.2%` acc, `0` frags, `3` flags, `med_rms = 0.00704` (**1.75× oracle**).
  - `n=3`: **`24/24 (100.0%)`**, `87.4%` pur, `88.3%` acc, **`0` frags**, `8` flags, `med_rms = 0.00358` (**1.36× oracle**).
  - `n=4`: **`32/32 (100.0%)`**, `74.8%` pur, `73.6%` acc (+10.5 pp), `5` frags.
  - `n=5`: `32/40 (80.0%)`, `65.5%` pur, `61.8%` acc (+12.3 pp), `9` frags.
  - `n=6`: **`39/48 (81.2%)`**, `61.9%` pur (+5.4 pp), `56.6%` acc (+12.9 pp), `8` frags.
- **Visual Highlights:**
  - `p2d_3way_turn_tracks.png`: `3/3` cars, `0` frags, **`94.8%` purity**, **`med_rms = 0.0019` (`1.06×` oracle `0.0018`)**.
  - `p2d_markov5_3car_tracks.png`: `3/3` cars, `0` frags, **`95.4%` purity**, **`med_rms = 0.0026` (`1.04×` oracle `0.0025`)**.
  - `p2d_markov5_5car_varyj_tracks.png`: **`5/5` cars**, `1` frag, Car 5's bottom loop now tracks cleanly over oracle truth across rotating sensors.
- **Target Scorecard & Remaining Next Steps:**
  - **48/48 empty scenes (100%)** clean across all 6 regimes; **0/16** persistent 2-cycles.
  - **MKV5 0–3 Fixed-J:** **ALL targets met** (`100.0%` cov, `91.1%` purity, `1.55×` oracle RMS).
  - **3WAY 0–3 Fixed-J & Vary-J:** Coverage (`95.8%`, `97.2%`) and Median RMS (`1.49×`, `2.17×`) **met**; purity at `85.7%–86.3%` (`~4 pp` shy of `90%`).
  - **Remaining gap for next iteration:** Waking up Slot 6+ in Phase 1 (e.g., wider/longer Phase 1D or explicit slot-count balancing on `n=5,6`) + sharper near-origin crossing separation to push `MKV5 0-6` (`89.9%/91.7%` cov, `74%` pur) and `MKV5 0-3 Vary-J` (`83.1%` pur) past `>90%` purity and `≤2–3×` oracle RMS.

---

### Entry 007 — Standalone Frozen 6-Regime Held-Out Receipt for Phase 1D V3c (`runs/cold_start_phase1d_v3c/best.pt`) (2026-12-12)
- **Purpose:** Record complete standalone 6-regime frozen held-out metrics (`runs/cold_start_phase1d_v3c/eval_best/eval_summary.json`) for the active Phase 1 production checkpoint so downstream agents and Phase 2 branches have exact pre-Phase-2 baselines.
- **Checkpoint & Provenance:** `runs/cold_start_phase1d_v3c/best.pt` (`SHA-256: 9c52982a2273ce2ddac54daf504135bdb95bd4d874db19cec292b774e283cc69`), step `540` (`2,160` fresh scenes on branch root `99031`, trained to step `600` / `2,400` scenes; warm-started from `runs/cold_start_phase1c_v3b/best.pt` step `825`), `248,978` params, pure `(t, z, J, valid)` only (`time_basis=3` Fourier queries, `num_slots=12`, 5 active slots `[0, 2, 3, 5, 7]`).
- **6-Regime Frozen Held-Out Test Results (`runs/cold_start_phase1d_v3c/eval_best/eval_summary.json`):**

| Regime | Scenes | Cars Cov | Epoch Cov | Purity | Real Acc | Clutter FP | Empty Clean | Frags | Flags | Med Car RMS | Oracle Med RMS | Ratio | Pooled RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3WAY 0-3 Fixed-J (`77003`) | 48 | 65/72 (90.3%) | 87.2% | **65.3%** (+2.6 pp) | 70.0% | **32.3%** (-9.1 pp) | **12/12** | 6 | 55 | **0.2771** | 0.00308 | 90.1× | 1.0251 |
| 3WAY 0-3 Vary-J (`77004`) | 24 | 34/36 (94.4%) | 92.0% | **68.1%** (+2.4 pp) | 72.9% | **38.0%** (-9.1 pp) | **6/6** | 1 | 27 | **0.0898** | 0.00330 | 27.2× | 0.4271 |
| MKV5 0-3 Fixed-J (`88003`) | 48 | 66/72 (91.7%) | 90.8% | **68.1%** (+3.3 pp) | 72.4% | **36.4%** (-8.1 pp) | **12/12** | 4 | 55 | 0.2055 | 0.00308 | 66.8× | 2.7277 |
| MKV5 0-3 Vary-J (`88004`) | 24 | **33/36 (91.7%)** (+2.8 pp) | **91.1%** | **61.9%** (+2.3 pp) | 66.2% | **35.2%** (-7.8 pp) | **6/6** | 3 | 32 | 0.2625 | 0.00325 | 80.8× | 0.5155 |
| MKV5 0-6 Fixed-J (`99003`) | 56 | **124/168 (73.8%)** (+5.3 pp) | **72.3%** (+8.5 pp) | **49.4%** (+3.6 pp) | **51.0%** (+2.3 pp) | **42.9%** (-10.1 pp) | **8/8** | 29 | 128 | 0.3581 | 0.00304 | 117.9× | 0.5864 |
| MKV5 0-6 Vary-J (`99004`) | 28 | **63/84 (75.0%)** (+8.3 pp) | **73.9%** (+12.1 pp) | **45.4%** (+3.8 pp) | **46.6%** (+2.7 pp) | **47.1%** (-10.2 pp) | **4/4** | 13 | 67 | 0.3745 | 0.00282 | 132.7× | 1.2025 |

- **MKV5 0-6 Fixed-J (`99003`) Per-Car-Count Breakdown (vs. Phase 1C V3b Entry 003 → Phase 2D Refinement Entry 006):**

| `n_cars` | Scenes | P1D Cars Cov | P1D Purity | P1D Real Acc | P1D Clutter FP | P1D Frags | P1D Med RMS (Oracle) | → After Phase 2D (`Entry 006`) Cov / Pur / Med RMS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 8 | 0/0 | — | — | **0.0%** | 0 | — | `8/8` empty (`0.0%` FP) |
| 1 | 8 | 8/8 (100.0%) | **85.5%** (+4.2 pp) | 97.2% | **37.8%** (-14.1 pp) | 0 | 0.0585 (0.00272, 21.6×) | **`8/8 (100%)` · `91.2%` · `1.20×`** |
| 2 | 8 | 16/16 (100.0%) | **65.4%** (+2.3 pp) | 70.3% | **44.1%** (-15.7 pp) | 0 | 0.2535 (0.00403, 63.0×) | **`16/16 (100%)` · `89.4%` · `1.75×`** |
| 3 | 8 | **20/24 (83.3%)** (+16.6 pp) | **57.0%** (+3.6 pp) | 60.1% | **52.2%** (-11.8 pp) | 4 | 0.3100 (0.00277, 112.0×) | **`24/24 (100%)` · `87.4%` · `1.36×`** |
| 4 | 8 | 22/32 (68.8%) | **47.2%** (+1.6 pp) | 48.3% | **53.9%** (-12.6 pp) | 7 | 0.4630 (0.00352, 131.4×) | **`32/32 (100%)` · `74.8%` · `49.1×`** |
| 5 | 8 | **29/40 (72.5%)** (+7.5 pp) | **43.0%** (+3.9 pp) | 43.8% | **57.2%** (-9.4 pp) | 7 | 0.4375 (0.00323, 135.6×) | `32/40 (80.0%)` · `65.5%` · `80.2×` |
| 6 | 8 | **29/48 (60.4%)** (+4.2 pp) | **37.9%** (+5.8 pp) | **38.1%** (+5.3 pp) | **57.3%** (-7.5 pp) | 11 | 0.4530 (0.00282, 160.6×) | `39/48 (81.2%)` · `61.9%` · `71.2×` |

- **Takeaway:** Compared to Phase 1C V3b, Phase 1D V3c cut pure-ML clutter FP by **8–10 pp** across every single regime, lifted 0–6 car coverage (`+5.3 to +8.3 pp`) and epoch coverage (`+8.5 to +12.1 pp`), preserved **48/48 (100%)** empty-scene rejection, and directly enabled Phase 2D (`Entry 006`) to reach `100%` coverage on `n=1..4` and `1.49×–1.55×` oracle RMS on 3WAY and Markov5 Fixed-$J$.



