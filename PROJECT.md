# Project: Cold-Start Fully ML Multi-Sensor Vehicle Measurement Association (0–6 Cars + Phase 2 Robust KF/RTS)

> **Live Status & Onboarding:** See **[STATUS.md](STATUS.md)** for the 1-page scorecard and active checkpoints, **[HANDOFF.md](HANDOFF.md)** for reproduction commands and next experiments, and **[EXPERIMENTS.md](EXPERIMENTS.md)** for the append-only experiment log.

## Architecture
Two-phase, 100% cold-start (all-null initialization, zero oracle seeds, zero `clutter_shift`, zero sensor IDs, zero hand-coded association heuristics, zero truth leakage) multi-sensor, multi-target measurement association system scaling to **0–6 cars (`num_slots = 12`)** across fixed-$J$ and varying-$J$ regimes while preserving `threeway_scene` (0–3 cars) as a benchmark:

```
Raw Unassigned Reports (t, z, J, valid)  [ALL-NULL START]
  │
  ▼
[Phase 1D/V3c: TraceSlotAssociatorV3]  (cold_start/model_v3.py)
  - Pure (t, z, J, valid) ONLY — no KF, no R, no MOTION, no explicit x(t)
  - Canonical sign/row-order-invariant geometry (p = J^+ z, P = J^+ J)
  - Hybrid global analytical bias + sparse |dt|<=6.0s 18-ch glint MLP (250*r_ij)
  - 12 iterative competitive slots with 3-basis Fourier time-modulated queries
    (u, sin(pi*u), cos(pi*u)) + slot self-attention + learned prop_attn [Hp, N, N]
  - Outputs: logits_p1 [N, 13], h [N, D], prop_attn [Hp, N, N], real_logit, aff_emb
  │
  ▼  (Outer Closed-Loop "Try-and-Check" Refinement: 6 annealed passes [0.30..0.04])
┌────────────────────────────────────────────────────────────────────────────┐
│ [Phase 2A: Robust Bidirectional KF + Two-Filter LOO-RTS]                   │
│   (cold_start/robust_kf_evidence.py)                                       │
│   - Allowed inputs ONLY: (t, z, J, valid), per-report sigmas (R), generic  │
│     motion prior (MOTION on threeway, MARKOV_EVAL_MOTION on markov5),      │
│     current probs_{m-1} [N, 13]                                            │
│   - Vectorized closed-form analytical Singer/OU (F, Q) (<1e-12 vs expm)    │
│   - Commutative simultaneous equal-time bin updates (contamination > 0,    │
│     confidence-weighted argmax w = p_argmax^gamma) -> 100% perm-equiv      │
│   - Fraser-Potter LOO-RTS smoother + NIS + seam divergence d^2_fb + E_ss   │
│   - Outputs: E_pair [N, K, 16], E_slot [K, 6], E_slot_kin [K, 2],          │
│     E_ss [K, K, 4], raw LOO diagnostics                                    │
│   │                                                                        │
│   ▼                                                                        │
│ [Phase 2D: ClosedLoopKFRefiner]  (cold_start/phase2_refiner.py)            │
│   - Pure ML, sign-flip invariant, report & slot permutation equivariant    │
│   - Active + orphan birth + P1 residual orphan + E_slot_kin + pass_cond    │
│   - Edge-biased KxK slot self-attn on E_ss + per-(report, slot) fusion     │
│   - Reused prop_attn belief propagation + NIS/LLR clutter head + keep/edit │
│   - Outputs: logits_m [N, 13], mem_m [N, 4]                                │
└────────────────────────────────────────────────────────────────────────────┘
  │
  ▼
[Official RTS Evaluation & Visual Check-In]
  - cold_start/eval_harness.py (exact parity with raw_operator/tracklet_rms.py)
  - cold_start/plot_checkin.py (12-color palette, *_measurements.png & *_tracks.png)
  - Append-only EXPERIMENTS.md & brain check-in artifacts
```

## Hard Constraints & Success Targets
- **Read-Only Protected Files**: NEVER modify `raw_operator/*`, `baseline.pt`, `motion_family/*` (99 files pinned in `cold_start/e2e_tests/protected_manifest.json`), `README.md`, or `ADDON_README.md`. All new code under `cold_start/`, outputs under `runs/`.
- **Environment & Hardware**: `/home/antigravity/vehicle_association_minimal/.venv/bin/python` with `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg`. 1 vCPU, 7.8 GiB RAM, ~600 s command timeout -> atomic resumable checkpoints (`resume.pt` + `best.pt`) and ≤7.5-minute chunks.
- **Invariances & Zero-Leakage**:
  - Phase 1: Pure `(t, z, J, valid)` ONLY. Row sign-flip invariant `(z, J) -> (-z, -J)`, report permutation equivariant, slot permutation equivariant.
  - Phase 2: Allowed ONLY `(t, z, J, valid)`, `sigmas` (`R`), generic motion prior (`MOTION` / `MARKOV_EVAL_MOTION`), and cold-start Phase 1 outputs. Strictly ZERO `clutter_shift`, ZERO oracle seeds, ZERO sensor IDs (`info['view']`), ZERO truth leakage, ZERO hand-coded gating/association heuristics. Strict zero self-leakage (leave-one-epoch-out), row sign-flip invariant, report permutation equivariant (including equal-time ties), slot permutation equivariant.
- **On-the-Fly Training & Disjoint Roots**: 100% brand-new scenes generated on the fly during training; zero overlap between train, dev, and held-out test roots.
- **Success Targets** (on held-out `threeway_scene` 0–3 fixed/varying-$J$ AND `markov5` 0–3 & 0–6 fixed/varying-$J$):
  - **>90% purity**
  - **>95% car coverage**
  - **Median car RTS RMS within 2–3× of oracle**
  - **Clean empty scenes** (0-car scenes have clean rejection)
  - **Visually clean 2D RTS tracks** saved to `/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/33fbc9b9-532a-4f47-9d06-9065bcb9472a/` with user-facing markdown check-in artifact and append-only `EXPERIMENTS.md`.

## Disjoint Root Allocation Map (Zero Overlap via `sensor_scene.draw`)
| Root | Domain(s) | Purpose | Car Range | Count / Status |
|---:|---:|---|---:|---|
| `77001` | `1` | Legacy Phase 1 V1 train (`threeway` fixed-$J$) | 0–3 | 2,400 scenes (**Spent/Archived**) |
| `77002` | `7` | Dev `threeway` fixed-$J$ | 0–3 | 24 (Dev) |
| `77003` | `7` | **Held-Out Test `threeway` fixed-$J$** | 0–3 | 48 (**FROZEN**) |
| `77004` | `7` | **Held-Out Test `threeway` varying-$J$** | 0–3 | 24 (**FROZEN**) |
| `88001` | `1` | Legacy Phase 1B V2 train (mixed 0–3) | 0–3 | 3,528 scenes (**Spent/Archived**) |
| `88002` | `7` | Dev `markov5` fixed-$J$ | 0–3 | 24 (Dev) |
| `88003` | `7` | **Held-Out Test `markov5` fixed-$J$** | 0–3 | 48 (**FROZEN**) |
| `88004` | `7` | **Held-Out Test `markov5` varying-$J$** | 0–3 | 24 (**FROZEN**) |
| `99001` | `1..4` | Phase 1C V3a negative ablation (train base root) | 0–3 / 0–6 | 752 scenes (**Spent**) |
| `99011` | `1..4` | Phase 1C V3b train (`allocate_branch_root(99001, 1)`) | 0–3 / 0–6 | 3,600 scenes (**Spent**) |
| `99021` | `1..4` | Phase 1D-a negative ablation (`branch 2`) | 0–3 / 0–6 | 436 scenes (**Spent**) |
| `99031` | `1..4` | **Phase 1D V3c active train (`branch 3`)** | 0–3 / 0–6 | 2,400 scenes (**Spent — Active P1**) |
| `99041` | `1..4` | **Next Phase 1E safe branch root (`branch 4`)** | 0–3 / 0–6 | **AVAILABLE NEXT** |
| `99002` | `7, 8` | Phase 1C/1D Dev `markov5` (0–6 fixed & vary-J) | 0–6 | 28 each (4×7) (Dev) |
| `99003` | `7` | **Held-Out Test `markov5` fixed-$J$ (0–6)** | 0–6 | 56 (8×7) (**FROZEN**) |
| `99004` | `7` | **Held-Out Test `markov5` varying-$J$ (0–6)** | 0–6 | 28 (4×7) (**FROZEN**) |
| `99005` | `10` | **Plot-only scene selection (0–6)** | 0–6 | Plot only |
| `110001` | `1..4` | Phase 2A Refiner train (base root) | 0–3 / 0–6 | 2,400 scenes (**Spent**) |
| `110011` | `1..4` | Phase 2B 5-pass annealed train (`branch 1`) | 0–3 / 0–6 | 1,364 scenes (**Spent**) |
| `110021` | `1..4` | Phase 2C negative ablation (`branch 2`) | 0–3 / 0–6 | 672 scenes (**Spent**) |
| `110031` | `1..4` | **Phase 2D active train (`branch 3`)** | 0–3 / 0–6 | 1,440 scenes (**Spent — Active P2**) |
| `110041` | `1..4` | **Next Phase 2E safe branch root (`branch 4`)** | 0–3 / 0–6 | **AVAILABLE NEXT** |
| `110002` | `7, 8, 9` | **Phase 2 Dev Bank** | 0–3 / 0–6 | 24 / 28 / 28 (Dev) |

## Feature Inventory
Every feature is mapped to a milestone:

| # | Feature | Description | Milestone |
|---|---|---|---|
| F1 | Disjoint Root Registry & 0–6 Car Scene/Bank Builders | Canonical disjoint root map (`77xxx`/`88xxx`/`99xxx`/`110xxx`), `allocate_branch_root`, balanced `n_cars=0..6` `markov5` & `threeway` fixed/varying-$J$ builders, monotonic `sample_training_scene` | M1 |
| F2 | Generalized 0–6 Car RTS Evaluation Harness | `cold_start/eval_harness.py` matching `tracklet_rms.py` with dynamic `by_n` (`0..max_cars`), full RTS metrics, `dev_score`, Markdown & JSON export | M1 |
| F3 | 12-Color Visual Check-In Plotter & Append-Only `EXPERIMENTS.md` | `cold_start/plot_checkin.py` (`COLORS_12`), 2-col/3-col `*_measurements.png` & `*_tracks.png` for 0–6 cars, check-in artifact helper, `EXPERIMENTS.md` | M1 |
| F4 | Phase 1C/1D Pure-ML Cold-Start Model (`num_slots=12`) | `cold_start/model_v3.py` (`TraceSlotAssociatorV3`): pure `(t,z,J,valid)`, hybrid global bias + sparse `|dt|<=6s` 18-ch glint MLP, 12-slot `time_basis=3` Fourier queries, `prop_attn` | M2 / M3B |
| F5 | Phase 1 Resumable 0–6 Training, Held-Out Eval & Check-In | `cold_start/train_v3.py`, `cold_start/eval_v3.py`, `runs/cold_start_phase1c_v3b/` & `runs/cold_start_phase1d_v3c/`, 6-regime held-out receipts | M2 / M3B |
| F6 | Fast Analytical Vectorized Robust Bidirectional KF + LOO-RTS | `cold_start/robust_kf_evidence.py`: closed-form Singer/OU (`<1e-12`), commutative bin updates (`contamination > 0`, `conf_argmax`), LOO-RTS + `E_slot_kin` + `E_ss` | M3 |
| F7 | Phase 2 Closed-Loop "Try-and-Check" Refiner & Pipeline | `cold_start/phase2_refiner.py`: `ClosedLoopKFRefiner` (`pass_cond`, `kin_slot`, `K×K` self-attn, `prop_attn` propagation, keep/edit gate) + `run_cold_start_pipeline` | M4 / M3B |
| F8 | Phase 2 Multi-Pass Annealed Training & Target Campaign | `cold_start/train_phase2.py`, `cold_start/eval_phase2.py`, `runs/cold_start_phase2*` -> next **M4B** (`99041`/`110041`) to clear `>90%` purity across all 6 regimes | M4 / M3B / M4B |
| F9 | Read-Only Integrity, 4-Tier Opaque-Box E2E & Adversarial Audit | `cold_start/e2e_tests/protected_manifest.json` (99/99 verified), `tier1_features.py` (Tier 2–4 & Tier 5 pending) | M5 |

## Milestones
| # | Name | Scope | Dependencies | Status |
|---|---|---|---|---|
| **M1** | Infrastructure, Eval Harness, Plotting & `EXPERIMENTS.md` | F1, F2, F3 (`roots.py`, `eval_harness.py`, `plot_checkin.py`, `test_infra_0_6.py` 13/13 PASS) | none | **COMPLETED** |
| **M2** | Phase 1C/V3b Pure-ML (`num_slots=12`, 0–6 Cars) | F4, F5 (`model_v3.py`, `train_v3.py`, `eval_v3.py`, `runs/cold_start_phase1c_v3b/best.pt`) | M1 | **COMPLETED** |
| **M3** | Phase 2A Analytical Robust Bidirectional KF + LOO-RTS | F6 (`robust_kf_evidence.py`, `<1e-12` vs `expm`, `724 ms` 6-car) | none | **COMPLETED** |
| **M4** | Phase 2A/2B Closed-Loop Refiner & 5-Pass Annealed Schedule | F7, F8 (`phase2_refiner.py`, `train_phase2.py`, `eval_phase2.py`, `runs/cold_start_phase2_annealed/best.pt`) | M1, M2, M3 | **COMPLETED** |
| **M3B** | Phase 1D V3c (Slot 0 + `time_basis=3`) & Phase 2D (6-Pass + `pass_cond` + `kin_slot`) | `runs/cold_start_phase1d_v3c/best.pt` + `runs/cold_start_phase2d/best.pt` (`MKV5 0-3 Fix` **all targets met**) | M4 | **COMPLETED** |
| **M4B** | Wake Slots 6–7 in Phase 1E & Untangle `t=0..15s` Origin Knot | Next push on `99041` / `110041` for `>90%` purity & `≤2–3×` RMS across all 6 regimes | M3B | **NEXT** |
| **E2E** | E2E Testing Track | `TEST_INFRA.md`, `protected_manifest.json` (99/99), `helpers.py`, `tier1_features.py` (`tier2..4` & `run_e2e.py` pending) | none | **PARTIAL** |
| **M5** | Final Milestone: E2E Tiers 1–4 + Tier 5 Adversarial Audit | Full opaque-box verification + adversarial hardening + `10k`/multi-$R$ scaling | M4B, E2E | **PLANNED** |

## Interface Contracts

### 1. `cold_start/roots.py` ↔ All Modules
- Frozen, dev, plot & base train constants:
  - `DEV_THREEWAY_ROOT = 77002`, `TEST_THREEWAY_FIXED_ROOT = 77003`, `TEST_THREEWAY_VARYJ_ROOT = 77004`
  - `DEV_MARKOV03_ROOT = 88002`, `TEST_MARKOV03_FIXED_ROOT = 88003`, `TEST_MARKOV03_VARYJ_ROOT = 88004`
  - `TRAIN_PHASE1C_ROOT = 99001`, `DEV_MARKOV06_ROOT = 99002`, `TEST_MARKOV06_FIXED_ROOT = 99003`, `TEST_MARKOV06_VARYJ_ROOT = 99004`, `PLOT_MARKOV06_ROOT = 99005`
  - `TRAIN_PHASE2_ROOT = 110001`, `DEV_PHASE2_ROOT = 110002`
- Helpers: `decode_draw_seed`, `allocate_branch_root`, `validate_disjoint_root_specs`, `assert_disjoint_seeds`, `build_threeway_bank`, `build_markov_bank`, `sample_training_scene`.

### 2. `cold_start/eval_harness.py` ↔ Phase 1, Phase 2, E2E
- `evaluate_paths_with_motion(data, pred, oracle, motion) -> dict` (exact parity with `raw_operator/tracklet_rms.py`).
- `evaluate_predictions_bank(bank, predict_fn) -> dict` where `predict_fn(data, motion) -> np.ndarray[N]` (`-1` clutter, `0..num_slots-1` track slots). Returns `scenes`, `cars_covered`, `cars_total`, `car_coverage`, `epoch_coverage`, `purity`, `real_accuracy`, `real_assigned_rate`, `clutter_fp_rate`, `empty_clean`, `empty_total`, `empty_fp`, `fragments`, `flagged_cars`, `pooled_rts_rms`, `oracle_rts_rms`, `median_car_rms`, `oracle_median_rms`, `median_rms_ratio`, and `by_n`.
- `dev_score(summary) -> float` (bank-size invariant; rejects all-clutter collapse).

### 3. `cold_start/model_v3.py` (`TraceSlotAssociatorV3`) ↔ Phase 2, E2E
- Constructor: `TraceSlotAssociatorV3(state_dim=4, d_model=64, n_heads=4, n_layers=4, num_slots=12, slot_iters=5, prop_heads=6, window_s=6.0, d_aff=32, edge_hidden=20, time_basis=1, data_init_slots=False)`.
- `forward(raw, *, return_aux=False)`:
  - Input `raw = (t, rows, valid)` ONLY.
  - When `return_aux=False`, returns `logits: FloatTensor[N, num_slots + 1]`.
  - When `return_aux=True`, returns dict with `logits`, `iter_logits`, `h: FloatTensor[N, d_model]`, `prop_attn: FloatTensor[prop_heads, N, N]`, `real_logit`, `aff_emb`, `aff_scale`, `aff_bias`, `align_full`.
- `predict(raw) -> np.ndarray[N]` (int, `-1` clutter, `0..num_slots-1` slots).
- `load_phase1_checkpoint(path, device='cpu') -> (model, ckpt_meta)` (loads `TraceSlotAssociatorV3` fixed & `time_basis=3` variants, or legacy `TraceSlotAssociatorV2`).

### 4. `cold_start/robust_kf_evidence.py` ↔ Phase 2, E2E
- `singer_fq_batch(dts, tau, acc_sigma) -> (F, Q)` (analytical closed-form `< 1e-12` vs `VehicleMotion.transition`).
- `compute_robust_kf_evidence(reports, sigmas, probs, motion, *, contamination=0.15, weight_mode='conf_argmax', weight_gamma=1.0, w_min=0.05, clutter_scale=1.0) -> dict`:
  - Returns `E_pair: float32[N, K, 16]`, `E_slot: float32[K, 6]`, `E_slot_kin: float32[K, 2]`, `E_ss: float32[K, K, 4]`, plus raw float64/bool LOO diagnostic arrays (`llr_s`, `nis_s`, `unc_s`, `ok_s`, `llr_f`, `nis_f`, `unc_f`, `ok_f`, `llr_b`, `nis_b`, `unc_b`, `ok_b`, `d2_fb`).

### 5. `cold_start/phase2_refiner.py` ↔ Phase 2 Training/Eval, E2E
- `ClosedLoopKFRefiner(d_model=64, prop_heads=6, d_slot=48, slot_heads=4, pass_cond=False, kin_slot=False)`:
  - `step(h, logits_p1, prop_attn, logits_prev, mem_prev, kf_evidence, pass_ctx=None) -> (out_logits, mem_next)`
- `run_cold_start_pipeline(phase1_model, phase2_refiner, reports, raw, sigmas, motion, *, n_passes=3, kf_kwargs=None, contam_schedule=None, detach_phase1=True) -> dict(pred, logits, pass_preds, pass_logits)`
- `phase2_unrolled_loss(pass_logits, src, *, clutter_start=0.35, clutter_end=0.55) -> (total, metrics)`

### 6. `cold_start/plot_checkin.py` ↔ Eval & Check-Ins
- `COLORS_12`: 12 colorblind-safe hex colors.
- `plot_scene_checkin(data, pred, motion, out_prefix, title_prefix="", pred_phase1=None) -> (meas_path, tracks_path)`
- `write_checkin_artifact(artifact_path, title, summary_md, plot_paths)`

## Code Layout
```
/home/antigravity/vehicle_association_minimal/
├── baseline.pt                      # READ-ONLY shipped seeded baseline
├── raw_operator/                    # READ-ONLY shipped operator & RTS harness
├── motion_family/                   # READ-ONLY
├── README.md, ADDON_README.md       # READ-ONLY original bundle guides
├── STATUS.md                        # [NEW] Live 1-page scorecard & active checkpoints
├── HANDOFF.md                       # [NEW] Complete cross-agent onboarding & playbook
├── PROJECT.md                       # Living system architecture & interface contracts
├── TEST_INFRA.md                    # E2E Testing Track design
├── EXPERIMENTS.md                   # Append-only campaign experiment log (Entries 001–007)
├── cold_start/
│   ├── model.py, model_v2.py        # Legacy Phase 1 / 1B (0–3 cars)
│   ├── markov_scene.py              # 5-mode Markov simulator & MARKOV_EVAL_MOTION
│   ├── train.py, train_v2.py, eval_and_plot.py, eval_v2.py, diagnose_handoff_to_kf.py
│   ├── test_cold_start.py, test_model_v2.py
│   ├── roots.py, eval_harness.py, plot_checkin.py, test_infra_0_6.py  # [M1]
│   ├── model_v3.py, train_v3.py, eval_v3.py, test_model_v3.py         # [M2 / M3B]
│   ├── robust_kf_evidence.py                                          # [M3]
│   ├── phase2_refiner.py, train_phase2.py, eval_phase2.py, test_phase2.py  # [M4 / M3B]
│   └── e2e_tests/                   # [E2E] protected_manifest.json, helpers.py, tier1_features.py
└── runs/
    ├── cold_start_phase1/           # Historical Phase 1 V1
    ├── cold_start_phase1b/          # Historical Phase 1B V2
    ├── cold_start_phase1c/          # Negative ablation V3a (abandoned)
    ├── cold_start_phase1c_v3b/      # Superseded Phase 1C/V3b (root 99011)
    ├── cold_start_phase1d/          # Negative ablation data_init_slots (abandoned)
    ├── cold_start_phase1d_v3c/      # ACTIVE Phase 1D V3c (root 99031)
    ├── cold_start_phase2/           # Superseded Phase 2A (root 110001)
    ├── cold_start_phase2_annealed/  # Superseded Phase 2B (root 110011)
    ├── cold_start_phase2c/          # Negative ablation clutter_end=0.85 (abandoned)
    └── cold_start_phase2d/          # ACTIVE Phase 2D (root 110031)
```
