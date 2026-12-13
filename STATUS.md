# Cold-Start Multi-Sensor Vehicle Association — Live Status Dashboard

**Updated:** 2026-12-12 | **Repo:** `https://github.com/Mastiff37/associator` (`main`, `/home/antigravity/Mastiff37/associator` in fresh cloud VMs) | **Mode:** 100% All-Null Cold-Start (Zero Oracle Seeds, Zero `clutter_shift`, Zero Sensor IDs, Zero Heuristics)

## Quick Navigation
- **[PROBLEM.md](PROBLEM.md)** — Core problem statement, success criteria, true constraints, and architectural freedom.
- **[AGENTS.md](AGENTS.md)** — Auto-loaded rules for remote agents & automations: lease conflict avoidance & persistence loop.
- **[STATUS.md](STATUS.md)** — This live 1-page dashboard: active checkpoints, 6-regime scorecard vs. goals, milestone status, safe next disjoint roots.
- **[HANDOFF.md](HANDOFF.md)** — Complete cross-agent onboarding & playbook: hard anti-cheating constraints, 60s verification commands, architecture guide, negative ablations, next experiments, outgoing checklist.
- **[PROJECT.md](PROJECT.md)** — Authoritative system architecture, exact module interface contracts, disjoint root policy, and workspace file map.
- **[EXPERIMENTS.md](EXPERIMENTS.md)** — Strictly **append-only** scientific experiment log (`Entry 001`–`Entry 007`) with full frozen held-out RTS tables and negative results.
- **[README.md](README.md)** / **[ADDON_README.md](ADDON_README.md)** — Shipped read-only legacy seeded-repair (`baseline.pt`) provenance *(collapses to `0/3` cars under all-null cold start; do not modify)*.

## Active Production Checkpoints (100% Cold-Start)
- **Phase 1 (Pure-ML `(t, z, J, valid)` Only):** `runs/cold_start_phase1d_v3c/best.pt` — `TraceSlotAssociatorV3`, step `540` (`2,160` scenes, root `99031`), `248,978` params, `time_basis=3` Fourier slot queries, 5 active slots (`[0, 2, 3, 5, 7]`), SHA-256 `9c52982a2273ce2ddac54daf504135bdb95bd4d874db19cec292b774e283cc69`.
- **Phase 2 (Closed-Loop Robust KF / LOO-RTS Refiner):** `runs/cold_start_phase2d/best.pt` — `ClosedLoopKFRefiner`, step `240` (`960` scenes, root `110031`), `50,161` params, 6-pass annealed contamination `[0.30, 0.22, 0.15, 0.10, 0.06, 0.04]`, `pass_cond=True`, `kin_slot=True`, SHA-256 `6bec09e4c34183468477f5e16d7a81c2a403f1a11822974f5cefd46aee7f811b`.
- **Active In-Progress Run:** None (ready to start Priority 1 on fresh root `99041` / `110041`).
- **Verified Invariants:** `cold_start/test_*.py` **33/33 PASS** · `raw_operator/test_*.py` **89/89 PASS** · Protected manifest **99/99 intact** · Empty scenes **`48/48` (100% clean)** · Oscillation audit **`0/16` persistent 2-cycles**.

## Campaign Goals vs. Frozen 6-Regime Held-Out Scorecard (`Phase 1D V3c` → `Phase 2D`)
**Campaign Targets (all 6 frozen held-out regimes):** Purity **`> 90%`** · Car Coverage **`> 95%`** · Median Car RTS RMS **`≤ 2–3×` oracle** · Empty Scenes **`100%` clean (`0` FP)** · Clean visual 2D RTS tracks.

| Held-Out Regime (Frozen Root, Scenes) | Cars Cov | Epoch Cov | Purity | Real Acc | Clutter FP | Empty Clean | Frags | Med Car RMS (Oracle, Ratio) | Target Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **3WAY 0–3 Fixed-$J$** (`77003`, 48) | **69/72 (95.8%)** | 95.8% | 85.7% | 88.6% | 18.6% | **12/12** | 4 | **0.00459** (0.00308, **1.49×**) | **COV + RMS + EMPTY MET** (Pur ~4.3 pp shy) |
| **3WAY 0–3 Vary-$J$** (`77004`, 24) | **35/36 (97.2%)** | 97.1% | 86.3% | 88.8% | 20.3% | **6/6** | 1 | **0.00719** (0.00332, **2.17×**) | **COV + RMS + EMPTY MET** (Pur ~3.7 pp shy) |
| **MKV5 0–3 Fixed-$J$** (`88003`, 48) | **72/72 (100.0%)** | **99.8%** | **91.1%** | **94.0%** | 21.2% | **12/12** | 2 | **0.00529** (0.00343, **1.55×**) | **ALL TARGETS MET** |
| **MKV5 0–3 Vary-$J$** (`88004`, 24) | **35/36 (97.2%)** | 96.4% | 83.1% | 85.3% | 21.8% | **6/6** | 3 | 0.02454 (0.00325, 7.55×) | **COV + EMPTY MET** (Pur & RMS gap) |
| **MKV5 0–6 Fixed-$J$** (`99003`, 56) | 151/168 (89.9%) | 88.8% | 74.0% | 71.8% | 25.2% | **8/8** | 22 | 0.11108 (0.00304, 36.5×) | **0–4 CARS 100% COV**, 5–6 cars gap |
| **MKV5 0–6 Vary-$J$** (`99004`, 28) | 77/84 (91.7%) | 89.8% | 74.9% | 71.8% | 28.5% | **4/4** | 8 | 0.05980 (0.00282, 21.2×) | **COV ~92%**, RMS & Pur gap on 5–6 cars |

### `MKV5 0–6 Fixed-J` (`99003`) Per-Car-Count Summary
| `n_cars` | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cars Cov** | — (`8/8` clean) | **8/8 (100%)** | **16/16 (100%)** | **24/24 (100%)** | **32/32 (100%)** | 32/40 (80.0%) | 39/48 (81.2%) |
| **Pur / Med Ratio** | `0.0%` FP | **91.2%** / **1.20×** | 89.4% / **1.75×** | 87.4% / **1.36×** | 74.8% / 49.1× | 65.5% / 80.2× | 61.9% / 71.2× |

## Milestone Progress
| Milestone | Scope | Checkpoint / Deliverable | Status |
| --- | --- | --- | --- |
| **M1** | Disjoint roots (`0–6`), generalized RTS harness, 12-color plotting, `EXPERIMENTS.md` | `roots.py`, `eval_harness.py`, `plot_checkin.py`, `test_infra_0_6.py` (13/13) | **COMPLETED** |
| **M2** | Phase 1C/V3b Pure-ML 12-slot `0–6` car associator (`V3a` collapse fixed in `V3b`) | `runs/cold_start_phase1c_v3b/best.pt` (step 825) | **COMPLETED** |
| **M3** | Fast analytical vectorized Singer/OU robust bidir KF + Fraser-Potter LOO-RTS | `cold_start/robust_kf_evidence.py` (`<1e-12` vs `expm`, `724 ms` 6-car) | **COMPLETED** |
| **M4** | Phase 2A (`c=0.20`) & Phase 2B (5-pass annealed `[0.30..0.05]`) Closed-Loop Refiner | `runs/cold_start_phase2_annealed/best.pt` (step 170) | **COMPLETED** |
| **M3B** | Phase 1D V3c (Slot 0 wake-up + `time_basis=3`) & Phase 2D (6-pass + `pass_cond` + `kin_slot`) | `runs/cold_start_phase1d_v3c/best.pt` + `runs/cold_start_phase2d/best.pt` | **COMPLETED** |
| **M4B** | Phase 1E (`V3d` on `99051`) + Phase 2E-v2 (`ClosedLoopKFRefinerV2` on `110051`) | `runs/cold_start_phase1e_v3d/best.pt` + `runs/cold_start_phase2e_v2/best.pt` (`step=175`, `dev=9.3375`) | **COMPLETED (Plateaued `0.68–0.85` pur; superseded by M4C)** |
| **M4C** | Phase 2F (`ClosedLoopKFRefinerV3`, `110071`): clutter-anchored multi-orphan birth, coherent directional KF, `dup_dom` | `cold_start/phase2f_refiner.py` + `train_phase2f.py` (`runs/cold_start_phase2f_v2`, `110071` `step=113`) | **EXPLORED (ablation `clutter=0.42` vs `0.55`)** |
| **M4D** | Phase 1F (`V3e` on `99061`: live-slot orthogonal wake-up + `prop_attn` supervision) | `cold_start/train_v3e.py` (`runs/cold_start_phase1f`, `99061` `step=84`) | **EXPLORED (marginal `prop_top15`; `V3d` remains best Phase 1)** |
| **M4E** | Phase 2G (`ClosedLoopKFRefinerV2Plus` on `110081`, warm-started from `P2E-v2 best.pt`): localized birth anchor + coherent dir selector + 8p | `cold_start/phase2g_refiner.py` + `train_phase2g.py` (`runs/cold_start_phase2g`, `110081` allocated) | **IN PROGRESS** |
| **E2E / M5** | Opaque-box Tiers 1–4 + Tier 5 adversarial audit & whole-project sign-off | `protected_manifest.json` + `tier1_features.py` (Tiers 2–4 pending) | **PARTIAL / PLANNED** |

## Disjoint Root Quick-Box (NEVER Reuse or Overlap Roots!)
- **FROZEN Test Roots (read-only eval ONLY):** `77003` (3WAY Fix), `77004` (3WAY Vary-J), `88003` (MKV5 0–3 Fix), `88004` (MKV5 0–3 Vary-J), `99003` (MKV5 0–6 Fix), `99004` (MKV5 0–6 Vary-J).
- **Dev / Plot Roots (non-training ONLY):** `77002`, `88002`, `99002`, `99005` (plots), `110002` (Phase 2 dev).
- **SPENT / ALLOCATED Train Roots (DO NOT reuse):** `77001`, `88001`, `99001` (`V3a`), `99011` (`V3b`), `99021` (`P1D-a`), `99031` (`V3c`), `99041` (`V4` 191-step exploration), `99051` (`V3d` Phase 1E), `99061` (`V3e` 84-step exploration), `110001` (`P2A`), `110011` (`P2B`), `110021` (`P2C`), `110031` (`P2D`), `110041` (`P2E` 116-step `cscale=1.5` ablation), `110051` (`P2E-v2`, 175 steps), `110061` (`P2F-v1` 50-step ablation), `110071` (`P2F-v2` 113-step ablation), `110081` (**ALLOCATED**: `P2G`, `runs/cold_start_phase2g`).
- **NEXT Safe Fresh Train Roots:** **`110091`** (`allocate_branch_root(110001, 9)`) for Phase 2 · **`99071`** (`allocate_branch_root(99001, 7)`) if another Phase 1 branch is ever needed.

## Top 3 Next Priorities *(Full Details & CLI Commands in [HANDOFF.md §7](HANDOFF.md))*
1. **Wake Slots 6–7 in Phase 1E (`root 99041`):** Phase 1D V3c currently uses 5/12 slots (`[0, 2, 3, 5, 7]`), capping initial 6-car separation at 5 slots (`60.4%` cov / `37.9%` pur on `n=6`).
2. **Untangle the `t=0..15s` Origin Crossing Knot & Lift Purity `>90%`:** Visual plots show tracks lock at `1.0×` oracle for `t > 15s` while swapping in the tight `(0,0)` spawn knot; sharpen backward-pass anchoring & late-pass glint calibration (no heuristics/exclusion losses).
3. **Train Phase 2E (`root 110041`) & Close All 6 Held-Out Regimes Above Target:** Verify `>90%` purity, `>95%` car cov, `≤2–3×` oracle med RMS, log `EXPERIMENTS.md`, save fresh plots, then harden M5/E2E & `10k` / multi-R scaling.
