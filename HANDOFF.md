# Agent Handoff & Playbook — Cold-Start Multi-Sensor Vehicle Association

**Date:** 2026-12-12 | **Repo:** `https://github.com/Mastiff37/associator` (`main`, `/home/antigravity/Mastiff37/associator` in fresh cloud VMs; local devbox `/home/antigravity/vehicle_association_minimal`) | **Rules:** [AGENTS.md](AGENTS.md) | **Status Dashboard:** [STATUS.md](STATUS.md)

This document is the complete technical onboarding guide for any receiving agent (internal autonomous sessions or external collaborators such as Codex/Astra). It explains the active checkpoints, strict zero-leakage rules, exact reproduction commands, architecture, benchmark ledger, failed ablations not to repeat, next priorities, and outgoing handoff protocol.

---

## 1. Executive Overview & Recommended Checkpoints

The task is to partition unordered, multi-sensor batches of civilian vehicle linear measurements $z_i = J_i x_i + \varepsilon_i$ (where any single observation $J_i \in \mathbb{R}^{1 \times 4}$ or $m_i \times 4$ cannot localize a vehicle alone) into anonymous vehicle tracks and false alarms — starting from **100% cold-start (all-null, zero oracle seeds)**.

- **Why `baseline.pt` is NOT cold-start:** The shipped baseline ([baseline.pt](baseline.pt), [README.md](README.md)) requires forbidden 85–90%-accurate oracle-seeded partitions and `info["clutter_shift"]`; when initialized all-null on the quickcheck scene (`seed 987328041328375422107`), `baseline.pt` collapses completely to **`0/3` cars (0% coverage, 0% purity)**.
- **Active Cold-Start Two-Phase Architecture:**
  1. **Phase 1 — Pure-ML Cold-Start Associator:** `runs/cold_start_phase1d_v3c/best.pt` ([`TraceSlotAssociatorV3`](cold_start/model_v3.py), step `540`, `248,978` params, SHA-256 `9c52982a2273ce2ddac54daf504135bdb95bd4d874db19cec292b774e283cc69`). Takes raw `(t, z, J, valid)` **ONLY** and outputs soft 12-slot probabilities, report embeddings `h`, and learned propagation attention `prop_attn`.
  2. **Phase 2 — 6-Pass Closed-Loop Robust Bidirectional KF + LOO-RTS Neural Refiner:** `runs/cold_start_phase2d/best.pt` ([`ClosedLoopKFRefiner`](cold_start/phase2_refiner.py), step `240`, `50,161` params, SHA-256 `6bec09e4c34183468477f5e16d7a81c2a403f1a11822974f5cefd46aee7f811b`). Iterates 6 closed-loop try-and-check refinement passes on top of frozen Phase 1D V3c using annealed mixture contamination `[0.30, 0.22, 0.15, 0.10, 0.06, 0.04]`, pass-annealing conditioning, and kinematic slot health features (`E_slot_kin`).

| Role | Checkpoint Path | Step (Root) | Params | SHA-256 Digest |
|---|---|---:|---:|---|
| **Active Phase 1** | `runs/cold_start_phase1d_v3c/best.pt` | `540` (`99031`) | `248,978` | `9c52982a2273ce2ddac54daf504135bdb95bd4d874db19cec292b774e283cc69` |
| **Active Phase 2** | `runs/cold_start_phase2d/best.pt` | `240` (`110031`) | `50,161` | `6bec09e4c34183468477f5e16d7a81c2a403f1a11822974f5cefd46aee7f811b` |
| Prev Phase 2B | `runs/cold_start_phase2_annealed/best.pt` | `170` (`110011`) | `46,481` | `f3a1e03d541567e5eddc6a80d6fdccc8a7d4b8a5b630ae30aa81bb7c434efa84` |
| Prev Phase 2A | `runs/cold_start_phase2/best.pt` | `600` (`110001`) | `46,481` | `875430cbb9d225ae1016d40cb6c9a37be6f703cd0817506667f32ddf1b3d7ff4` |
| Prev Phase 1C/V3b | `runs/cold_start_phase1c_v3b/best.pt` | `825` (`99011`) | `240,658` | `0eb06fbd3f2fcca3b5f0f99fe9e4181a99c6e719a801081479e1d7c25fa4600b` |

---

## 2. Non-Negotiable Rules & Anti-Cheating Guardrails

1. **100% Cold-Start & Zero Forbidden Inputs:**
   - **NEVER** pass oracle seeds, corrupted truth partitions, `info["clutter_shift"]`, `info["view"]` (sensor IDs), truth flags, or map/route hints to inference or Phase 2 scoring.
   - **NEVER** add hand-coded gating thresholds, pair-stitching rules, sequential greedy track assignment, or hand-crafted mutual-exclusion conflict loss terms. All conflict resolution must happen via learned slot-equivariant message passing or learned neural refinement over KF evidence.
2. **Strict Phase Separation:**
   - **Phase 1 (`TraceSlotAssociatorV3`) Allowed Inputs:** Raw packed `(t, rows, valid)` **ONLY** — zero KF, zero `R` (`sigmas`), zero `MOTION`, zero explicit state estimate $x(t)$ or curve regression inside Phase 1.
   - **Phase 2 (`robust_kf_evidence.py` + `ClosedLoopKFRefiner`) Allowed Inputs:** Raw `(t, z, J, valid)`, per-report measurement `sigmas` (`R`), generic approximate motion prior (`MOTION` on `threeway_scene`, deliberately mismatched `MARKOV_EVAL_MOTION` on `markov5`), and live cold-start Phase 1 outputs. **Strict Leave-One-Epoch-Out (LOO-RTS):** never let report $i$'s own observation leak into its LOO-RTS score.
3. **Mathematical Symmetries (All Unit-Tested):**
   - **Row sign-flip invariance:** `(z, J) -> (-z, -J)` per measurement row leaves logits identical (`< 1e-4`).
   - **Report permutation equivariance:** Reordering reports — **including equal-time 0.25 s clock ties under `contamination > 0`** — produces identically permuted outputs (`< 1e-4`).
   - **Slot permutation equivariance:** Permuting the `K = 12` anonymous track slots produces identically permuted track logits and identical clutter logit.
4. **Protected Read-Only Files & Data Hygiene:**
   - **NEVER** modify `raw_operator/*`, `baseline.pt`, `motion_family/*` (99 files pinned in `cold_start/e2e_tests/protected_manifest.json`), `README.md`, or `ADDON_README.md`.
   - **NEVER** repeat training scenes or overlap training roots with dev or frozen test roots (`77003, 77004, 88003, 88004, 99003, 99004`). Put all new code in `cold_start/` and outputs in new `runs/` directories.
5. **Compute Environment & Resumable Chunking:**
   - The VM has **1 vCPU, 7.8 GiB RAM**, and a ~`600 s` (`10 min`) command timeout. The repo is tracked on GitHub at `https://github.com/Mastiff37/associator.git` (branch `main`). Because each new Remote Agent / Automation session boots a fresh cloud VM, commit and `git push origin main` after every completed training chunk and milestone.
   - **Always** use `.venv/bin/python` with `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg` and keep training runs in `--max-minutes 6.5` to `7.2` chunks using atomic `resume.pt` / `best.pt`.

---

## 3. 60-Second Verification & Reproduction Commands

Always run from the repository root (`/home/antigravity/Mastiff37/associator` in fresh Project cloud VMs, or `/home/antigravity/vehicle_association_minimal` on the original devbox):

### A. Environment, Protected Manifest (99/99), & Shipped Smoke Check
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
.venv/bin/python - <<'EOF'
import hashlib, json
from pathlib import Path
man = json.loads(Path("cold_start/e2e_tests/protected_manifest.json").read_text())
files = man.get("files", man)
bad = [k for k, v in files.items() if hashlib.sha256(Path(k).read_bytes()).hexdigest() != (v["sha256"] if isinstance(v, dict) else v)]
print(f"Protected files intact: {len(files) - len(bad)}/{len(files)}")
assert not bad, bad
EOF
```

### B. Full Unit Test Suites (`cold_start` 33 tests + `raw_operator` 89 tests)
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
.venv/bin/python -m unittest discover -s cold_start -p "test_*.py" -v
.venv/bin/python -m unittest discover -s raw_operator -p "test_*.py"
```

### C. Reproduce 6-Regime Frozen Held-Out Evals (Phase 1D & Phase 2D)
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
# Phase 1D V3c standalone (writes eval_summary.json + 2-col plots):
.venv/bin/python cold_start/eval_v3.py runs/cold_start_phase1d_v3c/best.pt /tmp/repro_p1d

# Phase 2D full pipeline (writes eval_summary.json + 6-pass oscillation audit + 3-col plots):
.venv/bin/python cold_start/eval_phase2.py runs/cold_start_phase2d/best.pt /tmp/repro_p2d
```

### D. Launch / Resume Training on a Fresh Branch Root
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
# Example Phase 1E branch (fresh disjoint root 99041, warm-started from Phase 1D V3c):
.venv/bin/python cold_start/train_v3.py \
  --out runs/cold_start_phase1e --root 99041 \
  --warm-start runs/cold_start_phase1d_v3c/best.pt \
  --time-basis 3 --high-car-focus --steps 600 --accum 4 --lr 6e-4 --eval-every 60 --max-minutes 6.5

# Example Phase 2E branch (fresh disjoint root 110041, warm-started from Phase 2D):
.venv/bin/python cold_start/train_phase2.py \
  --phase1 runs/cold_start_phase1e/best.pt \
  --warm-start runs/cold_start_phase2d/best.pt \
  --out runs/cold_start_phase2e --root 110041 \
  --d-slot 48 --pass-cond --kin-slot \
  --contam-schedule 0.30,0.22,0.15,0.10,0.06,0.04 \
  --steps 360 --accum 4 --lr 6e-4 --eval-every 60 --max-minutes 6.5
```
*Note: Re-running the exact same `--out` command automatically resumes from `resume.pt` cleanly at the saved step & LR schedule.*

---

## 4. Architecture & Dataflow Reference

1. **Simulators & Generic Motion Priors (`threeway_scene.py`, `cold_start/markov_scene.py`):**
   - `threeway_scene`: 0–3 cars, 2–4 fixed or slowly drifting (`varying_j`, `drift_rad=0.35`) linear sensors on a quantized 0.25 s clock; truth follows Ornstein-Uhlenbeck acceleration (`MOTION`, `tau=7.0, acc_sigma=0.0016`); sensor noise `SD=0.004`, near-car glint `SD=0.018` + broad $\mathcal{N}(0, 1)$ clutter.
   - `markov_scene`: 0–6 cars switching across 5 realistic ground-vehicle modes (`cruise`, `accel`, `decel` with positive speed floor `V_MIN=0.008` and no full stops, constant-rate `left_turn` / `right_turn`). Each `(sensor, target)` pair draws an **independent continuous asynchronous schedule** (so reports across cars do not align on quantized ticks). RTS & Phase 2 receive only a deliberately **mismatched** generic Singer prior `MARKOV_EVAL_MOTION = VehicleMotion(tau=4.0, acceleration_sigma=0.0045)`.
2. **Phase 1 Encoder & Slot Associator (`cold_start/model_v3.py`, `TraceSlotAssociatorV3`):**
   - Computes exact sign- and row-order-invariant canonical hyperplane features ([`canonical_geometry`](cold_start/model.py#L28)): $p_i = J_i^+ z_i$, projector $P_i = J_i^+ J_i$.
   - Hybrid **global + local relational encoder**: lightweight 4-term analytical bias across all pairs `[align, log1p(|dt|)/4, |dt|/50, 1]` + sparse `|dt| <= 6.0 s` 18-channel nonlinear edge MLP (including `log1p(250 * r_ij)` to resolve `0.004` true noise vs `0.018` glint), scattered into `[total_h, N, N]` for fast CPU BLAS GEMM attention.
   - **12 iterative competitive slots** with 3-basis Fourier time-modulated queries `q + u*q_u + sin(πu)*q_s + cos(πu)*q_c` (`time_basis=3` in V3c), slot self-attention, and learned multi-head propagation `prop_attn` (reused in Phase 2). Balanced loss: Hungarian CE + Soft Dice (`clutter_weight=0.30, real_weight=0.35`) + real-vs-clutter BCE + anchor-subsampled within/cross-view affinity BCE.
3. **Phase 2A Fast Analytical Robust Bidirectional KF + LOO-RTS (`cold_start/robust_kf_evidence.py`):**
   - Exact closed-form Singer/OU `(F, Q)` transition matching `VehicleMotion.transition` to `< 1e-12` (`5.25×` faster than `matrix_exp`).
   - Commutative simultaneous equal-time bin updates using confidence-weighted argmax (`weight_mode='conf_argmax'`, zero self-leakage, zero tie-order dependence) and **Mixture Contamination** (`contamination > 0`) so swapped segments or outliers are down-weighted instead of poisoning the KF trajectory.
   - Vectorized Fraser-Potter two-filter **LOO-RTS** smoother with two-stage Cholesky PSD guard, emitting compressed features `E_pair [N, K, 16]`, `E_slot [K, 6]`, **`E_slot_kin [K, 2]`** (normalized RMS acceleration & velocity per slot to spot swapped chimeras), and `E_ss [K, K, 4]` (smooth match, forward-to-backward/backward-to-forward stitch, interval IoU). Worst-case 6-car (`N=956`, 12 slots) runs in `724 ms` on 1 CPU thread.
4. **Phase 2B/2D Closed-Loop Refiner (`cold_start/phase2_refiner.py`, `ClosedLoopKFRefiner`):**
   - Runs 6 passes with annealed contamination `[0.30, 0.22, 0.15, 0.10, 0.06, 0.04]`.
   - Encodes active slot state + global orphan vector + slot-specific Phase 1 residual orphan pull + `E_slot` + `E_slot_kin` + pass annealing context `[pass_frac, log(contam)]`, refines `K×K` slots via `E_ss`-biased self-attention, scores per-(report, slot) track edits & dedicated NIS/LLR clutter head (zero `clutter_shift`), propagates over `prop_attn`, and stabilizes multi-pass edits via a recurrent keep/edit gate (`mem [N, 4]`). Supervised by balanced `phase2_unrolled_loss` (`clutter_start=0.35 -> clutter_end=0.55`).

---

## 5. Benchmarks, Checkpoint Ledger & Disjoint Root Registry

### A. Frozen 6-Regime Held-Out Campaign Progression (Cov% / Pur% / Med Car RMS Ratio vs. Oracle)

| Stage (Phase 1 → Phase 2) | 3WAY Fix (`77003`) | 3WAY Vary-$J$ (`77004`) | MKV5 0–3 Fix (`88003`) | MKV5 0–3 Vary-$J$ (`88004`) | MKV5 0–6 Fix (`99003`) | MKV5 0–6 Vary-$J$ (`99004`) | Empty (`48`) |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| **P1C V3b** *(pure ML)* | 91.7 / 62.7 / 99.8× | 97.2 / 65.7 / 39.1× | 93.1 / 64.8 / 66.8× | 88.9 / 59.6 / 82.6× | 68.5 / 45.8 / 111.8× | 66.7 / 41.6 / 127.0× | **48/48** |
| **P1D V3c** *(pure ML)* | 90.3 / 65.3 / 90.1× | 94.4 / 68.1 / 27.2× | 91.7 / 68.1 / 66.8× | 91.7 / 61.9 / 80.8× | 73.8 / 49.4 / 117.9× | 75.0 / 45.4 / 132.7× | **48/48** |
| **P2A** (`V3b`, 3p `c=0.20`) | 94.4 / 81.3 / 11.0× | 97.2 / 83.5 / 12.5× | 97.2 / 82.8 / 8.93× | 94.4 / 79.9 / 7.88× | 82.1 / 65.8 / 50.6× | 81.0 / 67.2 / 44.9× | 47/48 |
| **P2B** (`V3b`, 5p anneal) | 95.8 / 84.0 / 4.38× | 97.2 / 86.0 / 2.96× | 97.2 / 86.6 / 5.70× | 97.2 / 83.0 / 5.45× | 88.1 / 71.6 / 36.6× | 89.3 / 76.2 / 22.4× | 47/48 |
| **P2D (`V3c`, 6p + `pass_cond` + `kin_slot`)** | **95.8 / 85.7 / 1.49×** | **97.2 / 86.3 / 2.17×** | **100.0 / 91.1 / 1.55×** | **97.2 / 83.1 / 7.55×** | **89.9 / 74.0 / 36.5×** | **91.7 / 74.9 / 21.2×** | **48/48** |

### B. Complete `runs/*` Checkpoint Ledger

| Directory | `best.pt` Step (`resume`) | Root | Combined Dev Score | Role & Status |
| --- | --- | ---: | ---: | --- |
| `runs/cold_start_phase1/` | `50` (`600` ref) | `77001` | `0.0` (legacy) | Archived Phase 1 V1 (0–3 3WAY only; use `resume.pt` step 600) |
| `runs/cold_start_phase1b/` | `850` (`882`) | `88001` | `3.430` (legacy) | Archived Phase 1B V2 (0–3 mixed, 8 slots) |
| `runs/cold_start_phase1c/` | `75` (`188`) | `99001` | `-0.682` | **NEGATIVE ABLATION — DO NOT USE** (V3a all-clutter collapse) |
| `runs/cold_start_phase1c_v3b/` | `825` (`900`) | `99011` | `2.004` | Superseded Phase 1C/V3b baseline (`0–6` cars, 4/12 active slots) |
| `runs/cold_start_phase1d/` | `109` (`109`) | `99021` | `1.173` | **NEGATIVE ABLATION — DO NOT USE** (`data_init_slots` corrupted encoder) |
| **`runs/cold_start_phase1d_v3c/`** | **`540` (`600`)** | **`99031`** | **`2.445`** | **ACTIVE PHASE 1 CHECKPOINT** (`time_basis=3`, 5/12 active slots) |
| `runs/cold_start_phase2/` | `600` (`600`) | `110001` | `3.804` | Superseded Phase 2A (`3-pass`, fixed `c=0.20`) |
| `runs/cold_start_phase2_annealed/` | `170` (`341`) | `110011` | `4.369` | Superseded Phase 2B (`5-pass` annealed `[0.30..0.05]`) |
| `runs/cold_start_phase2c/` | `60` (`168`) | `110021` | `3.762` | **NEGATIVE ABLATION — DO NOT USE** (scratch + `clutter_end=0.85` recall drop) |
| **`runs/cold_start_phase2d/`** | **`240` (`360`)** | **`110031`** | **`4.856`** | **ACTIVE PHASE 2 CHECKPOINT** (`6-pass` annealed + `pass_cond` + `kin_slot`) |

### C. Disjoint Root Registry & Branch Allocation Rule
Branch formula: `cold_start.roots.allocate_branch_root(base_root, branch_idx)` = `base_root + 10 * branch_idx`.

- **Frozen Held-Out Test (NEVER train or tune on):** `77003` (3W Fix), `77004` (3W Vary-J), `88003` (MK03 Fix), `88004` (MK03 Vary-J), `99003` (MK06 Fix), `99004` (MK06 Vary-J).
- **Dev & Plot Banks (eval-only):** `77002`, `88002`, `99002` (domains 7, 8), `110002` (domains 7, 8, 9), `99005` (domain 10 plots).
- **Spent Train Roots (DO NOT REUSE):** Phase 1 base/branches `77001, 88001, 99001, 99011, 99021, 99031` · Phase 2 base/branches `110001, 110011, 110021, 110031`.
- **Next Available Fresh Train Roots:** Phase 1 branch 4 = **`99041`** (`allocate_branch_root(99001, 4)`) · Phase 2 branch 4 = **`110041`** (`allocate_branch_root(110001, 4)`). Increment `branch_idx` (`99051`, `110051`, ...) for any further branches.

---

## 6. Key Lessons Learned & Negative Ablations (Do Not Repeat)

1. **Annealed Mixture Contamination (`0.30 → 0.04`) Is Transformative:** High contamination early prevents swaps from corrupting the KF state (`0/16` persistent 2-cycles); tightening late sharpens innovation covariance to lock near-oracle trajectories (`1.49×` on 3WAY, `1.55×` on MKV5 0–3 Fixed-J).
2. **Active-Slot Starvation Must Be Audited Explicitly:** Phase 1C/V3b looked healthy overall yet secretly left **8/12 slots dead** (`[0, 0, 15, 12, 0, 18, 0, 6, 0, 0, 0, 0]`), capping every 6-car scene at 4 initial slots. Auditing active slot counts per scene caught this immediately; heavy `n=4..6` training + `time_basis=3` woke Slot 0 in Phase 1D V3c (5 active slots).
3. **Never Hard-Cut Pairwise Attention or Overweight Focal Clutter (`V3a`, abandoned step 188):** Hard `-1e4` masking beyond `|dt| > 6 s` broke 50 s identity alignment, `60` temporal anchor slots fractured symmetry breaking, and `0.75` clutter weight caused immediate all-clutter collapse. Hybrid global analytical bias + sparse local 18-ch edge MLP fixed all three.
4. **Never Backpropagate Fresh Un-Detached Slot Seeding Into a Pretrained Encoder (`Phase 1D-a`, abandoned step 109):** Un-detached `data_init_slots` pushed noisy gradients through randomly initialized `slot_seed_proj` back into V3b's encoder (`w_aff: 0.529 -> 0.713`), collapsing active slots. If testing data-driven seeding, **detach** `real_logit`/`aff_emb` seeding weights or freeze the encoder first.
5. **Never Set `clutter_end=0.85` Against `real_weight=0.35` With `pass_cond` (`Phase 2C`, abandoned step 168):** Passes 5–6 dumped 32% of real reports (`real_assigned_rate=0.683`) to minimize clutter loss. Balancing to `clutter_start=0.35 -> clutter_end=0.55` + zero-padded warm-start from Phase 2B recovered high recall while keeping `48/48` empty scenes clean.

---

## 7. Goals & Concrete Next Experiments (`M4B` → `M5`)

**Remaining Gap to Campaign Targets (`>90%` Purity, `>95%` Car Cov, `≤2–3×` Oracle Med RMS across all 6 Regimes):**
- Currently **48/48 empty clean**, `MKV5 0-3 Fixed` meets all targets, `3WAY Fixed/Vary-J` meet cov (`95.8%`/`97.2%`) & RMS (`1.49×`/`2.17×`) at `85.7%–86.3%` purity (`~4 pp` shy), `MKV5 0-3 Vary-J` sits at `97.2%` cov / `83.1%` pur / `7.55×` RMS, and `MKV5 0-6` has `100%` cov on `n=1..4` but `~80%` cov / `62–65%` pur on `n=5,6`.

### Priority 1: Wake Slots 6–7+ in Phase 1E (`root 99041`) & Fine-Tune Phase 2E (`root 110041`)
- **Diagnosis:** Phase 1D V3c has 5 live slots (`[0, 2, 3, 5, 7]`). Every 6-car scene starts with at least 2 cars merged into 1 slot, forcing Phase 2 to birth a missing track out of empty slots that share nearly identical features.
- **Concrete Approach (Pure ML):**
  - Option 1A (quickest warm branch): Continue `train_v3.py` from `runs/cold_start_phase1d_v3c/best.pt` on root `99041` with pure `n=5,6` + `0` scene sampling (and optionally a tiny entropy/slot-diversity auxiliary term or copying live slot weights with orthogonal perturbation + slight dropout into dead slots `1, 4` before unfreezing, **stopping only when `active_slots` hits `6` on `n=6` dev scenes**).
  - Option 1B (capacity upgrade if 5-slot saturation persists): Train `TraceSlotAssociatorV3` with `d_model=80, n_layers=5, time_basis=3` and encoder-detached greedy slot initialization (using learned `aff_emb`) so all 6–8 cars wake cleanly from step 1.
  - Then fine-tune Phase 2E (`runs/cold_start_phase2e`, root `110041`) warm-started from `runs/cold_start_phase2d/best.pt` on the 6-slot Phase 1E outputs.

### Priority 2: Untangle the `t=0..15s` Origin Crossing Knot & Lift Purity `>90%`
- **Diagnosis (see plots in brain `p2d_markov5_5car_varyj_tracks.png`, `p2d_markov5_6car_fixed_tracks.png`):** All Markov5 cars spawn near `(0,0)` with small velocity dispersion, creating a dense crossing knot for `t < 15s`, then fan out cleanly for `t > 20s`. In `t > 20s`, tracks hug oracle truth, whereas remaining swaps & ~20% glint admissions happen inside the `t < 15s` knot.
- **Concrete Pure-ML Improvements:**
  - Add a **multi-scale temporal confidence / seam-anchoring pass** in Phase 2 (e.g., feed each slot's local low-NIS high-margin anchor strength back into KF weights `weight_gamma > 1.0`, or train an inner 2-stage coarse-then-backward-RTS pass so the high-purity `t > 20s` fan-out propagates backward cleanly through `(0,0)`).
  - Address near-car glint (`SD=0.018` vs `SD=0.004`): Pass normalized smoothed NIS excess `(nis_s - expected_nis)` or multi-pass NIS history per report inside `ClosedLoopKFRefiner`'s clutter head while keeping balanced loss so late-pass recall stays `>92%` and purity crosses `>90%` on 3WAY and Vary-J.

### Priority 3: Realism & 10k Scale Roadmap (After Targets Hit & Verified)
- Complete E2E Tiers 2–4 & Tier 5 adversarial testing (`cold_start/e2e_tests/`, `TEST_READY.md`).
- Vary `sigmas` (`R`) independently per sensor per scene, support dynamic sensor births/dropouts mid-scene & general multi-row `m_i >= 1` Jacobians, and replace dense `[total_h, N, N]` global bias with blocked/hierarchical $O(N \log N)$ global landmark attention for `N = 10,000` batches.

---

## 8. Outgoing Handoff Protocol (Mandatory Before Any Agent Exits)

1. **Append Only to [EXPERIMENTS.md](EXPERIMENTS.md):** Never edit old entries. Add a new numbered `Entry` with exact checkpoint path, SHA-256, root, steps/scenes, full 6-regime held-out table, `by_n` breakdown, and negative ablations.
2. **Generate Fresh Receipts & Visual Plots:** Save `eval_summary.json` via `eval_v3.py` / `eval_phase2.py` and render fresh 3-column measurement & 2D Oracle-vs-ML track plots (`plot_checkin.py`). Inspect the PNGs directly!
3. **Update [STATUS.md](STATUS.md) & [HANDOFF.md](HANDOFF.md):** Update active checkpoint paths + SHA-256 hashes, scorecard numbers, spent roots list, and increment next safe branch roots (`99041 -> 99051`, `110041 -> 110051`).
4. **Update [PROJECT.md](PROJECT.md)** if any module signature, feature tensor shape, or root constant changed.
5. **Run Verification Gate Before Handing Off:** Confirm `cold_start/test_*.py` (all pass), `raw_operator/test_*.py` (89/89 pass), and `99/99` files in `cold_start/e2e_tests/protected_manifest.json` remain bitwise intact.
6. **Commit & Push All Progress to `origin/main`:** Run `git add -A && git commit -m "<summary>" && git push origin main` and verify `git status` is clean so the next cloud VM wakes up with full checkpoints, receipts, plots, and updated markdown handoff docs.
