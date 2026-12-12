# Repository Instructions (`Mastiff37/associator`)

Auto-loaded rules for every remote agent and scheduled automation session working on `https://github.com/Mastiff37/associator`.

## 1. Mission & Campaign Success Criteria
Your job is to **solve the cold-start vehicle association problem** — not to spend tokens running test suites. Develop a **100% all-null cold-start**, pure-ML + closed-loop KF/RTS multi-sensor associator (`0–6` cars, `num_slots = 12`, fixed-$J$ and rotating `varying_j`).

Every milestone is judged on all **6 frozen held-out test benchmarks** (`77003` 3WAY Fixed-$J$, `77004` 3WAY Vary-$J$, `88003` MKV5 0–3 Fixed-$J$, `88004` MKV5 0–3 Vary-$J$, `99003` MKV5 0–6 Fixed-$J$, `99004` MKV5 0–6 Vary-$J$):
- **Purity:** `> 90%`
- **Car Coverage:** `> 95%`
- **Median Car RTS RMS:** `≤ 2–3×` oracle RTS RMS
- **Empty Scenes (`0` cars):** `48/48` (`100%` clean rejection, `0` FP tracks)
- **Visual Quality:** Clean 12-color measurement assignments and 2D Oracle-vs-ML RTS track plots.

## 2. Non-Negotiable Anti-Cheating & Protected-File Constraints
1. **100% Cold-Start Only:** NEVER pass oracle seeds, corrupted truth partitions, `info["clutter_shift"]`, `info["view"]` (sensor IDs), truth flags, or route hints into inference or Phase 2 evidence.
2. **Zero Hand-Coded Association Heuristics:** NEVER add hand-coded gating thresholds, heuristic pair-stitching rules, sequential greedy track assignment, or hand-crafted mutual-exclusion conflict losses. All conflict resolution must happen via learned slot-equivariant message passing or learned neural refinement over KF evidence.
3. **Strict Phase Separation:**
   - **Phase 1 (`cold_start/model_v3.py`, `TraceSlotAssociatorV3`):** Raw packed `(t, rows, valid)` **ONLY** — zero KF, zero `R` (`sigmas`), zero `MOTION`, zero explicit state $x(t)$ or curve regression.
   - **Phase 2 (`cold_start/robust_kf_evidence.py`, `cold_start/phase2_refiner.py`):** Raw `(t, z, J, valid)`, per-report `sigmas` (`R`), generic approximate motion prior (`MOTION` on `threeway_scene`, deliberately mismatched `MARKOV_EVAL_MOTION` on `markov5`), and live cold-start Phase 1 outputs. Enforce strict leave-one-epoch-out (`LOO-RTS`) with zero self-leakage.
4. **Symmetries (`< 1e-4`):** Maintain exact row sign-flip invariance `(z, J) -> (-z, -J)`, report permutation equivariance (including equal-time `0.25 s` clock ties under `contamination > 0`), and `K = 12` slot permutation equivariance.
5. **Protected Read-Only Files:** NEVER modify the 99 files pinned in `cold_start/e2e_tests/protected_manifest.json` (`raw_operator/*`, `baseline.pt`, `motion_family/*`), `README.md`, or `ADDON_README.md`.
6. **Disjoint On-the-Fly Data & Repo Hygiene:** NEVER repeat training scenes or reuse/overlap train, dev, and frozen test roots. Keep new source modules in `cold_start/` and outputs in `runs/<run_name>/`.

## 3. Conflict Avoidance, Continuous Execution & Innovation Loop
Every scheduled automation run boots a **fresh ephemeral cloud VM** (cloning `https://github.com/Mastiff37/associator` at `/home/antigravity/Mastiff37/associator`). **Git `origin/main` is the only persistent memory across runs.**

### A. Step 1: Acquire Distributed Lease (Bail Out on Active Conflict!)
Before doing any work:
1. Run `git pull --ff-only origin main`.
2. Inspect `.agents/lease.json` (`holder`, `heartbeat_utc`, `ttl_minutes`).
   - If `holder` is non-null **and** `(now_utc - heartbeat_utc) < ttl_minutes` (default `30` min): **another instance is actively working — BAIL OUT IMMEDIATELY** without running training, evals, or commits. Report `"Active lease held by <holder> — bailing out to avoid conflict."` and end the turn.
3. Otherwise claim the lease atomically:
   - Write your unique `holder` ID (e.g., `run-<YYYYMMDDTHHMMSSZ>-<rand4>`), current UTC ISO timestamp in `heartbeat_utc`, `"ttl_minutes": 30`, and `"task": "<planned work>"` to `.agents/lease.json`.
   - Run `git add .agents/lease.json && git commit -m "Claim lease <holder>" && git push origin main`.
   - **If `git push` fails (non-fast-forward race with another agent):** run `git reset --hard origin/main`, read `.agents/lease.json`, and **bail out immediately**.

### B. Step 2: Check Environment & Target Status
1. Verify `.venv/bin/python -c "import torch, numpy, scipy, matplotlib"` succeeds (if missing, run the `install` command from `.agents/environment.json`). Always export:
   ```bash
   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
   ```
2. Read `STATUS.md`, `HANDOFF.md`, and the last entry of `EXPERIMENTS.md`.
3. **Completion Guard:** If `STATUS.md` shows all 6 frozen held-out regimes already meet every target (`>90%` purity, `>95%` car coverage, `≤2–3×` oracle median RTS RMS, `48/48` empty clean) and no open work remains, clear `.agents/lease.json` (`holder: null`), commit/push it, report `"All campaign targets already met — idle wake-up"`, and exit.

### C. Step 3: Burn Continuously Until Targets Met or Quota Exhausted
**Do NOT stop after 1–2 small chunks.** Keep working continuously until either all 6 benchmarks meet targets or your session/tokens run out:
1. **Resume or Claim Next Root:**
   - If `STATUS.md` lists an `Active In-Progress Run` (`IN_PROGRESS` with `runs/<dir>/resume.pt`), resume that exact `--out` and `--root`.
   - Otherwise pick the top Priority from `STATUS.md` / `HANDOFF.md §7`, allocate the next unspent root (`allocate_branch_root(base, idx)`), mark it in `SPENT Train Roots` and `Active In-Progress Run` in `STATUS.md`, refresh `heartbeat_utc` in `.agents/lease.json`, and `git commit && git push origin main` before starting.
2. **Command-Safe Chunks + Mid-Run Push:**
   - Because each shell command has a ~`600 s` timeout, run `train_v3.py` / `train_phase2.py` in `--max-minutes 6.5` chunks in a loop (or consecutive calls).
   - **After each chunk**, update `heartbeat_utc` in `.agents/lease.json` and `STATUS.md`, and `git add ... && git commit && git push origin main` (`resume.pt` + `best.pt`) so zero training steps are ever lost if the next step hits a usage limit.
3. **If Performance Plateaus — INNOVATE:**
   - Do **not** blindly keep training a stalled configuration or repeating failed recipes.
   - If `dev_score` or held-out metrics plateau (e.g., slots remain dead, `n=5,6` purity stalls, or `t=0..15s` crossings keep swapping):
     1. Inspect `eval_summary.json` (`by_n` breakdown) and render/inspect 2D track & measurement PNGs (`cold_start/plot_checkin.py`) to see *why* it is failing.
     2. Form a concrete pure-ML hypothesis (e.g., architectural capacity/attention/time-encoding change, slot-wake-up objective, multi-scale/backward seam anchoring in Phase 2, glint NIS/LLR feature, curriculum shift) respecting all Section 2 anti-cheating rules.
     3. Implement it cleanly in `cold_start/`, run a quick targeted test for only the modified module, and launch a fresh branch root to test it.
4. **Be Pragmatic About Tests:**
   - You are here to **solve the ML problem**, not burn tokens re-running the entire test suite every turn.
   - Only run the specific unit test file for code you actually modified (e.g. `test_model_v3.py` or `test_phase2.py`), plus a fast hygiene/manifest check before milestone sign-off.
5. **Milestone Sign-Off & Lease Release:**
   - Whenever a branch completes or achieves a new best, run `eval_v3.py` / `eval_phase2.py` into `runs/<dir>/eval_best/` (saving `eval_summary.json` + PNG plots), append a new `Entry NNN` to `EXPERIMENTS.md` (strictly append-only), update `STATUS.md` & `HANDOFF.md` (with SHA-256 digests, spent/next roots, and `Active In-Progress Run`), and push to `origin/main` — then immediately continue to the next priority/experiment until targets are met or quota runs out.
   - If you finish cleanly with all targets met, set `"holder": null` in `.agents/lease.json` and push.
