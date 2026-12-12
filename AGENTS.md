# Repository Instructions (`Mastiff37/associator`)

Auto-loaded rules for every remote agent and scheduled automation session working on `https://github.com/Mastiff37/associator`.

## 1. Mission & Campaign Success Criteria
Develop a **100% all-null cold-start**, pure-ML + closed-loop KF/RTS multi-sensor civilian vehicle linear measurement associator (`0–6` cars, `num_slots = 12`, fixed-$J$ and rotating `varying_j`).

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

## 3. Autonomous Wake-Up & Quota-Resilient Persistence Protocol
Every scheduled automation run boots a **fresh ephemeral cloud VM** (cloning `https://github.com/Mastiff37/associator` at `/home/antigravity/Mastiff37/associator`). **Git `origin/main` is the only persistent memory across runs** — uncommitted files vanish when the VM terminates.

### A. Mandatory Wake-Up Sequence
1. **Sync & Environment Check:** Run `git pull --ff-only origin main`. Verify `.venv/bin/python -c "import torch, numpy, scipy, matplotlib"` succeeds (if missing, run the `install` command from `.agents/environment.json`). Always export:
   ```bash
   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
   ```
2. **Read Current State:** Read `STATUS.md`, `HANDOFF.md`, and the last entry of `EXPERIMENTS.md`.
3. **Idempotent Completion Check:** If `STATUS.md` shows all 6 frozen held-out regimes already meet every target (`>90%` purity, `>95%` car coverage, `≤2–3×` oracle median RTS RMS, `48/48` empty clean) and no pending follow-up work remains, report `"All campaign targets already met — idle wake-up"` and exit immediately without burning quota.
4. **Resume or Claim Next Root Atomically:**
   - If `STATUS.md` lists an `Active In-Progress Run` (`IN_PROGRESS` with `runs/<dir>/resume.pt` below its target step on its allocated root), resume that exact `--out` and `--root`.
   - Otherwise pick Priority 1 from `STATUS.md` / `HANDOFF.md §7`, allocate the next unspent root from `STATUS.md` (`allocate_branch_root(base, idx)`), immediately record that root in `SPENT Train Roots` and update `Active In-Progress Run` in `STATUS.md`, then `git add STATUS.md && git commit -m "Claim branch root <root> for <run>" && git push origin main` before training so no subsequent session can reuse that root if quota expires mid-run.
5. **Bounded Chunks & Mid-Run Push:** Training VMs have ~`600 s` command timeouts and 1 vCPU. Run training in `--max-minutes 6.5` chunks (`1–2` chunks + evaluation per wake-up). After **each** completed chunk, commit `runs/<dir>/resume.pt`, `best.pt`, and updated `STATUS.md`, and `git push origin main` so zero steps are lost on quota exhaustion.

### B. Mandatory Outgoing & Verification Protocol (Before Ending Any Milestone / Turn)
1. **Run All Verification Gates:**
   - Verify `99/99` files in `cold_start/e2e_tests/protected_manifest.json` match their pinned SHA-256 digests.
   - `.venv/bin/python -m unittest discover -s cold_start -p "test_*.py"`
   - `.venv/bin/python -m unittest cold_start.e2e_tests.tier1_features.TestTier1F9IntegrityHygiene`
   - `.venv/bin/python -m unittest discover -s raw_operator -p "test_*.py"`
2. **Frozen 6-Regime Evaluation & Plots:** Run `eval_v3.py` or `eval_phase2.py` into `runs/<dir>/eval_best/` saving `eval_summary.json` and 12-color measurement + 2D Oracle-vs-ML RTS track PNGs (and copy/embed key plots into a conversation check-in artifact when reporting to the user; pass explicit output paths to `plot_checkin.py` rather than relying on `BRAIN_ARTIFACT_DIR`).
3. **Append-Only Experiment Log (`EXPERIMENTS.md`):** Append a new numbered `Entry NNN` with exact checkpoint path, SHA-256, root, steps/scenes, full 6-regime held-out table, `by_n` breakdown, and honest negative ablations. NEVER edit or delete prior entries.
4. **Update State Docs:** Update `STATUS.md` and `HANDOFF.md` with new active checkpoint paths + SHA-256 digests, `Active In-Progress Run` (`None` if finished, or `IN_PROGRESS` step/target if mid-run), updated 6-regime scorecard, spent roots, incremented next safe branch roots, and next priorities. Update `PROJECT.md` if module interfaces, shapes, or roots changed.
5. **Push Everything to `origin/main`:**
   - Stage updated code, docs, and `runs/<run>/` artifacts (`git add -A`), check `git status` (never commit secrets or tokens; never print `GH_TOKEN`), commit concisely, and run `git push origin main`.
   - Confirm `git status` is clean and local `HEAD` equals `origin/main` before finishing.
