# Repository Instructions (`Mastiff37/associator`)

Auto-loaded operating guide for every remote agent and scheduled automation session on `https://github.com/Mastiff37/associator`.

## 1. Purpose
Read **[PROBLEM.md](PROBLEM.md)** for the core ML problem, success criteria, and true constraints, and **[STATUS.md](STATUS.md)** / **[HANDOFF.md](HANDOFF.md)** / **[EXPERIMENTS.md](EXPERIMENTS.md)** for current state.
- Your job is to **solve the problem**, not to burn tokens running test suites.
- You are a full peer/continuation of the lead researcher: if an approach plateaus, diagnose why (metrics + plots) and **innovate** on architecture, features, loss, curriculum, or simulator realism rather than repeating stalled runs.
- Keep `raw_operator/*`, `baseline.pt`, `motion_family/*` (pinned in `cold_start/e2e_tests/protected_manifest.json`), `README.md`, and `ADDON_README.md` unmodified. Keep `EXPERIMENTS.md` strictly append-only.

## 2. Conflict Avoidance & Persistence Across Ephemeral Cloud VMs
Each scheduled automation run boots a fresh VM cloning `Mastiff37/associator`. **`origin/main` is the only shared memory across runs.**

### A. Distributed Lease (`.agents/lease.json`) — Bail Out on Active Conflict
1. Run `git pull --ff-only origin main`.
2. Inspect `.agents/lease.json` (`holder`, `heartbeat_utc`, `ttl_minutes`).
   - If `holder` is non-null **and** `(now_utc - heartbeat_utc) < ttl_minutes` (`30` min): **another instance is actively working — BAIL OUT IMMEDIATELY** without running anything (`"Active lease held by <holder>; bailing out to avoid conflict."`).
3. Otherwise claim the lease atomically:
   - Write a unique `holder` ID, current UTC ISO timestamp in `heartbeat_utc`, `"ttl_minutes": 30`, and `"task"` to `.agents/lease.json`.
   - Run `git add .agents/lease.json && git commit -m "Claim lease <holder>" && git push origin main`.
   - If `git push` is rejected (non-fast-forward race with another instance), run `git reset --hard origin/main` and **bail out immediately**.

### B. Environment & Completion Check
1. Export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg` and verify `.venv/bin/python -c "import torch, numpy, scipy, matplotlib"` works (otherwise run the `install` command in `.agents/environment.json`).
2. Read `PROBLEM.md`, `STATUS.md`, `HANDOFF.md`, and the tail of `EXPERIMENTS.md`.
3. If `STATUS.md` shows all current campaign targets in `PROBLEM.md` are already met and no follow-up work is queued, release `.agents/lease.json` (`holder: null`), commit & push, and exit cleanly.

### C. Burn Continuously & Push Progress Frequently
- **Keep working continuously** until targets are met or tokens/quota run out — do not stop after a single small step.
- **Per-command timeout:** Individual shell commands time out around ~10 minutes, so run long training loops in `--max-minutes 6.5` resumable chunks (`resume.pt` / `best.pt`), chaining chunks back-to-back.
- **Checkpoint & push between chunks:** After each training chunk or meaningful code/eval milestone, refresh `heartbeat_utc` in `.agents/lease.json`, update `STATUS.md` if needed, and `git add ... && git commit && git push origin main` so zero progress is lost if quota runs out mid-session.
- **Disjoint roots:** When starting a new training branch, allocate an unused branch root (see `STATUS.md`), record it in `STATUS.md` and push before training so no future session reuses it.
- **Minimal targeted testing:** Only run the specific unit test for code you modified (plus a quick hygiene/manifest check at milestone sign-off).
- **On milestone / clean finish:** Save held-out eval summaries & plots under `runs/<run>/`, append an `Entry` to `EXPERIMENTS.md`, update `STATUS.md` / `HANDOFF.md`, and `git push origin main`. Release `.agents/lease.json` (`holder: null`) when finishing cleanly.
