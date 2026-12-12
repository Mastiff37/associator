# Problem Statement & Research Goals

## Core Problem
Solve **100% cold-start, fully ML multi-sensor, multi-target linear measurement association** for civilian ground vehicles (`0–6` cars, fixed-$J$ and continuously rotating `varying_j` sensors).

Given only an unordered batch of sensor measurements $z_i = J_i x_i + \varepsilon_i$ (where a single 1D/low-rank observation $J_i$ cannot localize a vehicle in 2D alone), partition the measurements into anonymous vehicle tracks and false alarms — **starting from zero prior track guesses (all-null)**.

**Motivation:** A human looking at the per-sensor measurement traces can solve this without knowing `J` or `R` in advance, by spotting trace spread, aligned "corners" across sensors, and trying/checking candidate groupings. A properly designed ML system can too.

## Success Criteria
Evaluated against **Oracle-association Kalman/RTS smoother tracks** across both `threeway_scene` (0–3 cars, fixed & varying-$J$) and `markov5` (0–3 & 0–6 cars, fixed & varying-$J$), currently frozen on held-out test roots `77003, 77004, 88003, 88004, 99003, 99004`:
- **Purity:** `> 90%`
- **Car Coverage:** `> 95%`
- **Median Car RTS RMS:** `≤ 2–3×` oracle median car RTS RMS
- **Empty Scenes (`0` cars):** `100%` clean rejection (`0` false-positive tracks)
- **Visual Quality:** Clean per-sensor measurement partitions and 2D Oracle-vs-ML RTS track plots.

**Beyond the initial 0–6 car benchmark (once targets are met or as needed):**
- Varying measurement noise `R` (`sigmas`) per sensor/scene, dynamic sensor births/dropouts mid-scene, multi-row `m_i >= 1` Jacobians, simulator realism improvements, and scaling toward `N = 10,000` reports.

## True Problem Rules (Do Not Violate)
1. **100% Cold-Start & Zero Leakage:** Never use oracle seeds, corrupted truth partitions, `info["clutter_shift"]`, sensor IDs (`info["view"]`), or any truth flags as model inputs.
2. **ML Over Heuristics:** Do not replace learning with hand-coded gating thresholds, greedy sequential tracking, or heuristic stitching rules.
3. **Fair Physics Inputs:**
   - Pure association models should operate on raw `(t, z, J, valid)` without leaking `x(t)` or `R` unless explicitly part of a try-and-check / closed-loop physics module.
   - Any component using `R` (`sigmas`) or an approximate motion prior must use only generic/approximate motion (e.g., `MOTION` / mismatched `MARKOV_EVAL_MOTION`) and strict leave-one-epoch-out (`LOO`) / permutation-equivariant & sign-flip-invariant scoring.
4. **Benchmark Continuity:** Keep `raw_operator/*`, `baseline.pt`, `motion_family/*` (pinned in `cold_start/e2e_tests/protected_manifest.json`), `README.md`, and `ADDON_README.md` unmodified so benchmarks remain apples-to-apples comparable.

## Architectural Freedom
You are **not** locked into the current two-stage architecture (`TraceSlotAssociatorV3` + `ClosedLoopKFRefiner`).
- Use [STATUS.md](STATUS.md), [HANDOFF.md](HANDOFF.md), and [EXPERIMENTS.md](EXPERIMENTS.md) to see what has already been tried, what works, and what failed.
- You are free to refine, unify, or replace the model architecture, training objective, curriculum, or simulator (as long as frozen benchmark comparability and the rules above hold).
- When performance plateaus, **diagnose from metrics and plots and innovate** rather than grinding the same setup.
