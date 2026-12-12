"""5-mode Markov ground-vehicle motion simulator with independent asynchronous schedules.

Modes (no full stops; positive speed floor):
  0: Straight cruise (w = 0, a_tan = 0)
  1: Straight accelerate (w = 0, a_tan > 0)
  2: Straight decelerate (w = 0, a_tan < 0)
  3: Constant-rate left turn (w > 0, coordinated turn)
  4: Constant-rate right turn (w < 0, coordinated turn)

Unlike sensor_scene.py, each (sensor, target) pair has its own independent
continuous-time observation schedule, so reports from different targets do not
artificially land on identical quantized clock ticks.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))

from core import Report, pack
from maneuver import GRID, VehicleMotion
from sensor_scene import stream

SPAN = 50.0
SUB_DT = 0.05  # 20 Hz internal integration for exact continuous interpolation
V_MIN = 0.008
V_MAX = 0.055
PD = 0.90
OFFER_HZ = 1.15
GLINT_SIGMA = 0.018
NULL = 12

# Generic mismatched motion prior for RTS evaluation (NOT exact Markov physics).
MARKOV_EVAL_MOTION = VehicleMotion(tau=4.0, acceleration_sigma=0.0045)

MODE_NAMES = ("cruise", "accel", "decel", "left_turn", "right_turn")

# Transition probabilities when a mode dwell ends (no self-transition).
TRANSITIONS = np.array(
    [
        [0.00, 0.20, 0.20, 0.30, 0.30],  # cruise -> speed change or turn
        [0.55, 0.00, 0.05, 0.20, 0.20],  # accel -> mostly cruise or turn
        [0.25, 0.05, 0.00, 0.35, 0.35],  # decel -> often enter a turn
        [0.55, 0.30, 0.05, 0.00, 0.10],  # left_turn -> straighten / accel out
        [0.55, 0.30, 0.05, 0.10, 0.00],  # right_turn -> straighten / accel out
    ],
    dtype=float,
)


def _sample_mode_params(rng: np.random.Generator, mode: int):
    if mode == 0:  # cruise
        return float(rng.uniform(4.5, 11.0)), 0.0, 0.0
    if mode == 1:  # accel
        return float(rng.uniform(2.5, 6.5)), float(rng.uniform(0.0014, 0.0034)), 0.0
    if mode == 2:  # decel
        return float(rng.uniform(2.5, 6.5)), -float(rng.uniform(0.0014, 0.0034)), 0.0
    if mode == 3:  # left turn
        return float(rng.uniform(3.0, 7.0)), 0.0, float(rng.uniform(0.14, 0.34))
    # right turn
    return float(rng.uniform(3.0, 7.0)), 0.0, -float(rng.uniform(0.14, 0.34))


def simulate_vehicle(rng: np.random.Generator, x0: float, y0: float):
    """Integrate one vehicle over [0, SPAN] on SUB_DT grid; returns states [T, 6] & transitions."""
    n_steps = int(round(SPAN / SUB_DT)) + 1
    states = np.empty((n_steps, 6), dtype=float)
    modes = np.empty(n_steps, dtype=int)

    x, y = float(x0), float(y0)
    speed = float(rng.uniform(0.015, 0.036))
    heading = float(rng.uniform(0.0, 2.0 * math.pi))

    mode = int(rng.choice(5, p=[0.40, 0.15, 0.10, 0.175, 0.175]))
    dwell, a_tan, omega = _sample_mode_params(rng, mode)
    elapsed_in_mode = 0.0
    switches = []

    for i in range(n_steps):
        vx = speed * math.cos(heading)
        vy = speed * math.sin(heading)
        # Instantaneous Cartesian acceleration = tangential + centripetal
        ax = a_tan * math.cos(heading) - speed * omega * math.sin(heading)
        ay = a_tan * math.sin(heading) + speed * omega * math.cos(heading)
        states[i] = (x, y, vx, vy, ax, ay)
        modes[i] = mode
        if i == n_steps - 1:
            break

        # Exact kinematics over SUB_DT
        if abs(omega) > 1e-6:
            new_heading = heading + omega * SUB_DT
            x += (speed / omega) * (math.sin(new_heading) - math.sin(heading))
            y += (speed / omega) * (-math.cos(new_heading) + math.cos(heading))
            heading = new_heading
        else:
            new_speed = float(np.clip(speed + a_tan * SUB_DT, V_MIN, V_MAX))
            avg_speed = 0.5 * (speed + new_speed)
            x += avg_speed * math.cos(heading) * SUB_DT
            y += avg_speed * math.sin(heading) * SUB_DT
            speed = new_speed
            if (mode == 1 and speed >= V_MAX - 1e-6) or (mode == 2 and speed <= V_MIN + 1e-6):
                elapsed_in_mode = dwell  # hit speed bound, switch out

        elapsed_in_mode += SUB_DT
        if elapsed_in_mode >= dwell:
            probs = TRANSITIONS[mode].copy()
            if speed > 0.045:
                probs[1] *= 0.2
            if speed < 0.014:
                probs[2] *= 0.2
            probs /= probs.sum()
            mode = int(rng.choice(5, p=probs))
            dwell, a_tan, omega = _sample_mode_params(rng, mode)
            elapsed_in_mode = 0.0
            switches.append((round((i + 1) * SUB_DT, 2), MODE_NAMES[mode]))

    return states, modes, switches


def interp_state(sub_states: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation of vehicle state [6] at continuous time t in [0, SPAN]."""
    pos = float(np.clip(t / SUB_DT, 0.0, len(sub_states) - 1.000001))
    lo = int(pos)
    alpha = pos - lo
    return (1.0 - alpha) * sub_states[lo] + alpha * sub_states[lo + 1]


def markov_scene(
    seed: int,
    *,
    n_cars: int | None = None,
    measurement_sd: float = 0.004,
    varying_j: bool = False,
    drift_rad: float = 0.35,
):
    """Generate a 5-mode Markov ground-vehicle scene with independent continuous target schedules.

    Returns the exact same 8-tuple contract as threeway_scene.scene so tracklet_rms.py
    and Cold-Start models consume it seamlessly.
    """
    rng = stream(seed, 501)
    n = (seed % 4) if n_cars is None else int(n_cars)

    # Simulate vehicles starting in a shared neighborhood so tracks interact/cross.
    center = rng.normal(0.0, 0.13, size=2)
    sub_list = []
    mode_list = []
    switch_list = []
    for c in range(n):
        pos0 = center + rng.normal(0.0, 0.085, size=2)
        st, md, sw = simulate_vehicle(stream(seed, 502, c), pos0[0], pos0[1])
        sub_list.append(st)
        mode_list.append(md)
        switch_list.append(sw)

    # Sample trajectories on standard 0.25s GRID (201, n, 6) for tracklet_rms compatibility.
    stride = int(round(0.25 / SUB_DT))
    if n > 0:
        grid_truth = np.stack([s[::stride] for s in sub_list], axis=1)
    else:
        grid_truth = np.empty((len(GRID), 0, 6), dtype=float)

    # Sensor operators (2-4 sensors, random position angle + velocity weights).
    n_views = int(rng.integers(2, 5))
    ops = []
    for _ in range(n_views):
        ang = rng.uniform(0.0, 2.0 * math.pi)
        ops.append(np.r_[math.cos(ang), math.sin(ang), rng.normal(0.0, 1.7, 2)])
    ops = np.stack(ops)

    omegas = rng.uniform(-drift_rad, drift_rad, size=n_views) / SPAN if varying_j else np.zeros(n_views)
    v_drifts = rng.normal(0.0, 0.25, size=(n_views, 2)) / SPAN if varying_j else np.zeros((n_views, 2))

    def j_at(v: int, t: float) -> np.ndarray:
        j = ops[v].copy()
        if varying_j:
            ang = omegas[v] * (t - 25.0)
            c, s = math.cos(ang), math.sin(ang)
            rot = np.array([[c, -s], [s, c]])
            j[:2] = rot @ j[:2]
            j[2:] = j[2:] + v_drifts[v] * (t - 25.0)
        return j[None, :]

    # Visibility gaps per car.
    target_gaps = []
    for c in range(n):
        g_rng = stream(seed, 503, c)
        dur = float(g_rng.uniform(1.5, 3.5))
        start = float(g_rng.uniform(4.0, SPAN - dur - 4.0))
        target_gaps.append((start, start + dur))

    # Independent continuous-time observation schedules per (sensor, car)!
    events = []
    for v in range(n_views):
        for c in range(n):
            c_rng = stream(seed, 504, v, c)
            phase = float(c_rng.uniform(0.0, 1.0 / OFFER_HZ))
            base_t = np.arange(phase, SPAN, 1.0 / OFFER_HZ)
            ts = base_t + c_rng.uniform(-0.18, 0.18, size=len(base_t))
            ts = ts[(ts >= 0.0) & (ts < SPAN)]
            ts.sort()
            ga, gb = target_gaps[c]
            usable = ts[(ts < ga) | (ts >= gb)]
            det = usable[c_rng.random(len(usable)) < PD]
            for ti in det:
                j = j_at(v, float(ti))
                st = interp_state(sub_list[c], float(ti))
                z = j @ st[:4] + c_rng.normal(0.0, measurement_sd, size=(1,))
                events.append((Report(float(ti), z, j), c, v, "real"))

    # Clutter at independent continuous timestamps.
    ntrue = len(events)
    cl_rng = stream(seed, 505)
    nclutter = max(int(math.ceil(0.075 * ntrue)) + 2, int(cl_rng.poisson(cl_rng.uniform(0.25, 0.55) * SPAN * n_views)))
    for _ in range(nclutter):
        v = int(cl_rng.integers(n_views))
        ti = float(cl_rng.uniform(0.0, SPAN))
        j = j_at(v, ti)
        near = bool(cl_rng.random() < 0.5)
        if near and n > 0:
            car = int(cl_rng.integers(n))
            st = interp_state(sub_list[car], ti)
            z = j @ st[:4] + cl_rng.normal(0.0, GLINT_SIGMA, size=(1,))
        else:
            z = cl_rng.normal(0.0, 1.0, size=(1,))
        events.append((Report(ti, z, j), -1, v, "near" if near else "broad"))

    stream(seed, 506).shuffle(events)
    reports = [e[0] for e in events]
    source = np.array([e[1] for e in events], dtype=int)
    views = np.array([e[2] for e in events], dtype=int)
    clutter_kind = np.array([e[3] for e in events])

    names = stream(seed, 507).choice(12, n, replace=False) if n <= 12 else np.arange(n)
    labels = np.full(len(reports), NULL, dtype=int)
    for c in range(n):
        labels[source == c] = int(names[c])
    # Cold-start: h is all-null (12).
    h = np.full(len(reports), NULL, dtype=int)
    sigmas = [np.full(1, measurement_sd) for _ in reports]
    info = dict(
        view=views,
        operators=ops,
        clutter_kind=clutter_kind,
        target_gaps=target_gaps,
        switches=switch_list,
        varying_j=varying_j,
        measurement_sd=measurement_sd,
        simulator="markov5",
    )
    return reports, pack(reports), torch.from_numpy(h), torch.from_numpy(labels), source, grid_truth, sigmas, info


def render_sanity_plot(seed: int, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from audit_rts import grid_states
    from independent_plots import COLORS, GRAY

    d = markov_scene(seed, n_cars=3, varying_j=False)
    reports, _, _, _, src, states, sigmas, info = d
    oracle = grid_states(reports, sigmas, src, GRID, MARKOV_EVAL_MOTION)

    t = np.array([r.time for r in reports])
    z = np.array([r.z.item() for r in reports])
    k = len(info["operators"])

    fig = plt.figure(figsize=(15, 7.5))
    gs = fig.add_gridspec(k, 2, width_ratios=[1.35, 1.0], wspace=0.22, hspace=0.28)
    for v in range(k):
        ax = fig.add_subplot(gs[v, 0])
        mask = info["view"] == v
        for c in range(3):
            m = mask & (src == c)
            ix = np.flatnonzero(m)
            ix = ix[np.argsort(t[ix])]
            ax.plot(t[ix], z[ix], color=COLORS[c], lw=1.0, alpha=0.45)
            ax.scatter(t[ix], z[ix], color=COLORS[c], s=18, edgecolors="white", linewidths=0.3)
        cl = mask & (src < 0)
        ax.scatter(t[cl], z[cl], color=GRAY, s=16, alpha=0.75)
        # Mark Markov mode switches ("corners") subtly on top axis or with vertical ticks.
        for c, sw_list in enumerate(info["switches"]):
            for sw_t, _ in sw_list:
                ax.axvline(sw_t, color=COLORS[c], ls=":", lw=0.7, alpha=0.35)
        ax.set_xlim(-0.5, SPAN + 0.5)
        ax.set_ylabel(f"Sensor {v+1} · z")
        ax.grid(alpha=0.14)
        if v == 0:
            ax.set_title("Per-sensor measurements (dotted lines = mode switches / corners)", weight="bold")
        if v == k - 1:
            ax.set_xlabel("Elapsed time (s) · independent continuous target schedules")

    ax2 = fig.add_subplot(gs[:, 1])
    rms_strs = []
    for c in range(3):
        ax2.plot(*states[:, c, :2].T, "--", lw=2.8, c=COLORS[c], label=f"Car {c+1} truth")
        _, sm = oracle[c]
        ax2.plot(*sm.T, c="#181818", lw=1.5)
        valid = np.isfinite(sm[:, 0])
        rms = float(np.sqrt(np.mean(np.sum((sm[valid] - states[valid, c, :2]) ** 2, axis=1))))
        rms_strs.append(f"Car {c+1}: {rms:.4f}")
    ax2.set_aspect("equal")
    ax2.grid(alpha=0.16)
    ax2.set_xlabel("x position")
    ax2.set_ylabel("y position")
    ax2.set_title(f"2D Truth vs Oracle RTS (generic OU prior)\nRMS: {', '.join(rms_strs)}", weight="bold")
    handles = [Line2D([], [], ls="--", lw=2.8, c=COLORS[c], label=f"Car {c+1} truth") for c in range(3)]
    handles += [Line2D([], [], c="#181818", lw=1.5, label="Oracle RTS (generic OU)"), Line2D([], [], ls="", marker="o", c=GRAY, label="False alarm")]
    ax2.legend(handles=handles, frameon=False, loc="best")
    fig.suptitle(f"5-Mode Markov Ground-Vehicle Simulator Sanity Check (seed {seed})", fontsize=14, weight="bold")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path} | N={len(reports)} | switches={[len(s) for s in info['switches']]} | RTS RMS={rms_strs}")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/markov_sanity.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    render_sanity_plot(88003, out)
