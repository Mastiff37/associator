"""Held-out evaluation, varying-J stress test, and visual check-in plots for cold-start model."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from audit_maneuver import angles
from audit_rts import grid_states
from audit_scored_iteration import match_for_reports
from core import Report, pack
from independent_plots import COLORS, GRAY
from maneuver import GRID, MOTION
from sensor_scene import draw
from threeway_scene import scene
from tracklet_rms import evaluate_paths, oracle_paths
from model import TraceSlotAssociator
from train import build_eval_bank, evaluate_bank

TEST_ROOT = 77003
VARYJ_ROOT = 77004


def varying_j_scene(seed: int, drift_rad: float = 0.35, sd: float = 0.004):
    """Perturb each sensor's J smoothly over time (rotating angle + drifting velocity weights)."""
    reports, _, h, y, src, states, sigmas, info = scene(seed, 0.15, measurement_sd=sd)
    rng = np.random.default_rng(seed + 99911)
    views = info["view"]
    k = len(info["operators"])
    # Each sensor rotates smoothly over the 50s window.
    omegas = rng.uniform(-drift_rad, drift_rad, size=k) / 50.0
    v_drifts = rng.normal(0, 0.25, size=(k, 2)) / 50.0
    new_reports = []
    for i, r in enumerate(reports):
        v = int(views[i])
        t = float(r.time)
        ang = omegas[v] * (t - 25.0)
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([[c, -s], [s, c]])
        j = r.J.copy()
        j[:, :2] = j[:, :2] @ rot.T
        j[:, 2:] = j[:, 2:] + v_drifts[v][None, :] * (t - 25.0)
        tick = int(round(t / 0.25))
        if src[i] >= 0:
            z = j @ states[tick, src[i], :4] + rng.normal(0.0, sd, size=r.z.shape)
        else:
            if info["clutter_kind"][i] == "near" and info["clutter_kind"] is not None and states.shape[1] > 0:
                car = int(rng.integers(states.shape[1]))
                z = j @ states[tick, car, :4] + rng.normal(0.0, 0.018, size=r.z.shape)
            else:
                z = rng.normal(0.0, 1.0, size=r.z.shape)
        new_reports.append(Report(t, z, j))
    return new_reports, pack(new_reports), h, y, src, states, sigmas, info


def plot_scene_checkin(d, pred: np.ndarray, out_prefix: Path, title_note: str = ""):
    reports, _, _, _, src, states, noise, info = d
    t = np.array([r.time for r in reports])
    z = np.array([r.z.item() for r in reports])
    k = len(info["operators"])
    mapping = match_for_reports(pred, src)
    dest = np.array([mapping.get(int(g), -1) for g in pred])
    colors = np.array([COLORS[c] if c >= 0 else GRAY for c in src])

    # 1. Measurement-space plot: Raw unordered input vs Cold-Start ML groupings.
    fig, axes = plt.subplots(k, 2, figsize=(15, 2.5 * k + 2.0), sharex=True, sharey="row", squeeze=False)
    for v in range(k):
        mask = info["view"] == v
        # Left: raw unassociated input
        a0 = axes[v, 0]
        a0.scatter(t[mask], z[mask], c=colors[mask], s=20, edgecolors="white", linewidths=0.35)
        a0.set_xlim(-0.6, 50.5)
        a0.grid(alpha=0.14)
        a0.set_ylabel(f"Sensor {v+1} · raw z")
        # Right: cold-start ML partition
        a1 = axes[v, 1]
        for g in np.unique(pred[mask & (pred >= 0)]):
            ix = np.flatnonzero(mask & (pred == g))
            ix = ix[np.argsort(t[ix], kind="stable")]
            car = mapping.get(int(g), -1)
            a1.plot(t[ix], z[ix], color=COLORS[car] if car >= 0 else "#7b328a", lw=1.4, alpha=0.85, zorder=1)
        a1.scatter(t[mask], z[mask], c=colors[mask], s=20, edgecolors="white", linewidths=0.35, zorder=2)
        wrong = mask & (src >= 0) & (pred >= 0) & (src != dest)
        a1.scatter(t[wrong], z[wrong], c="crimson", marker="x", s=48, lw=1.5, zorder=3)
        fp = mask & (src < 0) & (pred >= 0)
        a1.scatter(t[fp], z[fp], edgecolors="#7b328a", facecolors="none", marker="D", s=50, lw=1.4, zorder=4)
        a1.set_xlim(-0.6, 50.5)
        a1.grid(alpha=0.14)
    axes[0, 0].set_title("Input: 100% Unassigned Raw Reports (All-Null)", weight="bold")
    axes[0, 1].set_title("Cold-Start ML Partition (No KF, No R, No Seed)", weight="bold")
    axes[-1, 0].set_xlabel("Elapsed time (s)")
    axes[-1, 1].set_xlabel("Elapsed time (s)")
    handles = [Line2D([], [], ls="", marker="o", color=c, label=f"Car {i+1}") for i, c in enumerate(COLORS[: states.shape[1]])]
    handles += [
        Line2D([], [], ls="", marker="o", color=GRAY, label="False alarm"),
        Line2D([], [], ls="", marker="x", color="crimson", label="Wrong car"),
        Line2D([], [], ls="", marker="D", markerfacecolor="none", color="#7b328a", label="Admitted false alarm"),
    ]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.96), frameon=False)
    fig.suptitle(f"Cold-Start Measurement Association {title_note}", fontsize=16, weight="bold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    meas_path = out_prefix.with_name(out_prefix.name + "_measurements.png")
    fig.savefig(meas_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. 2D Truth vs RTS Trajectories: Oracle RTS vs Cold-Start ML RTS
    oracle_curves = grid_states(reports, noise, src, GRID, MOTION)
    ml_curves = grid_states(reports, noise, pred, GRID, MOTION)
    ev = evaluate_paths(d, pred, oracle_curves)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    all_pts = [states[:, :, :2].reshape(-1, 2)]
    for ax, curves, title in (
        (axes[0], oracle_curves, "Oracle-Association RTS (Reference)"),
        (axes[1], ml_curves, f"Cold-Start ML RTS (cars={ev['covered_cars']}/{ev['truth_count']}, frags={ev['fragments']})"),
    ):
        for c in range(states.shape[1]):
            ax.plot(*states[:, c, :2].T, "--", lw=2.8, c=COLORS[c], alpha=0.85, label=f"Car {c+1} truth")
        for g, (_, sm) in curves.items():
            ax.plot(*sm.T, c="#181818", lw=1.6, alpha=0.95)
            all_pts.append(sm)
        ax.set_title(title, weight="bold")
        ax.set_xlabel("x position")
        ax.set_ylabel("y position")
        ax.grid(alpha=0.16)
    xy = np.concatenate(all_pts)
    xy = xy[np.isfinite(xy).all(1)]
    lo, hi = xy.min(0), xy.max(0)
    pad = np.maximum(0.10 * (hi - lo), 0.015)
    for ax in axes:
        ax.set(xlim=(lo[0] - pad[0], hi[0] + pad[0]), ylim=(lo[1] - pad[1], hi[1] + pad[1]), aspect="equal")
    handles = [Line2D([], [], ls="--", lw=2.8, c=COLORS[c], label=f"Car {c+1} truth") for c in range(states.shape[1])]
    handles.append(Line2D([], [], c="#181818", lw=1.6, label="RTS estimate"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=False)
    fig.suptitle(f"2D RTS Tracks: Oracle vs Cold-Start ML {title_note}", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.89))
    track_path = out_prefix.with_name(out_prefix.name + "_tracks.png")
    fig.savefig(track_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return meas_path, track_path, ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--count", type=int, default=48)
    args = p.parse_args()

    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TraceSlotAssociator(**ck["config"]).eval()
    model.load_state_dict(ck["model"])

    # 1. Held-out fixed-J evaluation (fresh TEST_ROOT).
    test_bank = build_eval_bank(TEST_ROOT, args.count)
    fixed_res = evaluate_bank(model, test_bank)
    print("HELD-OUT FIXED-J:", json.dumps(fixed_res, indent=2))

    # 2. Zero-shot time-varying-J stress test (smoothly rotating J per sensor).
    vj_bank = []
    for seed in draw(VARYJ_ROOT, 7, 0, 24):
        d = varying_j_scene(seed, drift_rad=0.35, sd=0.004)
        vj_bank.append((seed, d, oracle_paths(d)))
    vj_res = evaluate_bank(model, vj_bank)
    print("ZERO-SHOT VARYING-J (0.35 rad drift):", json.dumps(vj_res, indent=2))

    # 3. Pick a representative 3-car turning scene from held-out bank and plot!
    picked = None
    for seed, d, _ in test_bank:
        if d[5].shape[1] != 3:
            continue
        if any(np.any(valid & (abs(a) >= np.pi / 4)) for a, valid in (angles(s[:, :2]) for s in d[5].transpose(1, 0, 2))):
            picked = (seed, d)
            break
    if picked is None:
        picked = next((seed, d) for seed, d, _ in test_bank if d[5].shape[1] == 3)
    seed, d = picked
    pred = model.predict(d[1])
    meas_p, track_p, ev_p = plot_scene_checkin(d, pred, args.out_dir / "heldout_turn", title_note=f"· 3-car turn (seed {seed})")

    # Also plot the exact quickcheck scene (987328041328375422107) for direct comparison with baseline.pt!
    qc_seed = 987328041328375422107
    d_qc = scene(qc_seed, 0.15)
    pred_qc = model.predict(d_qc[1])
    meas_qc, track_qc, ev_qc = plot_scene_checkin(d_qc, pred_qc, args.out_dir / "quickcheck_scene", title_note="· Baseline 714-report scene")

    summary = dict(
        checkpoint=str(args.checkpoint),
        step=ck.get("step"),
        scenes_trained=ck.get("scenes"),
        heldout_fixed_j=fixed_res,
        zeroshot_varying_j=vj_res,
        plotted_heldout_seed=seed,
        plotted_heldout_eval=ev_p,
        plotted_quickcheck_eval=ev_qc,
        plots=[str(meas_p), str(track_p), str(meas_qc), str(track_qc)],
    )
    (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved eval_summary.json and plots to", args.out_dir)


if __name__ == "__main__":
    main()
