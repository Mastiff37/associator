"""Held-out evaluation and check-in plots for Phase 1B TraceSlotAssociatorV2 across all 4 regimes."""
from __future__ import annotations

import argparse
import json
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

from audit_rts import grid_states
from audit_scored_iteration import match_for_reports
from eval_and_plot import TEST_ROOT, VARYJ_ROOT, varying_j_scene
from independent_plots import COLORS, GRAY
from maneuver import GRID, MOTION
from markov_scene import MARKOV_EVAL_MOTION, markov_scene
from model_v2 import TraceSlotAssociatorV2
from sensor_scene import draw
from threeway_scene import scene
from tracklet_rms import oracle_paths
from train_v2 import build_markov_bank, build_threeway_bank, evaluate_bank_general, evaluate_paths_with_motion

MARKOV_TEST_ROOT = 88003
MARKOV_VARYJ_ROOT = 88004


def plot_checkin(d, pred: np.ndarray, motion, out_prefix: Path, title_note: str = ""):
    reports, _, _, _, src, states, noise, info = d
    t = np.array([r.time for r in reports])
    z = np.array([r.z.item() for r in reports])
    k = len(info["operators"])
    mapping = match_for_reports(pred, src)
    dest = np.array([mapping.get(int(g), -1) for g in pred])
    colors = np.array([COLORS[c] if c >= 0 else GRAY for c in src])

    fig, axes = plt.subplots(k, 2, figsize=(15, 2.5 * k + 2.0), sharex=True, sharey="row", squeeze=False)
    for v in range(k):
        mask = info["view"] == v
        a0 = axes[v, 0]
        a0.scatter(t[mask], z[mask], c=colors[mask], s=20, edgecolors="white", linewidths=0.35)
        a0.set_xlim(-0.6, 50.5)
        a0.grid(alpha=0.14)
        a0.set_ylabel(f"Sensor {v+1} · raw z")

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
    axes[0, 1].set_title("Phase 1B Cold-Start ML Partition (Pure ML, No KF/R/Seed)", weight="bold")
    axes[-1, 0].set_xlabel("Elapsed time (s)")
    axes[-1, 1].set_xlabel("Elapsed time (s)")
    handles = [Line2D([], [], ls="", marker="o", color=c, label=f"Car {i+1}") for i, c in enumerate(COLORS[: states.shape[1]])]
    handles += [
        Line2D([], [], ls="", marker="o", color=GRAY, label="False alarm"),
        Line2D([], [], ls="", marker="x", color="crimson", label="Wrong car"),
        Line2D([], [], ls="", marker="D", markerfacecolor="none", color="#7b328a", label="Admitted false alarm"),
    ]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.96), frameon=False)
    fig.suptitle(f"Phase 1B Cold-Start Measurement Association {title_note}", fontsize=15, weight="bold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    meas_path = out_prefix.with_name(out_prefix.name + "_measurements.png")
    fig.savefig(meas_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    oracle_curves = grid_states(reports, noise, src, GRID, motion)
    ml_curves = grid_states(reports, noise, pred, GRID, motion)
    ev = evaluate_paths_with_motion(d, pred, oracle_curves, motion)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    all_pts = [states[:, :, :2].reshape(-1, 2)]
    for ax, curves, title in (
        (axes[0], oracle_curves, "Oracle-Association RTS (Reference)"),
        (axes[1], ml_curves, f"Phase 1B Cold-Start ML RTS (cars={ev['covered_cars']}/{ev['truth_count']}, frags={ev['fragments']})"),
    ):
        for c in range(states.shape[1]):
            ax.plot(*states[:, c, :2].T, "--", lw=2.8, c=COLORS[c], alpha=0.85)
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
    fig.suptitle(f"2D RTS Tracks: Oracle vs Phase 1B Cold-Start ML {title_note}", fontsize=14, weight="bold")
    fig.tight_layout(rect=(0, 0.02, 1, 0.89))
    track_path = out_prefix.with_name(out_prefix.name + "_tracks.png")
    fig.savefig(track_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return meas_path, track_path, ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out_dir", type=Path)
    args = p.parse_args()

    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TraceSlotAssociatorV2(**ck["config"]).eval()
    model.load_state_dict(ck["model"])

    # 1. Held-out threeway_scene fixed-J (exact same 48 scenes as Phase 1!)
    tw_bank = build_threeway_bank(TEST_ROOT, 48)
    res_tw = evaluate_bank_general(model, tw_bank)
    print("HELD-OUT 3WAY FIXED-J:", json.dumps(res_tw, indent=2))

    # 2. Held-out threeway_scene varying-J (exact same 24 scenes as Phase 1!)
    tw_vj = []
    for s in draw(VARYJ_ROOT, 7, 0, 24):
        d = varying_j_scene(s, drift_rad=0.35, sd=0.004)
        tw_vj.append((s, d, oracle_paths(d), MOTION))
    res_tw_vj = evaluate_bank_general(model, tw_vj)
    print("HELD-OUT 3WAY VARYING-J:", json.dumps(res_tw_vj, indent=2))

    # 3. Held-out 5-mode Markov fixed-J (48 scenes)
    mk_bank = build_markov_bank(MARKOV_TEST_ROOT, 48, varying_j=False)
    res_mk = evaluate_bank_general(model, mk_bank)
    print("HELD-OUT MARKOV5 FIXED-J:", json.dumps(res_mk, indent=2))

    # 4. Held-out 5-mode Markov varying-J (24 scenes)
    mk_vj = build_markov_bank(MARKOV_VARYJ_ROOT, 24, varying_j=True)
    res_mk_vj = evaluate_bank_general(model, mk_vj)
    print("HELD-OUT MARKOV5 VARYING-J:", json.dumps(res_mk_vj, indent=2))

    # Plots: (a) Exact same Phase 1 held-out 3-car turning scene (seed 338664699640046395)
    d_tw = scene(338664699640046395, 0.15)
    p_tw = model.predict(d_tw[1])
    m1, t1, ev1 = plot_checkin(d_tw, p_tw, MOTION, args.out_dir / "v2_heldout_turn", "· 3-car turn (same seed as Phase 1)")

    # (b) Held-out 5-mode Markov 3-car scene (seed 88003, same seed as sanity check!)
    d_mk = markov_scene(88003, n_cars=3, varying_j=False)
    p_mk = model.predict(d_mk[1])
    m2, t2, ev2 = plot_checkin(d_mk, p_mk, MARKOV_EVAL_MOTION, args.out_dir / "v2_markov5_scene", "· 5-mode Markov 3-car scene (seed 88003)")

    summary = dict(
        checkpoint=str(args.checkpoint),
        step=ck.get("step"),
        scenes_trained=ck.get("scenes"),
        threeway_fixed_j=res_tw,
        threeway_varying_j=res_tw_vj,
        markov5_fixed_j=res_mk,
        markov5_varying_j=res_mk_vj,
        plots=[str(m1), str(t1), str(m2), str(t2)],
    )
    (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved V2 eval_summary.json and plots to", args.out_dir)


if __name__ == "__main__":
    main()
