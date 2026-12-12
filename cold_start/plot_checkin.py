"""12-color visual check-in plotting and brain artifact helper for 0-6 car association.

Replaces the 3-color limitation of `raw_operator/independent_plots.py` (which remains
strictly read-only) with a 12-color colorblind-safe palette (`COLORS_12`), safe
0-car empty-scene and multi-row report handling, optional 3-column Phase 1 vs Phase 2
measurement panels, and 2D Oracle vs ML RTS track plots.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT / "raw_operator"), str(ROOT / "cold_start")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from audit_rts import grid_states
from audit_scored_iteration import match_for_reports
from maneuver import GRID

if __package__:
    from .eval_harness import evaluate_paths_with_motion
else:
    from eval_harness import evaluate_paths_with_motion


BRAIN_ARTIFACT_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "33fbc9b9-532a-4f47-9d06-9065bcb9472a"
)

# 12 distinct, high-contrast, colorblind-safe hex colors:
# - Indices 0..2 match raw_operator/independent_plots.py for visual continuity.
# - Indices 0..5 are the canonical Okabe-Ito 6-color categorical set (for 0-6 car scenes).
# - Indices 6..11 extend cleanly via Paul Tol high-contrast tones for up to num_slots=12.
# - Deliberately excludes GRAY (#777777), CLUTTER_PURPLE (#7b328a), crimson (#dc143c), and RTS_BLACK (#181818).
COLORS_12: list[str] = [
    "#0072b2",  # 0: Okabe-Ito blue        (Car 1)
    "#d55e00",  # 1: Okabe-Ito vermilion   (Car 2)
    "#00865e",  # 2: Okabe-Ito green       (Car 3)
    "#e69f00",  # 3: Okabe-Ito amber       (Car 4)
    "#cc79a7",  # 4: Okabe-Ito pink        (Car 5)
    "#56b4e9",  # 5: Okabe-Ito sky blue    (Car 6)
    "#332288",  # 6: Tol indigo            (Car 7 / Slot 7)
    "#999933",  # 7: Tol olive             (Car 8 / Slot 8)
    "#8c564b",  # 8: Warm brown            (Car 9 / Slot 9)
    "#44aa99",  # 9: Tol teal              (Car 10 / Slot 10)
    "#882255",  # 10: Tol wine             (Car 11 / Slot 11)
    "#66a61e",  # 11: Leaf green           (Car 12 / Slot 12)
]

GRAY = "#777777"
CLUTTER_PURPLE = "#7b328a"
WRONG_RED = "crimson"
RTS_BLACK = "#181818"


def _color_for(idx: int) -> str:
    return COLORS_12[int(idx) % len(COLORS_12)]


def _z_scalar(report) -> float:
    arr = np.asarray(report.z, dtype=float).ravel()
    return float(arr[0]) if arr.size else 0.0


def plot_scene_checkin(
    data,
    pred: np.ndarray,
    motion,
    out_prefix: str | Path,
    title_prefix: str = "",
    pred_phase1: np.ndarray | None = None,
) -> tuple[Path, Path]:
    """Generate measurement-association and 2D Oracle-vs-ML RTS track check-in PNGs.

    Parameters
    ----------
    data:
        Standard 8-tuple `(reports, raw, h, y, src, states, noise, info)`.
    pred:
        1D integer array of length `len(reports)` (`-1` for clutter, `>= 0` for slot IDs).
    motion:
        `VehicleMotion` used by RTS smoothing (`MOTION` or `MARKOV_EVAL_MOTION`).
    out_prefix:
        Output path prefix; writes `<prefix>_measurements.png` and `<prefix>_tracks.png`.
    title_prefix:
        Optional prefix prepended to figure suptitles.
    pred_phase1:
        Optional Phase 1 prediction array of length `len(reports)`. When provided,
        `*_measurements.png` renders 3 columns (`Raw` | `Phase 1` | `Phase 2`);
        otherwise renders 2 columns (`Raw` | `Predicted`).

    Returns
    -------
    tuple[Path, Path]
        `(meas_path, tracks_path)`.
    """
    out_prefix_p = Path(out_prefix)
    out_prefix_p.parent.mkdir(parents=True, exist_ok=True)

    reports, _, _, _, src, states, noise, info = data
    n_reports = len(reports)
    src_arr = np.asarray(src, dtype=int).reshape(-1)
    pred_arr = np.asarray(pred, dtype=int).reshape(-1)
    if len(pred_arr) != n_reports:
        raise ValueError(f"len(pred)={len(pred_arr)} does not match len(reports)={n_reports}")

    pred_p1_arr: np.ndarray | None = None
    if pred_phase1 is not None:
        pred_p1_arr = np.asarray(pred_phase1, dtype=int).reshape(-1)
        if len(pred_p1_arr) != n_reports:
            raise ValueError(
                f"len(pred_phase1)={len(pred_p1_arr)} does not match len(reports)={n_reports}"
            )

    t = np.array([float(r.time) for r in reports], dtype=float) if n_reports else np.zeros(0, dtype=float)
    z = np.array([_z_scalar(r) for r in reports], dtype=float) if n_reports else np.zeros(0, dtype=float)

    info_dict = info if isinstance(info, dict) else {}
    if "view" in info_dict and info_dict["view"] is not None:
        views = np.asarray(info_dict["view"], dtype=int).reshape(-1)
    else:
        views = np.zeros(n_reports, dtype=int)

    if "operators" in info_dict and info_dict["operators"] is not None and len(info_dict["operators"]) > 0:
        k = int(len(info_dict["operators"]))
    else:
        k = max(1, int(views.max()) + 1) if len(views) else 1

    n_cars = int(states.shape[1])
    dot_colors = (
        np.array([_color_for(c) if c >= 0 else GRAY for c in src_arr], dtype=object)
        if n_reports
        else np.empty(0, dtype=object)
    )
    t_max = max(50.0, float(t.max())) if n_reports else 50.0
    xlim = (-0.6, t_max + 0.5)
    prefix_str = f"{title_prefix.strip()} · " if title_prefix and title_prefix.strip() else ""
    vary_j_tag = " [vary-J]" if info_dict.get("varying_j", False) else ""

    # -----------------------------------------------------------------------
    # Figure 1: Per-sensor measurement traces (*_measurements.png)
    # -----------------------------------------------------------------------
    meas_path = out_prefix_p.with_name(out_prefix_p.name + "_measurements.png")
    if pred_p1_arr is None:
        ncols = 2
        figsize = (15.0, 2.4 * k + 2.2)
        col_headers = [
            "Input: Unassigned Raw Reports (All-Null)",
            "Predicted Partition",
        ]
        pred_cols = [(1, pred_arr)]
    else:
        ncols = 3
        figsize = (20.5, 2.4 * k + 2.2)
        col_headers = [
            "Input: Unassigned Raw Reports (All-Null)",
            "Phase 1 Cold-Start Partition",
            "Phase 2 Refined Partition",
        ]
        pred_cols = [(1, pred_p1_arr), (2, pred_arr)]

    col_meta: list[tuple[int, np.ndarray, dict[int, int], np.ndarray]] = []
    for col_idx, p_col in pred_cols:
        mapping = match_for_reports(p_col, src_arr)
        dest = (
            np.array([mapping.get(int(g), -1) for g in p_col], dtype=int)
            if n_reports
            else np.zeros(0, dtype=int)
        )
        col_meta.append((col_idx, p_col, mapping, dest))

    fig, axes = plt.subplots(k, ncols, figsize=figsize, sharex=True, sharey="row", squeeze=False)
    try:
        for col_idx, header in enumerate(col_headers):
            axes[0, col_idx].set_title(header, fontsize=12.5, weight="bold")

        for v in range(k):
            mask = views == v
            ax0 = axes[v, 0]
            if mask.any():
                ax0.scatter(
                    t[mask],
                    z[mask],
                    c=dot_colors[mask].tolist(),
                    s=20,
                    edgecolors="white",
                    linewidths=0.35,
                )
            ax0.set_xlim(*xlim)
            ax0.grid(alpha=0.14)
            ax0.set_ylabel(f"Sensor {v + 1} · z")

            for col_idx, p_col, mapping, dest in col_meta:
                ax = axes[v, col_idx]
                active_groups = np.unique(p_col[mask & (p_col >= 0)]) if mask.any() else np.empty(0, dtype=int)
                for g in active_groups:
                    ix = np.flatnonzero(mask & (p_col == g))
                    ix = ix[np.argsort(t[ix], kind="stable")]
                    car = mapping.get(int(g), -1)
                    line_color = _color_for(car) if car >= 0 else CLUTTER_PURPLE
                    ax.plot(t[ix], z[ix], color=line_color, lw=1.4, alpha=0.85, zorder=1)
                if mask.any():
                    ax.scatter(
                        t[mask],
                        z[mask],
                        c=dot_colors[mask].tolist(),
                        s=20,
                        edgecolors="white",
                        linewidths=0.35,
                        zorder=2,
                    )
                    wrong = mask & (src_arr >= 0) & (p_col >= 0) & (src_arr != dest)
                    if wrong.any():
                        ax.scatter(
                            t[wrong],
                            z[wrong],
                            c=WRONG_RED,
                            marker="x",
                            s=48,
                            linewidths=1.5,
                            zorder=3,
                        )
                    fp = mask & (src_arr < 0) & (p_col >= 0)
                    if fp.any():
                        ax.scatter(
                            t[fp],
                            z[fp],
                            edgecolors=CLUTTER_PURPLE,
                            facecolors="none",
                            marker="D",
                            s=50,
                            linewidths=1.4,
                            zorder=4,
                        )
                ax.set_xlim(*xlim)
                ax.grid(alpha=0.14)

        for col_idx in range(ncols):
            axes[-1, col_idx].set_xlabel("Elapsed time (s)")

        handles = [
            Line2D([], [], ls="", marker="o", color=_color_for(i), label=f"Car {i + 1}")
            for i in range(n_cars)
        ] + [
            Line2D([], [], ls="", marker="o", color=GRAY, label="False alarm"),
            Line2D([], [], ls="", marker="x", color=WRONG_RED, mew=1.6, label="Wrong car"),
            Line2D(
                [],
                [],
                ls="",
                marker="D",
                mfc="none",
                mec=CLUTTER_PURPLE,
                mew=1.4,
                label="Admitted false alarm",
            ),
        ]
        ncol = min(len(handles), 5)
        fig.suptitle(
            f"{prefix_str}Measurement Association ({n_cars} cars{vary_j_tag})",
            fontsize=15,
            weight="bold",
        )
        fig.legend(
            handles=handles,
            ncol=ncol,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            frameon=False,
        )
        fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.89 if len(handles) <= 5 else 0.86))
        fig.savefig(meas_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)

    # -----------------------------------------------------------------------
    # Figure 2: 2D Oracle RTS vs ML RTS tracks (*_tracks.png)
    # -----------------------------------------------------------------------
    tracks_path = out_prefix_p.with_name(out_prefix_p.name + "_tracks.png")
    oracle_curves = grid_states(reports, noise, src_arr, GRID, motion)
    ml_curves = grid_states(reports, noise, pred_arr, GRID, motion)
    ev = evaluate_paths_with_motion(data, pred_arr, oracle_curves, motion)

    per_car_sq: dict[int, float] = {}
    per_car_or: dict[int, float] = {}
    per_car_cnt: dict[int, int] = {}
    for tr in ev["tracklets"]:
        c_len = int(tr.get("common", 0))
        if c_len > 0 and "rms" in tr and "oracle_rms" in tr:
            car = int(tr["car"])
            per_car_sq[car] = per_car_sq.get(car, 0.0) + (float(tr["rms"]) ** 2) * c_len
            per_car_or[car] = per_car_or.get(car, 0.0) + (float(tr["oracle_rms"]) ** 2) * c_len
            per_car_cnt[car] = per_car_cnt.get(car, 0) + c_len

    car_rms = [math.sqrt(per_car_sq[c] / cnt) for c, cnt in per_car_cnt.items()]
    oracle_car_rms = [math.sqrt(per_car_or[c] / cnt) for c, cnt in per_car_cnt.items()]
    med_rms_str = f"{float(np.median(car_rms)):.4f}" if car_rms else "n/a"
    ora_rms_str = f"{float(np.median(oracle_car_rms)):.4f}" if oracle_car_rms else "n/a"

    pur_den = int(ev["member_purity_denominator"])
    pur_num = int(ev["member_purity_numerator"])
    pur_str = f"{100.0 * pur_num / pur_den:.1f}%" if pur_den > 0 else "n/a"

    left_title = f"Oracle-Association RTS (med_rms={ora_rms_str})"
    right_title = (
        f"ML RTS (cars={ev['covered_cars']}/{ev['truth_count']}, "
        f"frags={ev['fragments']}, med_rms={med_rms_str}, pur={pur_str})"
    )

    fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 6.0))
    try:
        all_pts: list[np.ndarray] = []
        if n_cars > 0:
            all_pts.append(states[:, :, :2].reshape(-1, 2))

        for ax, curves, panel_title in (
            (axes2[0], oracle_curves, left_title),
            (axes2[1], ml_curves, right_title),
        ):
            for c in range(n_cars):
                ax.plot(*states[:, c, :2].T, "--", lw=2.6, c=_color_for(c), alpha=0.85)
            for _, (_, sm) in curves.items():
                ax.plot(*sm.T, c=RTS_BLACK, lw=1.6, alpha=0.95)
                all_pts.append(sm)
            ax.set_title(panel_title, weight="bold", fontsize=11.5)
            ax.set_xlabel("x position")
            ax.set_ylabel("y position")
            ax.grid(alpha=0.16)

        finite_chunks: list[np.ndarray] = []
        for pts in all_pts:
            arr = np.asarray(pts, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] > 0:
                good = arr[np.isfinite(arr).all(axis=1)]
                if good.shape[0] > 0:
                    finite_chunks.append(good)
        if finite_chunks:
            xy = np.concatenate(finite_chunks, axis=0)
            lo, hi = xy.min(axis=0), xy.max(axis=0)
            pad = np.maximum(0.10 * (hi - lo), 0.015)
            xlim_2d = (float(lo[0] - pad[0]), float(hi[0] + pad[0]))
            ylim_2d = (float(lo[1] - pad[1]), float(hi[1] + pad[1]))
        else:
            xlim_2d, ylim_2d = (-1.0, 1.0), (-1.0, 1.0)

        for ax in axes2:
            ax.set(xlim=xlim_2d, ylim=ylim_2d, aspect="equal")

        if n_cars == 0:
            if len(oracle_curves) == 0:
                axes2[0].text(
                    0.5,
                    0.5,
                    "Empty scene (0 true cars)",
                    transform=axes2[0].transAxes,
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="#555555",
                )
            if len(ml_curves) == 0:
                n_fp = int((pred_arr >= 0).sum())
                msg = (
                    "Clean empty scene (0 FP)"
                    if n_fp == 0
                    else f"0 cars ({n_fp} singleton FP)"
                )
                axes2[1].text(
                    0.5,
                    0.5,
                    msg,
                    transform=axes2[1].transAxes,
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="#00865e" if n_fp == 0 else CLUTTER_PURPLE,
                )

        handles2 = [
            Line2D([], [], ls="--", lw=2.6, c=_color_for(c), label=f"Car {c + 1} truth")
            for c in range(n_cars)
        ] + [Line2D([], [], c=RTS_BLACK, lw=1.6, label="RTS estimate")]
        ncol2 = min(len(handles2), 4)
        fig2.legend(
            handles=handles2,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=ncol2,
            frameon=False,
        )
        fig2.suptitle(
            f"{prefix_str}2D RTS Tracks: Oracle vs ML ({n_cars} cars{vary_j_tag})",
            fontsize=14,
            weight="bold",
        )
        fig2.tight_layout(rect=(0.0, 0.01, 1.0, 0.88 if len(handles2) <= 4 else 0.84))
        fig2.savefig(tracks_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig2)

    return meas_path, tracks_path


def write_checkin_artifact(
    artifact_path: str | Path,
    title: str,
    summary_md: str,
    plot_paths: Sequence[str | Path | tuple[str, str | Path]],
) -> Path:
    """Atomically write a user-facing markdown check-in report referencing check-in PNGs."""
    art_path = Path(artifact_path)
    art_path.parent.mkdir(parents=True, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    sections: list[str] = [
        f"# {title.strip()}",
        f"_Updated: {ts}_",
    ]
    if summary_md and summary_md.strip():
        sections.append(summary_md.strip())

    if plot_paths:
        plot_lines = ["## Visual Check-In Plots", ""]
        for item in plot_paths:
            if isinstance(item, tuple) and len(item) == 2:
                caption, raw_path = str(item[0]).strip(), Path(item[1]).resolve()
            else:
                raw_path = Path(item).resolve()
                caption = raw_path.stem.replace("_", " ").strip().title()
            plot_lines.append(f"![{caption}]({raw_path})")
            plot_lines.append("")
        sections.append("\n".join(plot_lines).rstrip())

    content = "\n\n".join(sections) + "\n"
    tmp_path = art_path.with_name(art_path.name + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(art_path)
    return art_path
