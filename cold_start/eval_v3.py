"""Evaluate Phase 1C/V3 across all 6 frozen held-out test regimes (0-3 and 0-6 cars) and render plots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from eval_harness import (
    evaluate_model_bank,
    format_by_n_markdown_table,
    format_metrics_markdown_table,
)
from maneuver import MOTION
from markov_scene import MARKOV_EVAL_MOTION, markov_scene
from model_v3 import load_phase1_checkpoint
from plot_checkin import plot_scene_checkin
from roots import (
    PLOT_DOMAIN,
    PLOT_MARKOV06_ROOT,
    TEST_MARKOV03_FIXED_ROOT,
    TEST_MARKOV03_VARYJ_ROOT,
    TEST_MARKOV06_FIXED_ROOT,
    TEST_MARKOV06_VARYJ_ROOT,
    TEST_THREEWAY_FIXED_ROOT,
    TEST_THREEWAY_VARYJ_ROOT,
    build_markov_bank,
    build_threeway_bank,
    draw,
)
from threeway_scene import scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--plot-dir", type=Path, default=None)
    args = p.parse_args()

    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, ck = load_phase1_checkpoint(args.checkpoint)

    regimes = [
        ("3WAY 0-3 Fixed-J (77003)", build_threeway_bank(TEST_THREEWAY_FIXED_ROOT, 48, varying_j=False)),
        ("3WAY 0-3 Vary-J (77004)", build_threeway_bank(TEST_THREEWAY_VARYJ_ROOT, 24, varying_j=True)),
        ("MKV5 0-3 Fixed-J (88003)", build_markov_bank(TEST_MARKOV03_FIXED_ROOT, 48, varying_j=False, max_cars=3)),
        ("MKV5 0-3 Vary-J (88004)", build_markov_bank(TEST_MARKOV03_VARYJ_ROOT, 24, varying_j=True, max_cars=3)),
        ("MKV5 0-6 Fixed-J (99003)", build_markov_bank(TEST_MARKOV06_FIXED_ROOT, 56, varying_j=False, max_cars=6)),
        ("MKV5 0-6 Vary-J (99004)", build_markov_bank(TEST_MARKOV06_VARYJ_ROOT, 28, varying_j=True, max_cars=6)),
    ]

    results = {}
    rows = []
    for name, bank in regimes:
        res = evaluate_model_bank(model, bank)
        results[name] = res
        rows.append((name, res))
        print(
            f"{name:26s} | cars={res['cars_covered']:3d}/{res['cars_total']:3d} ({100*res['car_coverage']:5.1f}%) | "
            f"cov={res['epoch_coverage']:.3f} | acc={res['real_accuracy']:.3f} | pur={res['purity']:.3f} | "
            f"cl_fp={res['clutter_fp_rate']:.3f} | empty={res['empty_clean']}/{res['empty_total']} | "
            f"frags={res['fragments']:2d} | med_rms={res['median_car_rms']} (or={res['oracle_median_rms']})",
            flush=True,
        )

    # Render representative visual check-in plots (3-car 3WAY turn + 5-car Markov5 varying-J!)
    plot_root = args.plot_dir if args.plot_dir is not None else args.out_dir
    plot_root.mkdir(parents=True, exist_ok=True)

    d_tw = scene(338664699640046395, 0.15)
    p_tw = model.predict(d_tw[1])
    m1, t1 = plot_scene_checkin(d_tw, p_tw, MOTION, plot_root / "v3_heldout_3way_turn", "Phase 1C/V3 · 3-car turn")

    s5 = draw(PLOT_MARKOV06_ROOT, PLOT_DOMAIN, 0, 8)[5]
    d_mk5 = markov_scene(s5, n_cars=5, varying_j=True)
    p_mk5 = model.predict(d_mk5[1])
    m2, t2 = plot_scene_checkin(d_mk5, p_mk5, MARKOV_EVAL_MOTION, plot_root / "v3_markov5_5car_varyj", "Phase 1C/V3 · 5-car Markov5 Varying-J")

    summary = dict(
        checkpoint=str(args.checkpoint),
        step=ck.get("step"),
        scenes_trained=ck.get("scenes"),
        results=results,
        markdown_table=format_metrics_markdown_table(rows),
        by_n_mk06_fixed=format_by_n_markdown_table(results["MKV5 0-6 Fixed-J (99003)"]),
        plots=[str(m1), str(t1), str(m2), str(t2)],
    )
    (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + summary["markdown_table"])
    print("\nMKV5 0-6 Fixed-J by_n:\n" + summary["by_n_mk06_fixed"])


if __name__ == "__main__":
    main()
