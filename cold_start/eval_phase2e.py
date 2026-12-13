"""Full 6-regime held-out evaluation, 6-pass oscillation audit, and visual check-in plots for Phase 2E."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from eval_harness import (
    evaluate_predictions_bank,
    format_by_n_markdown_table,
    format_metrics_markdown_table,
)
from maneuver import MOTION
from markov_scene import MARKOV_EVAL_MOTION, markov_scene
from model_v3 import load_phase1_checkpoint
from phase2e_refiner import load_phase2_checkpoint, run_phase2e_pipeline
from phase2f_refiner import load_phase2f_checkpoint, run_phase2f_pipeline
from phase2g_refiner import load_phase2g_checkpoint, run_phase2g_pipeline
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


def _logits_to_pred(logits: torch.Tensor) -> np.ndarray:
    a = logits.argmax(dim=-1).detach().cpu().numpy()
    K = logits.shape[-1] - 1
    return np.where(a == K, -1, a)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Phase 2E/2F Refiner on 6 frozen test regimes")
    p.add_argument("phase2_checkpoint", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--phase1", type=Path, default=None)
    p.add_argument("--n-passes", type=int, default=None)
    p.add_argument("--plot-dir", type=Path, default=None)
    args = p.parse_args()

    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ck_raw = torch.load(args.phase2_checkpoint, map_location="cpu", weights_only=True)
    arch = ck_raw.get("config", {}).get("arch", "ClosedLoopKFRefinerV2")
    if arch == "ClosedLoopKFRefinerV3":
        refiner, ck2 = load_phase2f_checkpoint(args.phase2_checkpoint)
        run_pipe = run_phase2f_pipeline
    elif arch == "ClosedLoopKFRefinerV2Plus":
        refiner, ck2 = load_phase2g_checkpoint(args.phase2_checkpoint)
        run_pipe = run_phase2g_pipeline
    else:
        refiner, ck2 = load_phase2_checkpoint(args.phase2_checkpoint)
        run_pipe = run_phase2e_pipeline

    p1_path = args.phase1 if args.phase1 is not None else Path(ck2["phase1_checkpoint"])
    p1_model, _ = load_phase1_checkpoint(p1_path)

    n_passes = args.n_passes if args.n_passes is not None else int(ck2.get("n_passes", 6))
    contam_schedule = ck2.get("contam_schedule", None)
    kf_kwargs = ck2.get(
        "kf_kwargs",
        dict(weight_mode="conf_argmax", weight_gamma=1.5, w_min=0.05, clutter_scale=1.0, robust_df=0.0),
    )

    @torch.inference_mode()
    def predict_fn(data, motion):
        reports, raw, _, _, _, _, sigmas, _ = data
        res = run_pipe(
            p1_model,
            refiner,
            reports,
            raw,
            sigmas,
            motion,
            n_passes=n_passes,
            kf_kwargs=kf_kwargs,
            contam_schedule=contam_schedule,
            detach_phase1=True,
        )
        return res["pred"]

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
        res = evaluate_predictions_bank(bank, predict_fn)
        results[name] = res
        rows.append((name, res))
        print(
            f"{name:26s} | cars={res['cars_covered']:3d}/{res['cars_total']:3d} ({100*res['car_coverage']:5.1f}%) | "
            f"cov={res['epoch_coverage']:.3f} | acc={res['real_accuracy']:.3f} | pur={res['purity']:.3f} | "
            f"cl_fp={res['clutter_fp_rate']:.3f} | empty={res['empty_clean']}/{res['empty_total']} | "
            f"frags={res['fragments']:2d} | med_rms={res['median_car_rms']} (or={res['oracle_median_rms']}, ratio={res['median_rms_ratio']})",
            flush=True,
        )

    # 6-pass oscillation audit on 16 scenes from MKV5 0-6 Fixed-J
    two_cycles = 0
    mean_final_flips = []
    if contam_schedule:
        sched6 = (list(contam_schedule) + [contam_schedule[-1]] * 6)[:6]
    else:
        sched6 = None
    with torch.inference_mode():
        for _, d, motion in regimes[4][1][:16]:
            reports, raw, _, _, _, _, sigmas, _ = d
            out6 = run_pipe(
                p1_model,
                refiner,
                reports,
                raw,
                sigmas,
                motion,
                n_passes=6,
                kf_kwargs=kf_kwargs,
                contam_schedule=sched6,
                detach_phase1=True,
            )
            preds = [_logits_to_pred(lg) for lg in out6["pass_logits"]]
            if len(preds) >= 3 and np.array_equal(preds[-1], preds[-3]) and not np.array_equal(preds[-1], preds[-2]):
                two_cycles += 1
            mean_final_flips.append(
                float(np.mean(preds[-1] != preds[-2])) if len(preds) >= 2 and len(preds[-1]) else 0.0
            )
    osc = dict(
        probes=16,
        persistent_two_cycles=two_cycles,
        mean_pass5_to_6_flip_rate=round(float(np.mean(mean_final_flips)), 4),
    )
    print("6-pass oscillation audit:", osc, flush=True)

    # Render 3-column visual check-in plots (Input All-Null | Phase 1 | Phase 2) + 2D RTS tracks
    plot_root = args.plot_dir if args.plot_dir is not None else args.out_dir
    plot_root.mkdir(parents=True, exist_ok=True)
    plot_files = []
    ver_tag = "Phase 2F" if arch == "ClosedLoopKFRefinerV3" else ("Phase 2G" if arch == "ClosedLoopKFRefinerV2Plus" else "Phase 2E")

    def render_case(d, motion, stem, title):
        reports, raw, _, _, _, _, sigmas, _ = d
        with torch.inference_mode():
            p1_lg = p1_model(raw)
            pred_p1 = _logits_to_pred(p1_lg)
            out = run_pipe(
                p1_model,
                refiner,
                reports,
                raw,
                sigmas,
                motion,
                n_passes=n_passes,
                kf_kwargs=kf_kwargs,
                contam_schedule=contam_schedule,
                detach_phase1=True,
            )
        m_p, t_p = plot_scene_checkin(
            d, out["pred"], motion, plot_root / stem, title, pred_phase1=pred_p1
        )
        plot_files.extend([str(m_p), str(t_p)])

    render_case(scene(338664699640046395, 0.15), MOTION, "p2_3way_turn", f"{ver_tag} Cold-Start · 3WAY 3-Car Turn")
    render_case(
        markov_scene(88003, n_cars=3, varying_j=False),
        MARKOV_EVAL_MOTION,
        "p2_markov5_3car",
        f"{ver_tag} Cold-Start · Markov5 3-Car (seed 88003)",
    )
    plot_seeds = draw(PLOT_MARKOV06_ROOT, PLOT_DOMAIN, 0, 8)
    render_case(
        markov_scene(plot_seeds[5], n_cars=5, varying_j=True),
        MARKOV_EVAL_MOTION,
        "p2_markov5_5car_varyj",
        f"{ver_tag} Cold-Start · Markov5 5-Car Varying-J",
    )
    render_case(
        markov_scene(plot_seeds[6], n_cars=6, varying_j=False),
        MARKOV_EVAL_MOTION,
        "p2_markov5_6car_fixed",
        f"{ver_tag} Cold-Start · Markov5 6-Car Fixed-J",
    )

    summary = dict(
        phase2_checkpoint=str(args.phase2_checkpoint),
        phase1_checkpoint=str(p1_path),
        step=ck2.get("step"),
        scenes_trained=ck2.get("scenes_seen", ck2.get("scenes")),
        n_passes=n_passes,
        oscillation_audit=osc,
        results=results,
        markdown_table=format_metrics_markdown_table(rows),
        by_n_mk06_fixed=format_by_n_markdown_table(results["MKV5 0-6 Fixed-J (99003)"]),
        by_n_mk06_varyj=format_by_n_markdown_table(results["MKV5 0-6 Vary-J (99004)"]),
        plots=plot_files,
    )
    (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + summary["markdown_table"])
    print("\nMKV5 0-6 Fixed-J by_n:\n" + summary["by_n_mk06_fixed"])


if __name__ == "__main__":
    main()
