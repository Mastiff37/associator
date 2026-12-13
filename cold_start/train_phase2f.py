"""Resumable Phase 2F trainer for ClosedLoopKFRefinerV3 on Phase 1 cold-start backbones.

Trains unrolled 6-pass closed-loop bidirectional KF + Phase2F refinement on strictly
disjoint on-the-fly training roots (e.g., 110061) and evaluates on DEV_PHASE2_ROOT (110002).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from eval_harness import (
    dev_score,
    evaluate_predictions_bank,
    precompute_bank_oracles,
)
from model_v3 import load_phase1_checkpoint, slot_set_loss_v3
from phase2f_refiner import ClosedLoopKFRefinerV3, run_phase2f_pipeline
from roots import (
    DEV_PHASE2_MARKOV06_FIXED_DOMAIN,
    DEV_PHASE2_MARKOV06_VARYJ_DOMAIN,
    DEV_PHASE2_ROOT,
    DEV_PHASE2_THREEWAY_DOMAIN,
    FROZEN_TEST_ROOTS,
    build_markov_bank,
    build_threeway_bank,
    sample_training_scene,
)


REGIME_SCHEDULE = ("threeway_fixed", "markov_fixed", "markov_varyj", "threeway_varyj")
CAR_3W = (0, 2, 3, 2, 3, 1, 3, 2)
CAR_MK = (0, 2, 3, 4, 5, 6, 4, 5, 6, 3, 5, 6, 1)

DEFAULT_KF_KWARGS = {
    "weight_mode": "conf_argmax",
    "weight_gamma": 1.5,
    "w_min": 0.05,
    "clutter_scale": 1.0,
    "robust_df": 0.0,
}
DEFAULT_SCHEDULE = [0.30, 0.22, 0.16, 0.10, 0.06, 0.04]


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def phase2f_unrolled_loss(
    pass_logits: list[torch.Tensor],
    src: torch.Tensor,
    *,
    clutter_start: float = 0.32,
    clutter_end: float = 0.42,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Progressive Hungarian slot-set cross-entropy across unrolled KF refinement passes."""
    P = len(pass_logits)
    assert P >= 1
    raw_weights = [0.25 + 1.35 * (p / max(P - 1, 1)) ** 1.2 for p in range(P)]
    w_sum = sum(raw_weights)
    weights = [w / w_sum for w in raw_weights]

    total = torch.zeros((), dtype=pass_logits[0].dtype, device=pass_logits[0].device)
    per_pass: dict[str, float] = {}
    denom = max(P - 1, 1)
    for p, lg in enumerate(pass_logits):
        frac = p / float(denom)
        cw = clutter_start + (clutter_end - clutter_start) * frac
        l_p, _ = slot_set_loss_v3(lg, src, clutter_weight=cw)
        total = total + weights[p] * l_p
        per_pass[f"p{p + 1}"] = float(l_p.detach())
    return total, per_pass


def _compact_bank_metrics(res: dict, sc: float) -> dict:
    return {
        "scenes": int(res["scenes"]),
        "cars_covered": int(res["cars_covered"]),
        "cars_total": int(res["cars_total"]),
        "car_coverage": float(round(res["car_coverage"], 4)),
        "epoch_coverage": float(round(res["epoch_coverage"], 4)),
        "purity": float(round(res["purity"], 4)),
        "real_accuracy": float(round(res["real_accuracy"], 4)),
        "clutter_fp_rate": float(round(res["clutter_fp_rate"], 4)),
        "empty_clean": int(res["empty_clean"]),
        "empty_total": int(res["empty_total"]),
        "empty_clean_str": f"{res['empty_clean']}/{res['empty_total']}",
        "median_rms_ratio": res["median_rms_ratio"],
        "dev_score": float(round(sc, 4)),
    }


@torch.inference_mode()
def evaluate_dev(
    p1_model: torch.nn.Module,
    refiner: ClosedLoopKFRefinerV3,
    b_3w,
    o_3w,
    b_mk,
    o_mk,
    b_vj,
    o_vj,
    *,
    n_passes: int,
    kf_kwargs: dict,
    contam_schedule: list[float],
) -> dict:
    refiner.eval()

    def predict_fn(data, motion):
        reports, raw, _, _, _, _, sigmas, _ = data
        return run_phase2f_pipeline(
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
        )["pred"]

    r3 = evaluate_predictions_bank(b_3w, predict_fn, oracles=o_3w)
    rm = evaluate_predictions_bank(b_mk, predict_fn, oracles=o_mk)
    rv = evaluate_predictions_bank(b_vj, predict_fn, oracles=o_vj)

    s3 = dev_score(r3)
    sm = dev_score(rm)
    sv = dev_score(rv)
    combined = s3 + 0.5 * (sm + sv)
    refiner.train()
    return {
        "combined": float(combined),
        "threeway": _compact_bank_metrics(r3, s3),
        "markov06_fixed": _compact_bank_metrics(rm, sm),
        "markov06_varyj": _compact_bank_metrics(rv, sv),
    }


def build_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Phase 2F ClosedLoopKFRefinerV3")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phase1", type=Path, default=Path("runs/cold_start_phase1e_v3d/best.pt"))
    ap.add_argument("--root", type=int, required=True)
    ap.add_argument("--total-steps", type=int, default=260)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--lr", type=float, default=8.0e-4)
    ap.add_argument("--warmup-steps", type=int, default=15)
    ap.add_argument("--d-slot", type=int, default=56)
    ap.add_argument("--clutter-start", type=float, default=0.32)
    ap.add_argument("--clutter-end", type=float, default=0.42)
    ap.add_argument("--max-minutes", type=float, default=6.5)
    args = ap.parse_args()

    if args.root in FROZEN_TEST_ROOTS or args.root in (DEV_PHASE2_ROOT, 77002, 88002, 99002, 99005):
        raise ValueError(f"Refusing to train on reserved eval/plot root {args.root}")

    torch.set_num_threads(1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = args.out_dir / "resume.pt"
    best_path = args.out_dir / "best.pt"
    hist_path = args.out_dir / "history.jsonl"

    p1_model, p1_ck = load_phase1_checkpoint(args.phase1)
    p1_model.eval()
    for p in p1_model.parameters():
        p.requires_grad_(False)

    d_model = int(p1_ck["config"]["d_model"])
    prop_heads = int(p1_ck["config"].get("prop_heads", 6))

    config = dict(
        arch="ClosedLoopKFRefinerV3",
        d_model=d_model,
        prop_heads=prop_heads,
        d_slot=args.d_slot,
        slot_heads=4,
        birth_scale_init=2.6,
        birth_margin_init=1.0,
    )

    torch.manual_seed(args.root)
    refiner = ClosedLoopKFRefinerV3(
        d_model=d_model,
        prop_heads=prop_heads,
        d_slot=args.d_slot,
        slot_heads=4,
        birth_scale_init=2.6,
        birth_margin_init=1.0,
    )
    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = build_scheduler(opt, args.warmup_steps, args.total_steps)

    start_step = 0
    scenes_seen = 0
    best_score = -1e9
    elapsed_prev = 0.0

    if resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        refiner.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_step = int(ck["step"])
        scenes_seen = int(ck["scenes_seen"])
        best_score = float(ck["best_score"])
        elapsed_prev = float(ck.get("elapsed_sec", 0.0))
        print(f"Resumed Phase 2F from {resume_path} at step={start_step} best={best_score:.4f}", flush=True)
    else:
        n_params = sum(p.numel() for p in refiner.parameters())
        print(
            f"Initialized Phase 2F from scratch (root={args.root}, phase1={args.phase1}, params={n_params})",
            flush=True,
        )

    b_3w = build_threeway_bank(DEV_PHASE2_ROOT, 16, varying_j=False, domain=DEV_PHASE2_THREEWAY_DOMAIN)
    b_mk = build_markov_bank(DEV_PHASE2_ROOT, 21, varying_j=False, max_cars=6, domain=DEV_PHASE2_MARKOV06_FIXED_DOMAIN)
    b_vj = build_markov_bank(DEV_PHASE2_ROOT, 14, varying_j=True, max_cars=6, domain=DEV_PHASE2_MARKOV06_VARYJ_DOMAIN)
    o_3w = precompute_bank_oracles(b_3w)
    o_mk = precompute_bank_oracles(b_mk)
    o_vj = precompute_bank_oracles(b_vj)

    n_passes = len(DEFAULT_SCHEDULE)
    kf_kwargs = dict(DEFAULT_KF_KWARGS)
    contam_schedule = list(DEFAULT_SCHEDULE)

    t0 = time.perf_counter()
    target_step = args.total_steps if args.max_steps <= 0 else min(args.total_steps, start_step + args.max_steps)

    if start_step == 0:
        ev0 = evaluate_dev(
            p1_model, refiner, b_3w, o_3w, b_mk, o_mk, b_vj, o_vj,
            n_passes=n_passes, kf_kwargs=kf_kwargs, contam_schedule=contam_schedule,
        )
        t3, tm, tv = ev0["threeway"], ev0["markov06_fixed"], ev0["markov06_varyj"]
        print(
            f"[init step=0] dev={ev0['combined']:.4f} | "
            f"3w pur={t3['purity']:.3f} cov={t3['car_coverage']:.3f} rms={t3['median_rms_ratio']}x emp={t3['empty_clean_str']} | "
            f"mk pur={tm['purity']:.3f} cov={tm['car_coverage']:.3f} rms={tm['median_rms_ratio']}x emp={tm['empty_clean_str']} | "
            f"vj pur={tv['purity']:.3f} cov={tv['car_coverage']:.3f} rms={tv['median_rms_ratio']}x emp={tv['empty_clean_str']}",
            flush=True,
        )
        best_score = ev0["combined"]
        atomic_save(
            {
                "config": config,
                "model": refiner.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "phase1_checkpoint": str(args.phase1),
                "contam_schedule": contam_schedule,
                "kf_kwargs": kf_kwargs,
                "n_passes": n_passes,
                "step": 0,
                "scenes_seen": 0,
                "best_score": best_score,
                "elapsed_sec": elapsed_prev,
                "root": args.root,
                "dev_metrics": ev0,
            },
            best_path,
        )

    for step in range(start_step + 1, target_step + 1):
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        p1_l_sum = 0.0
        p4_l_sum = 0.0
        p6_l_sum = 0.0

        for acc_i, regime in enumerate(REGIME_SCHEDULE):
            if regime.startswith("threeway"):
                nc = CAR_3W[(step * 4 + acc_i) % len(CAR_3W)]
            else:
                nc = CAR_MK[(step * 4 + acc_i) % len(CAR_MK)]
            _, data, motion = sample_training_scene(args.root, step, acc_i, regime, nc)
            reports, raw, _, _, src, _, sigmas, _ = data
            src_t = torch.as_tensor(src, dtype=torch.long)

            out = run_phase2f_pipeline(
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
            loss_s, pass_d = phase2f_unrolled_loss(
                out["pass_logits"],
                src_t,
                clutter_start=args.clutter_start,
                clutter_end=args.clutter_end,
            )
            (loss_s / 4.0).backward()
            loss_sum += float(loss_s.detach()) / 4.0
            p1_l_sum += pass_d["p1"] / 4.0
            p4_l_sum += pass_d.get("p4", pass_d["p1"]) / 4.0
            p6_l_sum += pass_d.get(f"p{n_passes}", pass_d["p1"]) / 4.0
            scenes_seen += 1

        grad_norm = float(torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.5))
        opt.step()
        sched.step()
        cur_lr = float(opt.param_groups[0]["lr"])
        total_elapsed = elapsed_prev + (time.perf_counter() - t0)

        if step % 10 == 0 or step == target_step:
            print(
                f"step={step:4d} sc={scenes_seen:4d} lr={cur_lr:.2e} g={grad_norm:.2f} "
                f"loss={loss_sum:.3f} (p1={p1_l_sum:.3f} p4={p4_l_sum:.3f} p6={p6_l_sum:.3f}) "
                f"elapsed={total_elapsed:.0f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == target_step:
            ev = evaluate_dev(
                p1_model, refiner, b_3w, o_3w, b_mk, o_mk, b_vj, o_vj,
                n_passes=n_passes, kf_kwargs=kf_kwargs, contam_schedule=contam_schedule,
            )
            sc = ev["combined"]
            is_best = sc > best_score
            if is_best:
                best_score = sc
            t3, tm, tv = ev["threeway"], ev["markov06_fixed"], ev["markov06_varyj"]
            print(
                f"[eval step={step}] dev={sc:.4f} (best={best_score:.4f}) {'*BEST*' if is_best else ''} | "
                f"3w pur={t3['purity']:.3f} cov={t3['car_coverage']:.3f} rms={t3['median_rms_ratio']}x emp={t3['empty_clean_str']} | "
                f"mk pur={tm['purity']:.3f} cov={tm['car_coverage']:.3f} rms={tm['median_rms_ratio']}x emp={tm['empty_clean_str']} | "
                f"vj pur={tv['purity']:.3f} cov={tv['car_coverage']:.3f} rms={tv['median_rms_ratio']}x emp={tv['empty_clean_str']}",
                flush=True,
            )
            with open(hist_path, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "step": step,
                            "scenes": scenes_seen,
                            "elapsed": round(total_elapsed, 1),
                            "dev_score": round(sc, 4),
                            "threeway": t3,
                            "markov06_fixed": tm,
                            "markov06_varyj": tv,
                        }
                    )
                    + "\n"
                )
            ckpt = {
                "config": config,
                "model": refiner.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "phase1_checkpoint": str(args.phase1),
                "contam_schedule": contam_schedule,
                "kf_kwargs": kf_kwargs,
                "n_passes": n_passes,
                "step": step,
                "scenes_seen": scenes_seen,
                "best_score": best_score,
                "elapsed_sec": total_elapsed,
                "root": args.root,
                "dev_metrics": ev,
            }
            if is_best:
                atomic_save(ckpt, best_path)
            atomic_save(ckpt, resume_path)

        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            total_elapsed = elapsed_prev + (time.perf_counter() - t0)
            ckpt = {
                "config": config,
                "model": refiner.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "phase1_checkpoint": str(args.phase1),
                "contam_schedule": contam_schedule,
                "kf_kwargs": kf_kwargs,
                "n_passes": n_passes,
                "step": step,
                "scenes_seen": scenes_seen,
                "best_score": best_score,
                "elapsed_sec": total_elapsed,
                "root": args.root,
                "root_done": True,
            }
            atomic_save(ckpt, resume_path)
            print(f"Chunk saved cleanly at step={step} scenes={scenes_seen} best={best_score:.4f} elapsed={total_elapsed:.1f}s", flush=True)
            return

    total_elapsed = elapsed_prev + (time.perf_counter() - t0)
    atomic_save(
        {
            "config": config,
            "model": refiner.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "phase1_checkpoint": str(args.phase1),
            "contam_schedule": contam_schedule,
            "kf_kwargs": kf_kwargs,
            "n_passes": n_passes,
            "step": target_step,
            "scenes_seen": scenes_seen,
            "best_score": best_score,
            "elapsed_sec": total_elapsed,
            "root": args.root,
        },
        resume_path,
    )
    print(f"Finished Phase 2F at step={target_step} scenes={scenes_seen} best={best_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
