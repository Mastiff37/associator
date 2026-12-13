"""Resumable Phase 2E Trainer for ClosedLoopKFRefinerV2 (Directional-Protected + Multi-Orphan).

Trains ClosedLoopKFRefinerV2 over frozen Phase 1 (V3d/V3c) using 6 unrolled closed-loop
Student-t IRLS (robust_df=4.0, clutter_scale=1.5) bidirectional KF + seam-cleaned LOO-RTS passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from eval_harness import dev_score, evaluate_predictions_bank, precompute_bank_oracles
from model_v3 import load_phase1_checkpoint, slot_set_loss_v3
from phase2e_refiner import ClosedLoopKFRefinerV2, run_phase2e_pipeline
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

CAR_3W = (0, 1, 2, 2, 3, 3, 3)
CAR_MK = (0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6)
REGIME_SCHEDULE = ("threeway_fixed", "markov_fixed", "markov_varyj", "threeway_varyj")
DEFAULT_SCHEDULE = [0.30, 0.24, 0.18, 0.12, 0.08, 0.05]
DEFAULT_KF_KWARGS = {
    "weight_mode": "conf_argmax",
    "weight_gamma": 1.5,
    "w_min": 0.05,
    "clutter_scale": 1.5,
    "robust_df": 4.0,
}


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_lr_scale: float = 0.12):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.2 + 0.8 * (step / max(1, warmup_steps))
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_scale + (1.0 - min_lr_scale) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def phase2e_unrolled_loss(
    pass_logits: list[torch.Tensor],
    src: torch.Tensor,
    *,
    clutter_start: float = 0.35,
    clutter_end: float = 0.55,
) -> tuple[torch.Tensor, dict[str, float]]:
    n_passes = len(pass_logits)
    weights = [0.35 + (1.0 / max(1, n_passes - 1)) * i for i in range(n_passes)]
    w_sum = sum(weights)
    losses = []
    metrics = {}
    for p_idx, (lg, w) in enumerate(zip(pass_logits, weights)):
        frac = p_idx / max(1, n_passes - 1)
        cw = clutter_start + (clutter_end - clutter_start) * frac
        l_p = slot_set_loss_v3(lg, src, clutter_weight=cw)
        losses.append((w / w_sum) * l_p)
        metrics[f"p{p_idx + 1}"] = float(l_p.detach())
    total = sum(losses)
    metrics["total"] = float(total.detach())
    return total, metrics


def _compact(s: dict) -> dict:
    return {
        "scenes": int(s["scenes"]),
        "cars_covered": int(s["cars_covered"]),
        "cars_total": int(s["cars_total"]),
        "car_coverage": round(float(s["car_coverage"]), 4),
        "epoch_coverage": round(float(s["epoch_coverage"]), 4),
        "purity": round(float(s["purity"]), 4),
        "real_accuracy": round(float(s["real_accuracy"]), 4),
        "clutter_fp_rate": round(float(s["clutter_fp_rate"]), 4),
        "empty_clean": int(s["empty_clean"]),
        "empty_total": int(s["empty_total"]),
        "empty_clean_str": str(s["empty_clean_str"]),
        "median_rms_ratio": round(float(s["median_rms_ratio"]), 4) if s["median_rms_ratio"] is not None else None,
        "dev_score": round(float(dev_score(s)), 4),
    }


def evaluate_dev(p1, p2, bank_3w, bank_mk_fix, bank_mk_vj, contam_schedule, kf_kwargs):
    was_training = p2.training
    p2.eval()

    @torch.no_grad()
    def pred_fn(d, mot):
        reports, raw, _, _, _, _, sigmas, _ = d
        return run_phase2e_pipeline(
            p1,
            p2,
            reports,
            raw,
            sigmas,
            mot,
            n_passes=len(contam_schedule),
            contam_schedule=contam_schedule,
            kf_kwargs=kf_kwargs,
        )["pred"]

    s3w = evaluate_predictions_bank(bank_3w, pred_fn)
    smk = evaluate_predictions_bank(bank_mk_fix, pred_fn)
    svj = evaluate_predictions_bank(bank_mk_vj, pred_fn)
    if was_training:
        p2.train()
    score = float(dev_score(s3w) + 0.5 * (dev_score(smk) + dev_score(svj)))
    return score, s3w, smk, svj


def main():
    ap = argparse.ArgumentParser(description="Train Phase 2E ClosedLoopKFRefinerV2")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phase1", type=Path, default=Path("runs/cold_start_phase1e_v3d/best.pt"))
    ap.add_argument("--root", type=int, required=True)
    ap.add_argument("--total-steps", type=int, default=300)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--d-slot", type=int, default=56)
    ap.add_argument("--clutter-end", type=float, default=0.55)
    ap.add_argument("--max-minutes", type=float, default=6.5)
    args = ap.parse_args()

    if int(args.root) in FROZEN_TEST_ROOTS:
        raise ValueError(f"Refusing to train on frozen test root {args.root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = args.out_dir / "resume.pt"
    best_path = args.out_dir / "best.pt"
    hist_path = args.out_dir / "history.jsonl"

    torch.manual_seed(int(args.root) % (2**31 - 1))

    p1, _ = load_phase1_checkpoint(args.phase1)
    p1.eval()
    for p in p1.parameters():
        p.requires_grad_(False)

    contam_schedule = list(DEFAULT_SCHEDULE)
    kf_kwargs = dict(DEFAULT_KF_KWARGS)

    if resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        cfg = dict(ckpt["config"])
        cfg_model = {k: v for k, v in cfg.items() if k != "arch"}
        p2 = ClosedLoopKFRefinerV2(**cfg_model)
        p2.load_state_dict(ckpt["model"])
        optimizer = torch.optim.AdamW(p2.parameters(), lr=args.lr, weight_decay=1e-4)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler = build_scheduler(optimizer, args.total_steps, args.warmup_steps)
        scheduler.load_state_dict(ckpt["scheduler"])
        step = int(ckpt["step"])
        scenes_seen = int(ckpt["scenes_seen"])
        best_score = float(ckpt["best_score"])
        elapsed_prev = float(ckpt["elapsed_sec"])
        print(f"Resumed Phase 2E from {resume_path} at step={step} best={best_score:.4f}", flush=True)
    else:
        p2 = ClosedLoopKFRefinerV2(
            d_model=p1.d_model,
            prop_heads=p1.prop_heads,
            d_slot=args.d_slot,
            slot_heads=4,
        )
        optimizer = torch.optim.AdamW(p2.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = build_scheduler(optimizer, args.total_steps, args.warmup_steps)
        step = 0
        scenes_seen = 0
        best_score = -1e9
        elapsed_prev = 0.0
        print(
            f"Starting Phase 2E | p1={args.phase1} root={args.root} "
            f"params={sum(p.numel() for p in p2.parameters()):,} kf={kf_kwargs}",
            flush=True,
        )

    bank_3w = precompute_bank_oracles(build_threeway_bank(DEV_PHASE2_ROOT, 16, domain=DEV_PHASE2_THREEWAY_DOMAIN))
    bank_mk_fix = precompute_bank_oracles(
        build_markov_bank(DEV_PHASE2_ROOT, 21, varying_j=False, max_cars=6, domain=DEV_PHASE2_MARKOV06_FIXED_DOMAIN)
    )
    bank_mk_vj = precompute_bank_oracles(
        build_markov_bank(DEV_PHASE2_ROOT, 14, varying_j=True, max_cars=6, domain=DEV_PHASE2_MARKOV06_VARYJ_DOMAIN)
    )

    if step == 0:
        dscore, s3w, smk, svj = evaluate_dev(p1, p2, bank_3w, bank_mk_fix, bank_mk_vj, contam_schedule, kf_kwargs)
        best_score = dscore
        print(
            f"[step 0] dev={dscore:.4f} | "
            f"3w pur={s3w['purity']:.3f} cov={s3w['car_coverage']:.3f} rms={s3w['median_rms_ratio']:.2f}x | "
            f"mk pur={smk['purity']:.3f} cov={smk['car_coverage']:.3f} rms={smk['median_rms_ratio']:.2f}x | "
            f"vj pur={svj['purity']:.3f} cov={svj['car_coverage']:.3f} rms={svj['median_rms_ratio']:.2f}x",
            flush=True,
        )
        atomic_save(
            {
                "config": p2.config(),
                "model": p2.state_dict(),
                "phase1_checkpoint": str(args.phase1),
                "contam_schedule": contam_schedule,
                "kf_kwargs": kf_kwargs,
                "step": 0,
                "dev_score": dscore,
                "root": int(args.root),
            },
            best_path,
        )

    t_chunk_start = time.perf_counter()
    max_sec = float(args.max_minutes) * 60.0
    running = {}
    running_n = 0
    p2.train()
    rng = np.random.default_rng(int(args.root) + step * 7919)

    while step < args.total_steps:
        if args.max_steps > 0 and step >= args.max_steps:
            break
        if time.perf_counter() - t_chunk_start >= max_sec:
            break

        optimizer.zero_grad(set_to_none=True)
        step_metrics = {}
        n_reg = len(REGIME_SCHEDULE)
        for acc_idx, regime in enumerate(REGIME_SCHEDULE):
            nc = int(rng.choice(CAR_3W)) if regime.startswith("threeway") else int(rng.choice(CAR_MK))
            _, d, motion = sample_training_scene(args.root, step, acc_idx, regime, nc)
            reports, raw, _, _, src_np, _, sigmas, _ = d
            src = torch.from_numpy(src_np)
            res = run_phase2e_pipeline(
                p1,
                p2,
                reports,
                raw,
                sigmas,
                motion,
                n_passes=len(contam_schedule),
                contam_schedule=contam_schedule,
                kf_kwargs=kf_kwargs,
                detach_phase1=True,
            )
            loss, m = phase2e_unrolled_loss(res["pass_logits"], src, clutter_start=0.35, clutter_end=args.clutter_end)
            (loss / float(n_reg)).backward()
            scenes_seen += 1
            for k_m, v_m in m.items():
                step_metrics[k_m] = step_metrics.get(k_m, 0.0) + v_m / float(n_reg)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(p2.parameters(), 3.0))
        optimizer.step()
        scheduler.step()
        step += 1

        for k_m, v_m in step_metrics.items():
            running[k_m] = running.get(k_m, 0.0) + v_m
        running_n += 1

        if step % 10 == 0:
            avg = {k_m: v_m / max(1, running_n) for k_m, v_m in running.items()}
            lr_now = optimizer.param_groups[0]["lr"]
            elapsed = elapsed_prev + (time.perf_counter() - t_chunk_start)
            print(
                f"step={step:4d} sc={scenes_seen:4d} lr={lr_now:.2e} g={grad_norm:.2f} "
                f"loss={avg.get('total', 0.0):.3f} (p1={avg.get('p1', 0.0):.3f} "
                f"p4={avg.get('p4', 0.0):.3f} p6={avg.get('p6', 0.0):.3f}) elapsed={elapsed:.0f}s",
                flush=True,
            )
            running.clear()
            running_n = 0

        if step % args.eval_every == 0 or step == args.total_steps or (args.max_steps > 0 and step >= args.max_steps):
            dscore, s3w, smk, svj = evaluate_dev(p1, p2, bank_3w, bank_mk_fix, bank_mk_vj, contam_schedule, kf_kwargs)
            elapsed = elapsed_prev + (time.perf_counter() - t_chunk_start)
            is_best = dscore > best_score
            if is_best:
                best_score = dscore
            print(
                f"[eval step={step}] dev={dscore:.4f} (best={best_score:.4f}) {'*BEST*' if is_best else ''} | "
                f"3w pur={s3w['purity']:.3f} cov={s3w['car_coverage']:.3f} rms={s3w['median_rms_ratio']:.2f}x emp={s3w['empty_clean_str']} | "
                f"mk pur={smk['purity']:.3f} cov={smk['car_coverage']:.3f} rms={smk['median_rms_ratio']:.2f}x emp={smk['empty_clean_str']} | "
                f"vj pur={svj['purity']:.3f} cov={svj['car_coverage']:.3f} rms={svj['median_rms_ratio']:.2f}x emp={svj['empty_clean_str']}",
                flush=True,
            )
            ckpt_state = {
                "config": p2.config(),
                "model": p2.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "phase1_checkpoint": str(args.phase1),
                "contam_schedule": contam_schedule,
                "kf_kwargs": kf_kwargs,
                "step": step,
                "scenes_seen": scenes_seen,
                "best_score": best_score,
                "dev_score": dscore,
                "elapsed_sec": elapsed,
                "root": int(args.root),
            }
            atomic_save(ckpt_state, resume_path)
            if is_best:
                atomic_save(
                    {
                        "config": p2.config(),
                        "model": p2.state_dict(),
                        "phase1_checkpoint": str(args.phase1),
                        "contam_schedule": contam_schedule,
                        "kf_kwargs": kf_kwargs,
                        "step": step,
                        "dev_score": dscore,
                        "root": int(args.root),
                    },
                    best_path,
                )
            with open(hist_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "step": step,
                            "scenes": scenes_seen,
                            "elapsed": round(elapsed, 1),
                            "dev_score": round(dscore, 4),
                            "threeway": _compact(s3w),
                            "markov06_fixed": _compact(smk),
                            "markov06_varyj": _compact(svj),
                        }
                    )
                    + "\n"
                )

    elapsed = elapsed_prev + (time.perf_counter() - t_chunk_start)
    atomic_save(
        {
            "config": p2.config(),
            "model": p2.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "phase1_checkpoint": str(args.phase1),
            "contam_schedule": contam_schedule,
            "kf_kwargs": kf_kwargs,
            "step": step,
            "scenes_seen": scenes_seen,
            "best_score": best_score,
            "elapsed_sec": elapsed,
            "root": int(args.root),
        },
        resume_path,
    )
    print(f"Chunk saved cleanly at step={step} scenes={scenes_seen} best={best_score:.4f} elapsed={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
