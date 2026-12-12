"""Resumable Phase 2 ClosedLoopKFRefiner trainer on real cold-start Phase 1C partitions.

Uses strictly disjoint roots TRAIN_PHASE2_ROOT (110001) and DEV_PHASE2_ROOT (110002),
zero oracle seeds, zero clutter_shift, zero sensor IDs, and unrolled 3-pass closed-loop
robust bidirectional KF + LOO-RTS refinement.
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
from model_v3 import load_phase1_checkpoint
from phase2_refiner import (
    ClosedLoopKFRefiner,
    phase2_unrolled_loss,
    run_cold_start_pipeline,
)
from roots import (
    DEV_PHASE2_MARKOV06_FIXED_DOMAIN,
    DEV_PHASE2_MARKOV06_VARYJ_DOMAIN,
    DEV_PHASE2_ROOT,
    DEV_PHASE2_THREEWAY_DOMAIN,
    TRAIN_PHASE2_ROOT,
    build_markov_bank,
    build_threeway_bank,
    sample_training_scene,
)

CAR_3W = (0, 1, 2, 3, 2, 3, 3, 1)
CAR_MK6 = (0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 2)
CAR_MK_HIGH = (4, 5, 6, 3, 5, 6, 4, 2)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase1", type=Path, default=ROOT / "runs/cold_start_phase1c/best.pt")
    p.add_argument("--out", type=Path, default=ROOT / "runs/cold_start_phase2")
    p.add_argument("--root", type=int, default=TRAIN_PHASE2_ROOT)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--n-passes", type=int, default=3)
    p.add_argument("--contamination", type=float, default=0.20)
    p.add_argument("--contam-schedule", type=str, default=None, help="Comma-separated per-pass contamination schedule")
    p.add_argument("--warm-start", type=Path, default=None, help="Optional Phase 2 checkpoint weights to initialize from")
    p.add_argument("--d-slot", type=int, default=48)
    p.add_argument("--pass-cond", action="store_true")
    p.add_argument("--kin-slot", action="store_true")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--eval-every", type=int, default=60)
    p.add_argument("--max-minutes", type=float, default=7.5)
    args = p.parse_args()

    contam_schedule = (
        [float(x.strip()) for x in args.contam_schedule.split(",") if x.strip()]
        if args.contam_schedule
        else None
    )
    if contam_schedule is not None:
        args.n_passes = len(contam_schedule)

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    p1_model, p1_ck = load_phase1_checkpoint(args.phase1)
    p1_model.eval()
    for param in p1_model.parameters():
        param.requires_grad_(False)

    d_model = int(p1_ck["config"]["d_model"])
    prop_heads = int(p1_ck["config"].get("prop_heads", 6))

    torch.manual_seed(args.root)
    refiner = ClosedLoopKFRefiner(
        d_model=d_model,
        prop_heads=prop_heads,
        d_slot=args.d_slot,
        slot_heads=4,
        pass_cond=args.pass_cond,
        kin_slot=args.kin_slot,
    )
    if args.warm_start is not None and not (args.out / "resume.pt").exists():
        wck = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        src_sd = wck["model"]
        dst_sd = refiner.state_dict()
        loaded = 0
        for k, v in src_sd.items():
            if k not in dst_sd:
                continue
            if dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
                loaded += 1
            elif dst_sd[k].ndim == 2 and dst_sd[k].shape[0] == v.shape[0] and dst_sd[k].shape[1] > v.shape[1]:
                dst_sd[k].zero_()
                dst_sd[k][:, : v.shape[1]].copy_(v)
                loaded += 1
        refiner.load_state_dict(dst_sd)
        print(
            f"Warm-started {loaded}/{len(dst_sd)} tensors from {args.warm_start} (step {wck.get('step')})",
            flush=True,
        )
    opt = torch.optim.AdamW(refiner.parameters(), lr=args.lr, weight_decay=1e-4)

    kf_kwargs = dict(
        contamination=args.contamination,
        weight_mode="conf_argmax",
        weight_gamma=1.0,
        w_min=0.05,
    )

    resume_path = args.out / "resume.pt"
    best_path = args.out / "best.pt"
    hist_path = args.out / "history.jsonl"

    start_step = 0
    best_score = -1e9
    elapsed_prev = 0.0
    if resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        refiner.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_score = float(ck.get("best_score", -1e9))
        elapsed_prev = float(ck.get("elapsed", 0.0))
        print(f"Resumed Phase 2 from step {start_step} (best_score={best_score:.4f})", flush=True)

    print(
        f"Phase 2 params: {sum(p.numel() for p in refiner.parameters()):,} | "
        f"Frozen Phase 1: {args.phase1} (step {p1_ck.get('step')}) | "
        f"passes={args.n_passes} sched={contam_schedule}",
        flush=True,
    )

    t0 = time.monotonic()
    dev_tw = precompute_bank_oracles(
        build_threeway_bank(DEV_PHASE2_ROOT, 16, domain=DEV_PHASE2_THREEWAY_DOMAIN)
    )
    dev_mk_fix = precompute_bank_oracles(
        build_markov_bank(
            DEV_PHASE2_ROOT, 21, varying_j=False, max_cars=6, domain=DEV_PHASE2_MARKOV06_FIXED_DOMAIN
        )
    )
    dev_mk_vj = precompute_bank_oracles(
        build_markov_bank(
            DEV_PHASE2_ROOT, 14, varying_j=True, max_cars=6, domain=DEV_PHASE2_MARKOV06_VARYJ_DOMAIN
        )
    )
    print(f"Phase 2 dev banks (16 3way + 21 mk06 fix + 14 mk06 varyJ) ready in {time.monotonic() - t0:.1f} s", flush=True)

    @torch.inference_mode()
    def eval_pipeline(bank):
        refiner.eval()
        def predict_fn(data, motion):
            reports, raw, _, _, _, _, sigmas, _ = data
            res = run_cold_start_pipeline(
                p1_model, refiner, reports, raw, sigmas, motion,
                n_passes=args.n_passes, kf_kwargs=kf_kwargs, contam_schedule=contam_schedule, detach_phase1=True,
            )
            return res["pred"]
        return evaluate_predictions_bank(bank, predict_fn)

    # Log step-0 baseline (frozen Phase 1C alone) on first launch!
    if start_step == 0:
        @torch.inference_mode()
        def eval_p1_only(bank):
            return evaluate_predictions_bank(bank, lambda data, motion: p1_model.predict(data[1]))
        b_tw = eval_p1_only(dev_tw)
        b_mk = eval_p1_only(dev_mk_fix)
        b_vj = eval_p1_only(dev_mk_vj)
        print(
            f"  [STEP 0 P1C BASELINE]\n"
            f"    3WAY0-3: cars={b_tw['cars_covered']}/{b_tw['cars_total']} pur={b_tw['purity']:.3f} acc={b_tw['real_accuracy']:.3f} cl_fp={b_tw['clutter_fp_rate']:.3f} med_rms={b_tw['median_car_rms']} (or={b_tw['oracle_median_rms']})\n"
            f"    MKV0-6F: cars={b_mk['cars_covered']}/{b_mk['cars_total']} pur={b_mk['purity']:.3f} acc={b_mk['real_accuracy']:.3f} cl_fp={b_mk['clutter_fp_rate']:.3f} med_rms={b_mk['median_car_rms']} (or={b_mk['oracle_median_rms']})\n"
            f"    MKV0-6V: cars={b_vj['cars_covered']}/{b_vj['cars_total']} pur={b_vj['purity']:.3f} acc={b_vj['real_accuracy']:.3f} cl_fp={b_vj['clutter_fp_rate']:.3f} med_rms={b_vj['median_car_rms']} (or={b_vj['oracle_median_rms']})",
            flush=True,
        )

    def set_lr(step: int):
        warmup = min(40, max(1, args.steps // 15))
        if step <= warmup:
            scale = step / warmup
        else:
            prog = min(1.0, (step - warmup) / max(1, args.steps - warmup))
            scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = args.lr * scale

    running = []
    t_train = time.monotonic()
    for step in range(start_step + 1, args.steps + 1):
        set_lr(step)
        refiner.train()
        opt.zero_grad(set_to_none=True)
        step_metrics = []

        for a in range(args.accum):
            if a == 0:
                regime = "threeway_fixed"
                nc = CAR_3W[step % len(CAR_3W)]
            elif a == 1:
                regime = "markov_fixed"
                nc = CAR_MK6[(step + 1) % len(CAR_MK6)]
            elif a == 2:
                regime = "markov_varyj"
                nc = CAR_MK6[(step + 5) % len(CAR_MK6)]
            else:
                if step % 2 == 0:
                    regime = "threeway_varyj"
                    nc = CAR_3W[(step + 3) % len(CAR_3W)]
                else:
                    regime = "markov_fixed"
                    nc = CAR_MK_HIGH[step % len(CAR_MK_HIGH)]

            _, d, motion = sample_training_scene(args.root, step, a, regime, nc)
            reports, raw, _, _, src, _, sigmas, _ = d
            res = run_cold_start_pipeline(
                p1_model, refiner, reports, raw, sigmas, motion,
                n_passes=args.n_passes, kf_kwargs=kf_kwargs, contam_schedule=contam_schedule, detach_phase1=True,
            )
            loss, m = phase2_unrolled_loss(res["pass_logits"], torch.from_numpy(src))
            (loss / args.accum).backward()
            step_metrics.append(m)

        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.5)
        opt.step()

        avg_m = {k: float(np.mean([x[k] for x in step_metrics])) for k in step_metrics[0]}
        running.append(avg_m)

        if step % 15 == 0:
            mean_r = {k: round(float(np.mean([x[k] for x in running])), 4) for k in running[0]}
            running.clear()
            el = elapsed_prev + (time.monotonic() - t_train)
            passes_str = " ".join(f"{k}={v:.3f}" for k, v in mean_r.items() if k != "total")
            print(
                f"step {step:4d}/{args.steps} | scenes={step*args.accum:4d} | {el:6.1f}s | "
                f"lr={opt.param_groups[0]['lr']:.5f} | loss={mean_r['total']:.3f} ({passes_str})",
                flush=True,
            )

        time_up = (time.monotonic() - t_train) >= args.max_minutes * 60.0
        if step % args.eval_every == 0 or step == args.steps or time_up:
            ev_tw = eval_pipeline(dev_tw)
            ev_mk = eval_pipeline(dev_mk_fix)
            ev_vj = eval_pipeline(dev_mk_vj)
            score = (dev_score(ev_tw) + dev_score(ev_mk) + dev_score(ev_vj)) / 3.0
            el = elapsed_prev + (time.monotonic() - t_train)
            rec = dict(
                step=step,
                scenes=step * args.accum,
                elapsed=round(el, 1),
                dev_score=round(score, 4),
                threeway=ev_tw,
                markov06_fixed=ev_mk,
                markov06_varyj=ev_vj,
            )
            with hist_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [DEV step {step:4d}] combined={score:.3f}\n"
                f"    3WAY0-3: cars={ev_tw['cars_covered']}/{ev_tw['cars_total']} cov={ev_tw['epoch_coverage']:.3f} acc={ev_tw['real_accuracy']:.3f} pur={ev_tw['purity']:.3f} cl_fp={ev_tw['clutter_fp_rate']:.3f} empty={ev_tw['empty_clean']}/{ev_tw['empty_total']} frags={ev_tw['fragments']} med_rms={ev_tw['median_car_rms']} (or={ev_tw['oracle_median_rms']})\n"
                f"    MKV0-6F: cars={ev_mk['cars_covered']}/{ev_mk['cars_total']} cov={ev_mk['epoch_coverage']:.3f} acc={ev_mk['real_accuracy']:.3f} pur={ev_mk['purity']:.3f} cl_fp={ev_mk['clutter_fp_rate']:.3f} empty={ev_mk['empty_clean']}/{ev_mk['empty_total']} frags={ev_mk['fragments']} med_rms={ev_mk['median_car_rms']} (or={ev_mk['oracle_median_rms']})\n"
                f"    MKV0-6V: cars={ev_vj['cars_covered']}/{ev_vj['cars_total']} cov={ev_vj['epoch_coverage']:.3f} acc={ev_vj['real_accuracy']:.3f} pur={ev_vj['purity']:.3f} cl_fp={ev_vj['clutter_fp_rate']:.3f} empty={ev_vj['empty_clean']}/{ev_vj['empty_total']} frags={ev_vj['fragments']} med_rms={ev_vj['median_car_rms']} (or={ev_vj['oracle_median_rms']})",
                flush=True,
            )
            payload = dict(
                step=step,
                scenes=step * args.accum,
                root=args.root,
                elapsed=el,
                best_score=max(best_score, score),
                phase1_checkpoint=str(args.phase1),
                n_passes=args.n_passes,
                contam_schedule=contam_schedule,
                kf_kwargs=kf_kwargs,
                config=refiner.config(),
                model=refiner.state_dict(),
                opt=opt.state_dict(),
                threeway=ev_tw,
                markov06_fixed=ev_mk,
                markov06_varyj=ev_vj,
            )
            atomic_save(payload, resume_path)
            if score > best_score:
                best_score = score
                atomic_save(payload, best_path)
                print(f"    -> Saved new best.pt (score={best_score:.4f})", flush=True)
            if time_up:
                print(f"Reached chunk budget ({args.max_minutes} min) cleanly at step {step}.", flush=True)
                break


if __name__ == "__main__":
    main()
