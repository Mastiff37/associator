"""Resumable Phase 1C/V3 pure-ML cold-start trainer (0-6 cars, num_slots=12, 4-regime mix).

Uses strictly disjoint root TRAIN_PHASE1C_ROOT (99001) generating 100% brand-new
scenes on the fly via cold_start/roots.py, evaluated with cold_start/eval_harness.py.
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
    evaluate_model_bank,
    precompute_bank_oracles,
)
from model_v3 import TraceSlotAssociatorV3, cold_start_loss_v3
from roots import (
    DEV_MARKOV06_FIXED_DOMAIN,
    DEV_MARKOV06_ROOT,
    DEV_THREEWAY_ROOT,
    TRAIN_PHASE1C_ROOT,
    build_markov_bank,
    build_threeway_bank,
    sample_training_scene,
)

CAR_3W = (0, 1, 2, 3, 2, 3, 3, 1)
CAR_MK6 = (0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 2)
CAR_MK_HIGH = (4, 5, 6, 3, 5, 6, 4, 2)
CAR_MK6_FOCUS = (0, 4, 5, 6, 5, 6, 4, 6, 3, 5, 6, 2)
CAR_MK_HIGH_FOCUS = (6, 5, 6, 6, 5, 4, 6, 5)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "runs/cold_start_phase1c")
    p.add_argument("--root", type=int, default=TRAIN_PHASE1C_ROOT)
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.6e-3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--prop-heads", type=int, default=6)
    p.add_argument("--num-slots", type=int, default=12)
    p.add_argument("--num-time-anchors", type=int, default=5)
    p.add_argument("--slot-iters", type=int, default=5)
    p.add_argument("--window-s", type=float, default=6.0)
    p.add_argument("--time-basis", type=int, default=1)
    p.add_argument("--data-init-slots", action="store_true")
    p.add_argument("--high-car-focus", action="store_true")
    p.add_argument("--warm-start", type=Path, default=None)
    p.add_argument("--eval-every", type=int, default=75)
    p.add_argument("--max-minutes", type=float, default=7.5)
    args = p.parse_args()

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.root)
    model = TraceSlotAssociatorV3(
        state_dim=4,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        num_slots=args.num_slots,
        slot_iters=args.slot_iters,
        prop_heads=args.prop_heads,
        window_s=args.window_s,
        time_basis=args.time_basis,
        data_init_slots=args.data_init_slots,
    )
    resume_path = args.out / "resume.pt"
    if args.warm_start is not None and not resume_path.exists():
        wck = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        src_sd = wck["model"]
        dst_sd = model.state_dict()
        loaded = 0
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k].copy_(v)
                loaded += 1
            elif k in ("slot_q_time.weight", "slot_q_time.bias") and k in dst_sd:
                # Copy legacy linear drift into first basis slot; sin/cos remain zero-init
                if dst_sd[k].ndim == 2 and dst_sd[k].shape[1] == v.shape[1] and dst_sd[k].shape[0] >= v.shape[0]:
                    dst_sd[k][: v.shape[0]].copy_(v)
                    loaded += 1
                elif dst_sd[k].ndim == 1 and dst_sd[k].shape[0] >= v.shape[0]:
                    dst_sd[k][: v.shape[0]].copy_(v)
                    loaded += 1
        model.load_state_dict(dst_sd)
        print(
            f"Warm-started {loaded}/{len(dst_sd)} tensors from {args.warm_start} (step {wck.get('step')})",
            flush=True,
        )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_path = args.out / "best.pt"
    hist_path = args.out / "history.jsonl"

    start_step = 0
    best_score = -1e9
    elapsed_prev = 0.0
    if resume_path.exists():
        ck = torch.load(resume_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_score = float(ck.get("best_score", -1e9))
        elapsed_prev = float(ck.get("elapsed", 0.0))
        print(f"Resumed V3 from step {start_step} (best_score={best_score:.4f})", flush=True)

    print(
        f"V3 params: {sum(p.numel() for p in model.parameters()):,} | "
        f"time_basis={args.time_basis} data_init_slots={args.data_init_slots} high_car_focus={args.high_car_focus}",
        flush=True,
    )
    t0 = time.monotonic()
    dev_tw = precompute_bank_oracles(build_threeway_bank(DEV_THREEWAY_ROOT, 16))
    dev_mk6 = precompute_bank_oracles(
        build_markov_bank(
            DEV_MARKOV06_ROOT,
            21,
            varying_j=False,
            max_cars=6,
            domain=DEV_MARKOV06_FIXED_DOMAIN,
        )
    )
    print(f"Dev banks (16 3way + 21 markov0-6) ready in {time.monotonic() - t0:.1f} s", flush=True)

    def set_lr(step: int):
        warmup = min(50, max(1, args.steps // 15))
        if step <= warmup:
            scale = step / warmup
        else:
            prog = min(1.0, (step - warmup) / max(1, args.steps - warmup))
            scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = args.lr * scale

    car_mk6 = CAR_MK6_FOCUS if args.high_car_focus else CAR_MK6
    car_mk_hi = CAR_MK_HIGH_FOCUS if args.high_car_focus else CAR_MK_HIGH

    running = []
    t_train = time.monotonic()
    for step in range(start_step + 1, args.steps + 1):
        set_lr(step)
        model.train()
        opt.zero_grad(set_to_none=True)
        step_metrics = []

        for a in range(args.accum):
            if a == 0:
                regime = "threeway_fixed"
                nc = CAR_3W[step % len(CAR_3W)]
            elif a == 1:
                regime = "markov_fixed"
                nc = car_mk6[(step + 1) % len(car_mk6)]
            elif a == 2:
                regime = "markov_varyj"
                nc = car_mk6[(step + 5) % len(car_mk6)]
            else:
                if step % 2 == 0:
                    regime = "threeway_varyj"
                    nc = CAR_3W[(step + 3) % len(CAR_3W)]
                else:
                    regime = "markov_fixed"
                    nc = car_mk_hi[step % len(car_mk_hi)]

            _, d, _ = sample_training_scene(args.root, step, a, regime, nc)
            raw, src = d[1], d[4]
            out = model(raw, return_aux=True)
            loss, m = cold_start_loss_v3(out, torch.from_numpy(src))
            (loss / args.accum).backward()
            step_metrics.append(m)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        avg_m = {k: float(np.mean([x[k] for x in step_metrics])) for k in step_metrics[0]}
        running.append(avg_m)

        if step % 15 == 0:
            mean_r = {k: round(float(np.mean([x[k] for x in running])), 4) for k in running[0]}
            running.clear()
            el = elapsed_prev + (time.monotonic() - t_train)
            print(
                f"step {step:4d}/{args.steps} | scenes={step*args.accum:4d} | {el:6.1f}s | "
                f"lr={opt.param_groups[0]['lr']:.5f} | loss={mean_r['total']:.3f} "
                f"(slot={mean_r['slot']:.3f} real={mean_r['real']:.3f} "
                f"w_aff={mean_r['aff_within']:.3f} x_aff={mean_r['aff_cross']:.3f})",
                flush=True,
            )

        time_up = (time.monotonic() - t_train) >= args.max_minutes * 60.0
        if step % args.eval_every == 0 or step == args.steps or time_up:
            ev_tw = evaluate_model_bank(model, dev_tw)
            ev_mk = evaluate_model_bank(model, dev_mk6)
            s_tw, s_mk = dev_score(ev_tw), dev_score(ev_mk)
            score = 0.45 * s_tw + 0.55 * s_mk
            el = elapsed_prev + (time.monotonic() - t_train)
            rec = dict(
                step=step,
                scenes=step * args.accum,
                elapsed=round(el, 1),
                dev_score=round(score, 4),
                threeway=ev_tw,
                markov06=ev_mk,
            )
            with hist_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [DEV step {step:4d}] combined={score:.3f}\n"
                f"    3WAY0-3: cars={ev_tw['cars_covered']}/{ev_tw['cars_total']} cov={ev_tw['epoch_coverage']:.3f} "
                f"acc={ev_tw['real_accuracy']:.3f} pur={ev_tw['purity']:.3f} cl_fp={ev_tw['clutter_fp_rate']:.3f} "
                f"empty={ev_tw['empty_clean']}/{ev_tw['empty_total']} frags={ev_tw['fragments']} "
                f"med_rms={ev_tw['median_car_rms']} (or={ev_tw['oracle_median_rms']})\n"
                f"    MKV0-6 : cars={ev_mk['cars_covered']}/{ev_mk['cars_total']} cov={ev_mk['epoch_coverage']:.3f} "
                f"acc={ev_mk['real_accuracy']:.3f} pur={ev_mk['purity']:.3f} cl_fp={ev_mk['clutter_fp_rate']:.3f} "
                f"empty={ev_mk['empty_clean']}/{ev_mk['empty_total']} frags={ev_mk['fragments']} "
                f"med_rms={ev_mk['median_car_rms']} (or={ev_mk['oracle_median_rms']})",
                flush=True,
            )
            payload = dict(
                step=step,
                scenes=step * args.accum,
                root=args.root,
                elapsed=el,
                best_score=max(best_score, score),
                config=model.config(),
                model=model.state_dict(),
                opt=opt.state_dict(),
                threeway=ev_tw,
                markov06=ev_mk,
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
