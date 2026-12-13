"""Phase 1F (V3e) pure-ML cold-start trainer: wakes 8+ active slots via live-slot cloning
plus explicit local prop_attn & global affinity supervision on heavy 0-6 car mixes.

Warm-starts from Phase 1E-V3d (`runs/cold_start_phase1e_v3d/best.pt`), clones active
slots {2, 3, 5, 7} into dead slots {1, 4, 6, 8} with orthogonal perturbations so
6-car scenes initialize >= 6 distinct active slots without breaking empty rejection.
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
import torch.nn.functional as F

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
    FROZEN_TEST_ROOTS,
    build_markov_bank,
    build_threeway_bank,
    sample_training_scene,
)

CAR_3W = (0, 1, 2, 3, 2, 3, 3, 1)
CAR_MK6_FOCUS = (0, 4, 5, 6, 5, 6, 4, 6, 3, 5, 6, 2)
CAR_MK_HIGH_FOCUS = (6, 5, 6, 6, 5, 4, 6, 5)


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def prop_local_loss(prop_attn: torch.Tensor, raw_t: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Supervise prop_attn heads to focus weight strictly onto same-car local neighbors."""
    N = src.shape[0]
    if N <= 2:
        return torch.zeros((), device=prop_attn.device, dtype=prop_attn.dtype)
    real = src >= 0
    if int(real.sum()) <= 2:
        return torch.zeros((), device=prop_attn.device, dtype=prop_attn.dtype)
    same = (src[:, None] == src[None, :]) & real[:, None] & real[None, :]
    eye = torch.eye(N, device=prop_attn.device, dtype=torch.bool)
    same = same & (~eye)
    has_mate = same.any(dim=-1)
    if not bool(has_mate.any()):
        return torch.zeros((), device=prop_attn.device, dtype=prop_attn.dtype)
    # Only supervise pairs within local propagation range (|dt| <= 8s) that actually have mates
    local = (raw_t[:, None] - raw_t[None, :]).abs() <= 8.0
    same_loc = same & local
    valid_i = real & same_loc.any(dim=-1)
    if not bool(valid_i.any()):
        return torch.zeros((), device=prop_attn.device, dtype=prop_attn.dtype)
    p_mean = prop_attn.mean(dim=0)  # [N, N]
    same_mass = (p_mean[valid_i] * same_loc[valid_i].to(p_mean.dtype)).sum(dim=-1).clamp(1e-5, 1.0)
    return -torch.log(same_mass).mean()


def count_active_slots_nc6(model: TraceSlotAssociatorV3, dev_mk6) -> float:
    counts = []
    with torch.inference_mode():
        for _, d, _, _ in dev_mk6:
            if d[5].shape[1] == 6:
                pr = model(d[1]).argmax(dim=-1).numpy()
                act = sum(1 for k in range(model.num_slots) if (pr == k).sum() >= 3)
                counts.append(act)
    return float(np.mean(counts)) if counts else 0.0


def main() -> None:
    p = argparse.ArgumentParser(description="Train Phase 1F (V3e) 8+ active-slot associator")
    p.add_argument("--out", type=Path, default=ROOT / "runs/cold_start_phase1f")
    p.add_argument("--warm-start", type=Path, default=ROOT / "runs/cold_start_phase1e_v3d/best.pt")
    p.add_argument("--root", type=int, default=99061)
    p.add_argument("--steps", type=int, default=320)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=4.5e-4)
    p.add_argument("--prop-w", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=40)
    p.add_argument("--max-minutes", type=float, default=6.5)
    args = p.parse_args()

    if args.root in FROZEN_TEST_ROOTS or args.root in (77002, 88002, 99002, 99005, 110002):
        raise ValueError(f"Refusing to train on reserved eval/plot root {args.root}")

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    resume_path = args.out / "resume.pt"
    best_path = args.out / "best.pt"
    hist_path = args.out / "history.jsonl"

    wck = torch.load(args.warm_start, map_location="cpu", weights_only=True)
    cfg = dict(wck["config"])
    cfg.pop("arch", None)
    model = TraceSlotAssociatorV3(**cfg)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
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
        print(f"Resumed Phase 1F (V3e) from {resume_path} at step={start_step} best={best_score:.4f}", flush=True)
    else:
        model.load_state_dict(wck["model"])
        # Clone genuinely active slots {2, 3, 5, 7} into dead slots {1, 4, 6, 8} with orthogonal noise
        torch.manual_seed(args.root)
        with torch.no_grad():
            for dst, src_k in ((1, 2), (4, 3), (6, 5), (8, 7)):
                noise = torch.randn_like(model.slot_init[src_k])
                # Orthogonalize perturbation relative to source slot vector
                unit = model.slot_init[src_k] / model.slot_init[src_k].norm().clamp_min(1e-6)
                noise = noise - (noise @ unit) * unit
                model.slot_init[dst].copy_(model.slot_init[src_k] + 0.12 * noise)
        print(
            f"Initialized Phase 1F (V3e) from {args.warm_start} (step={wck.get('step')}); "
            f"cloned live slots (2,3,5,7)->(1,4,6,8), params={sum(p.numel() for p in model.parameters()):,}",
            flush=True,
        )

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

    if start_step == 0:
        ev_tw0 = evaluate_model_bank(model, dev_tw)
        ev_mk0 = evaluate_model_bank(model, dev_mk6)
        sc0 = 0.45 * dev_score(ev_tw0) + 0.55 * dev_score(ev_mk0)
        act6_0 = count_active_slots_nc6(model, dev_mk6)
        best_score = sc0
        print(
            f"  [DEV init step=0] combined={sc0:.4f} nc6_act={act6_0:.2f} | "
            f"3W cov={ev_tw0['car_coverage']:.3f} pur={ev_tw0['purity']:.3f} emp={ev_tw0['empty_clean']}/{ev_tw0['empty_total']} | "
            f"MK6 cov={ev_mk0['car_coverage']:.3f} pur={ev_mk0['purity']:.3f} emp={ev_mk0['empty_clean']}/{ev_mk0['empty_total']}",
            flush=True,
        )
        atomic_save(
            dict(
                step=0,
                scenes=0,
                root=args.root,
                elapsed=0.0,
                best_score=best_score,
                config=model.config(),
                model=model.state_dict(),
                opt=opt.state_dict(),
                threeway=ev_tw0,
                markov06=ev_mk0,
            ),
            best_path,
        )

    def set_lr(step: int) -> None:
        warmup = min(25, max(1, args.steps // 12))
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
        model.train()
        opt.zero_grad(set_to_none=True)
        step_metrics = []

        for a in range(args.accum):
            if a == 0:
                regime = "threeway_fixed"
                nc = CAR_3W[step % len(CAR_3W)]
            elif a == 1:
                regime = "markov_fixed"
                nc = CAR_MK6_FOCUS[(step + 1) % len(CAR_MK6_FOCUS)]
            elif a == 2:
                regime = "markov_varyj"
                nc = CAR_MK6_FOCUS[(step + 5) % len(CAR_MK6_FOCUS)]
            else:
                if step % 2 == 0:
                    regime = "threeway_varyj"
                    nc = CAR_3W[(step + 3) % len(CAR_3W)]
                else:
                    regime = "markov_fixed"
                    nc = CAR_MK_HIGH_FOCUS[step % len(CAR_MK_HIGH_FOCUS)]

            _, d, _ = sample_training_scene(args.root, step, a, regime, nc)
            raw, src = d[1], d[4]
            src_t = torch.from_numpy(src)
            out = model(raw, return_aux=True)
            loss, m = cold_start_loss_v3(out, src_t)
            l_prop = prop_local_loss(out["prop_attn"], raw[0], src_t)
            tot = loss + args.prop_w * l_prop
            (tot / args.accum).backward()
            m["prop"] = float(l_prop.detach())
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
                f"step {step:4d}/{args.steps} | sc={step*args.accum:4d} | {el:6.1f}s | "
                f"lr={opt.param_groups[0]['lr']:.5f} | loss={mean_r['total']:.3f} "
                f"(slot={mean_r['slot']:.3f} prop={mean_r['prop']:.3f} real={mean_r['real']:.3f} "
                f"w_aff={mean_r['aff_within']:.3f} x_aff={mean_r['aff_cross']:.3f})",
                flush=True,
            )

        time_up = (time.monotonic() - t_train) >= args.max_minutes * 60.0
        if step % args.eval_every == 0 or step == args.steps or time_up:
            model.eval()
            ev_tw = evaluate_model_bank(model, dev_tw)
            ev_mk = evaluate_model_bank(model, dev_mk6)
            s_tw, s_mk = dev_score(ev_tw), dev_score(ev_mk)
            score = 0.45 * s_tw + 0.55 * s_mk
            act6 = count_active_slots_nc6(model, dev_mk6)
            el = elapsed_prev + (time.monotonic() - t_train)
            rec = dict(
                step=step,
                scenes=step * args.accum,
                elapsed=round(el, 1),
                dev_score=round(score, 4),
                nc6_act=round(act6, 2),
                threeway=ev_tw,
                markov06=ev_mk,
            )
            with hist_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [DEV step {step:4d}] combined={score:.4f} (best={best_score:.4f}) nc6_act={act6:.2f}\n"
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
            is_best = score > best_score
            if is_best:
                best_score = score
            payload = dict(
                step=step,
                scenes=step * args.accum,
                root=args.root,
                elapsed=el,
                best_score=best_score,
                config=model.config(),
                model=model.state_dict(),
                opt=opt.state_dict(),
                threeway=ev_tw,
                markov06=ev_mk,
            )
            atomic_save(payload, resume_path)
            if is_best:
                atomic_save(payload, best_path)
                print(f"    -> Saved new best.pt (score={best_score:.4f})", flush=True)
            if time_up:
                print(f"Reached chunk budget ({args.max_minutes} min) cleanly at step {step}.", flush=True)
                break


if __name__ == "__main__":
    main()
