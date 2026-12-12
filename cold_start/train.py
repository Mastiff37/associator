"""Train Phase 1 cold-start TraceSlotAssociator on fresh threeway_scene draws.

Zero initial labels, zero R, zero MOTION, zero clutter_shift, zero KF during
inference or training forward passes. Evaluates periodically using the exact
shipped RTS evaluation harness (tracklet_rms.py).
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

from audit_scored_iteration import match_for_reports
from iteration_paths import broken_cars
from sensor_scene import draw
from threeway_scene import scene
from tracklet_rms import evaluate_paths, oracle_paths
from model import TraceSlotAssociator, cold_start_loss

TRAIN_ROOT = 77001
DEV_ROOT = 77002
CAR_SCHEDULE = (0, 1, 2, 3, 2, 3, 3, 1)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def build_eval_bank(root: int, count: int, domain: int = 7, sd: float = 0.004):
    bank = []
    for seed in draw(root, domain, 0, count):
        d = scene(seed, 0.15, measurement_sd=sd)
        oracle = oracle_paths(d)
        bank.append((seed, d, oracle))
    return bank


@torch.inference_mode()
def evaluate_bank(model: TraceSlotAssociator, bank) -> dict:
    model.eval()
    total_cars = 0
    covered_cars = 0
    covered_epochs = 0
    oracle_epochs = 0
    purity_num = 0
    purity_den = 0
    fragments = 0
    flagged = 0
    empty_scenes = 0
    empty_clean = 0
    empty_fp = 0
    clutter_total = 0
    clutter_admitted = 0
    real_total = 0
    real_assigned = 0
    real_correct = 0

    sq_err_sum = 0.0
    sq_oracle_sum = 0.0
    sq_weight = 0
    car_rms_list = []
    oracle_car_rms_list = []
    by_n = {n: dict(scenes=0, cars=0, covered=0, purity_num=0, purity_den=0, fragments=0, flagged=0) for n in range(4)}

    for seed, d, oracle in bank:
        reports, raw, _, _, src, truth, _, _ = d
        n_cars = truth.shape[1]
        # Pure cold-start inference: ONLY raw packed (t, z, J, valid)!
        pred = model.predict(raw)
        mapping = match_for_reports(pred, src)
        attributed = np.array([mapping.get(int(g), -1) for g in pred])

        real_mask = src >= 0
        clutter_mask = ~real_mask
        real_total += int(real_mask.sum())
        real_assigned += int((real_mask & (pred >= 0)).sum())
        real_correct += int((real_mask & (attributed == src)).sum())
        clutter_total += int(clutter_mask.sum())
        clutter_admitted += int((clutter_mask & (pred >= 0)).sum())

        if n_cars == 0:
            empty_scenes += 1
            fp = int((pred >= 0).sum())
            empty_fp += fp
            if fp == 0:
                empty_clean += 1

        ev = evaluate_paths(d, pred, oracle)
        brk = broken_cars({"paths": ev})

        total_cars += ev["truth_count"]
        covered_cars += ev["covered_cars"]
        covered_epochs += ev["covered_epochs"]
        oracle_epochs += ev["oracle_epochs"]
        purity_num += ev["member_purity_numerator"]
        purity_den += ev["member_purity_denominator"]
        fragments += ev["fragments"]
        flagged += len(brk)

        bn = by_n[n_cars]
        bn["scenes"] += 1
        bn["cars"] += ev["truth_count"]
        bn["covered"] += ev["covered_cars"]
        bn["purity_num"] += ev["member_purity_numerator"]
        bn["purity_den"] += ev["member_purity_denominator"]
        bn["fragments"] += ev["fragments"]
        bn["flagged"] += len(brk)

        # Pooled & per-car RTS RMS over supported common epochs.
        per_car_sq = {}
        per_car_or = {}
        per_car_cnt = {}
        for tr in ev["tracklets"]:
            c_len = tr.get("common", 0)
            if c_len > 0 and "rms" in tr and "oracle_rms" in tr:
                sq_err_sum += (tr["rms"] ** 2) * c_len
                sq_oracle_sum += (tr["oracle_rms"] ** 2) * c_len
                sq_weight += c_len
                car = tr["car"]
                per_car_sq[car] = per_car_sq.get(car, 0.0) + (tr["rms"] ** 2) * c_len
                per_car_or[car] = per_car_or.get(car, 0.0) + (tr["oracle_rms"] ** 2) * c_len
                per_car_cnt[car] = per_car_cnt.get(car, 0) + c_len
        for car, cnt in per_car_cnt.items():
            car_rms_list.append(math.sqrt(per_car_sq[car] / cnt))
            oracle_car_rms_list.append(math.sqrt(per_car_or[car] / cnt))

    pooled_rms = math.sqrt(sq_err_sum / sq_weight) if sq_weight > 0 else float("nan")
    oracle_pooled_rms = math.sqrt(sq_oracle_sum / sq_weight) if sq_weight > 0 else float("nan")
    med_car_rms = float(np.median(car_rms_list)) if car_rms_list else float("nan")
    oracle_med_rms = float(np.median(oracle_car_rms_list)) if oracle_car_rms_list else float("nan")

    purity = purity_num / max(1, purity_den)
    epoch_cov = covered_epochs / max(1, oracle_epochs)
    real_acc = real_correct / max(1, real_total)
    clutter_fp_rate = clutter_admitted / max(1, clutter_total)

    return dict(
        cars_covered=covered_cars,
        cars_total=total_cars,
        epoch_coverage=round(epoch_cov, 4),
        purity=round(purity, 4),
        real_accuracy=round(real_acc, 4),
        real_assigned_rate=round(real_assigned / max(1, real_total), 4),
        clutter_fp_rate=round(clutter_fp_rate, 4),
        clutter_admitted=clutter_admitted,
        clutter_total=clutter_total,
        empty_clean=f"{empty_clean}/{empty_scenes}",
        empty_fp=empty_fp,
        fragments=fragments,
        flagged_cars=flagged,
        pooled_rts_rms=round(pooled_rms, 5) if math.isfinite(pooled_rms) else None,
        oracle_rts_rms=round(oracle_pooled_rms, 5) if math.isfinite(oracle_pooled_rms) else None,
        median_car_rms=round(med_car_rms, 5) if math.isfinite(med_car_rms) else None,
        oracle_median_rms=round(oracle_med_rms, 5) if math.isfinite(oracle_med_rms) else None,
        by_n={
            str(n): dict(
                covered=f"{v['covered']}/{v['cars']}",
                purity=round(v["purity_num"] / max(1, v["purity_den"]), 4),
                fragments=v["fragments"],
                flagged=v["flagged"],
            )
            for n, v in by_n.items()
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=500, help="Optimizer steps (each accumulates --accum scenes)")
    p.add_argument("--accum", type=int, default=4, help="Scenes per optimizer step")
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--num-slots", type=int, default=8)
    p.add_argument("--slot-iters", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--dev-count", type=int, default=24)
    p.add_argument("--max-minutes", type=float, default=14.0)
    args = p.parse_args()

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(TRAIN_ROOT)
    model = TraceSlotAssociator(
        state_dim=4,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        num_slots=args.num_slots,
        slot_iters=args.slot_iters,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    resume_path = args.out / "resume.pt"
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
        print(f"Resumed from step {start_step} (best_score={best_score:.4f})", flush=True)

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    t_start = time.monotonic()
    print(f"Building dev bank ({args.dev_count} fresh scenes, root={DEV_ROOT})...", flush=True)
    dev_bank = build_eval_bank(DEV_ROOT, args.dev_count)
    print(f"Dev bank ready in {time.monotonic() - t_start:.1f} s", flush=True)

    def set_lr(step: int):
        warmup = min(40, max(1, args.steps // 10))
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
            idx = (step - 1) * args.accum + a + 1
            n_target = CAR_SCHEDULE[idx % len(CAR_SCHEDULE)]
            seed = draw(TRAIN_ROOT, 1, idx, 4)[n_target]
            _, raw, _, _, src, _, _, _ = scene(seed, 0.15, measurement_sd=0.004)
            out = model(raw, return_aux=True)
            loss, m = cold_start_loss(out, torch.from_numpy(src))
            (loss / args.accum).backward()
            step_metrics.append(m)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        avg_m = {k: float(np.mean([x[k] for x in step_metrics])) for k in step_metrics[0]}
        running.append(avg_m)

        if step % 10 == 0:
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
            ev = evaluate_bank(model, dev_bank)
            # Composite dev selection score: require real car recovery (avoid trivial all-clutter collapse).
            car_cov = ev["cars_covered"] / max(1, ev["cars_total"])
            score = (
                2.5 * ev["real_accuracy"]
                + 2.0 * ev["purity"]
                + 1.5 * ev["epoch_coverage"]
                + 1.0 * car_cov
                - 1.5 * ev["clutter_fp_rate"]
                - 0.03 * ev["fragments"]
                - 0.04 * ev["flagged_cars"]
            )
            el = elapsed_prev + (time.monotonic() - t_train)
            rec = dict(step=step, scenes=step * args.accum, elapsed=round(el, 1), dev_score=round(score, 4), dev=ev)
            with hist_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [DEV step {step}] score={score:.3f} | cars={ev['cars_covered']}/{ev['cars_total']} | "
                f"cov={ev['epoch_coverage']:.3f} | acc={ev['real_accuracy']:.3f} | purity={ev['purity']:.3f} | "
                f"clutter_fp={ev['clutter_fp_rate']:.3f} | empty={ev['empty_clean']} | "
                f"frags={ev['fragments']} | flags={ev['flagged_cars']} | "
                f"RTS_rms={ev['pooled_rts_rms']} (oracle={ev['oracle_rts_rms']}) | "
                f"med_car={ev['median_car_rms']} (oracle={ev['oracle_median_rms']})",
                flush=True,
            )
            payload = dict(
                step=step,
                scenes=step * args.accum,
                elapsed=el,
                best_score=max(best_score, score),
                config=model.config(),
                model=model.state_dict(),
                opt=opt.state_dict(),
                dev=ev,
            )
            atomic_save(payload, resume_path)
            if score > best_score:
                best_score = score
                atomic_save(payload, best_path)
                print(f"  -> Saved new best.pt (score={best_score:.4f})", flush=True)
            if time_up:
                print(f"Reached time budget ({args.max_minutes} min) cleanly at step {step}.", flush=True)
                break


if __name__ == "__main__":
    main()
