"""Train Phase 1B pure-ML TraceSlotAssociatorV2 on mixed threeway + 5-mode Markov scenes.

Pure cold-start (all-null, zero KF, zero R, zero MOTION, zero explicit x(t), zero heuristics).
Training mix:
  - 50% threeway_scene (fixed-J OU acceleration)
  - 25% markov_scene (fixed-J, 5-mode Markov, independent continuous schedules)
  - 25% markov_scene (varying-J rotating sensors, 5-mode Markov, independent continuous schedules)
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

from audit_rts import grid_states
from audit_scored_iteration import match_for_reports
from iteration_paths import broken_cars
from maneuver import GRID, MOTION
from markov_scene import MARKOV_EVAL_MOTION, markov_scene
from model import cold_start_loss
from model_v2 import TraceSlotAssociatorV2
from sensor_scene import draw
from threeway_scene import scene
from tracklet_rms import evaluate_paths, oracle_paths

TRAIN_ROOT_V2 = 88001
DEV_THREEWAY_ROOT = 77002
DEV_MARKOV_ROOT = 88002
CAR_SCHEDULE = (0, 1, 2, 3, 2, 3, 3, 1)


def atomic_save(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def evaluate_paths_with_motion(data, p, oracle, motion):
    """Same as tracklet_rms.evaluate_paths, parameterized by evaluation RTS motion prior."""
    b, _, _, _, src, states, noise, _ = data
    n = states.shape[1]
    t = np.array([v.time for v in b])
    tracks = grid_states(b, noise, p, GRID, motion)
    covered = np.zeros((n, len(GRID)), bool)
    truth_support = np.stack([np.isfinite(oracle[c][1][:, 0]) for c in range(n)]) if n else covered.copy()
    rows = []
    for label, (_, smooth) in tracks.items():
        epochs = np.flatnonzero(np.isfinite(smooth[:, 0]))
        for ix in np.split(epochs, np.flatnonzero(np.diff(epochs) > 1) + 1):
            if not len(ix):
                continue
            reports = (p == label) & (t >= GRID[ix[0]]) & (t <= GRID[ix[-1]])
            counts = np.bincount(src[reports & (src >= 0)], minlength=n)
            row = dict(
                group=int(label),
                start=float(GRID[ix[0]]),
                end=float(GRID[ix[-1]]),
                real=int(counts.sum()),
                clutter=int((reports & (src < 0)).sum()),
                members=int(reports.sum()),
                majority=int(counts.argmax()) if counts.sum() else -1,
                majority_count=int(counts.max(initial=0)),
            )
            if n:
                sq = np.square(smooth[ix, None] - states[ix, :, :2]).sum(-1)
                available = truth_support[:, ix].T
                n_common = available.sum(0)
                mean = np.divide((sq * available).sum(0), n_common, out=np.full(n, np.inf), where=n_common > 0)
                car = int(mean.argmin())
                common = ix[truth_support[car, ix]]
                row.update(car=car, common=len(common))
                if len(common):
                    delta = np.linalg.norm(smooth[common] - states[common, car, :2], axis=1)
                    ref = np.linalg.norm(oracle[car][1][common] - states[common, car, :2], axis=1)
                    excess = delta - ref
                    sustained = np.convolve(excess, np.ones(5) / 5, "valid") if len(common) >= 5 else np.array([])
                    if len(sustained):
                        continuous = common[4:] - common[:-4] == 4
                        sustained[~continuous] = -np.inf
                    mid = int(np.argmax(sustained)) + 2 if np.isfinite(sustained).any() else int(np.argmax(excess))
                    row.update(
                        rms=float(np.sqrt(np.mean(delta ** 2))),
                        oracle_rms=float(np.sqrt(np.mean(ref ** 2))),
                        max_error=float(delta.max()),
                        worst_window=float(max(0, sustained.max(initial=0.0))),
                        worst_time=float(GRID[common[mid]]),
                    )
                    covered[car, common] = True
            majority = row["majority"]
            if majority >= 0:
                ixm = ix[truth_support[majority, ix]]
                if len(ixm) >= 5:
                    actual = states[ixm, majority, :2]
                    d_err = np.linalg.norm(smooth[ixm] - actual, axis=1)
                    o_err = np.linalg.norm(oracle[majority][1][ixm] - actual, axis=1)
                    ex = np.convolve(d_err - o_err, np.ones(5) / 5, "valid")
                    ex[ixm[4:] - ixm[:-4] != 4] = -np.inf
                    if np.isfinite(ex).any():
                        j = int(ex.argmax())
                        row.update(
                            identity_rms=float(np.sqrt(np.mean(d_err * d_err))),
                            identity_oracle_rms=float(np.sqrt(np.mean(o_err * o_err))),
                            identity_window=float(ex[j]),
                            identity_time=float(GRID[ixm[j + 2]]),
                            window_oracle_error=float(o_err[j : j + 5].mean()),
                            window_path_error=float(d_err[j : j + 5].mean()),
                        )
            rows.append(row)
    best_counts = np.bincount([q["car"] for q in rows if q.get("common", 0)], minlength=n)
    return dict(
        tracklets=rows,
        count=len(rows),
        truth_count=n,
        covered_epochs=int(covered.sum()),
        oracle_epochs=int(truth_support.sum()),
        covered_cars=int((best_counts > 0).sum()),
        fragments=int(np.maximum(best_counts - 1, 0).sum()),
        missing_cars=int((best_counts == 0).sum()),
        member_purity_numerator=sum(q["majority_count"] for q in rows),
        member_purity_denominator=sum(q["members"] for q in rows),
    )


def build_threeway_bank(root: int, count: int, sd: float = 0.004):
    bank = []
    for seed in draw(root, 7, 0, count):
        d = scene(seed, 0.15, measurement_sd=sd)
        bank.append((seed, d, oracle_paths(d), MOTION))
    return bank


def build_markov_bank(root: int, count: int, *, varying_j: bool = False, sd: float = 0.004):
    bank = []
    for seed in draw(root, 7, 0, count):
        d = markov_scene(seed, varying_j=varying_j, measurement_sd=sd)
        b, _, _, _, src, _, noise, _ = d
        oracle = grid_states(b, noise, src, GRID, MARKOV_EVAL_MOTION)
        bank.append((seed, d, oracle, MARKOV_EVAL_MOTION))
    return bank


@torch.inference_mode()
def evaluate_bank_general(model, bank) -> dict:
    model.eval()
    total_cars = covered_cars = covered_epochs = oracle_epochs = 0
    purity_num = purity_den = fragments = flagged = 0
    empty_scenes = empty_clean = empty_fp = 0
    clutter_total = clutter_admitted = real_total = real_assigned = real_correct = 0
    sq_err_sum = sq_oracle_sum = 0.0
    sq_weight = 0
    car_rms_list, oracle_car_rms_list = [], []
    by_n = {n: dict(scenes=0, cars=0, covered=0, purity_num=0, purity_den=0, fragments=0, flagged=0) for n in range(4)}

    for seed, d, oracle, motion in bank:
        reports, raw, _, _, src, truth, _, _ = d
        n_cars = truth.shape[1]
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

        ev = evaluate_paths_with_motion(d, pred, oracle, motion)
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

        per_car_sq, per_car_or, per_car_cnt = {}, {}, {}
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

    return dict(
        cars_covered=covered_cars,
        cars_total=total_cars,
        epoch_coverage=round(covered_epochs / max(1, oracle_epochs), 4),
        purity=round(purity_num / max(1, purity_den), 4),
        real_accuracy=round(real_correct / max(1, real_total), 4),
        real_assigned_rate=round(real_assigned / max(1, real_total), 4),
        clutter_fp_rate=round(clutter_admitted / max(1, clutter_total), 4),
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


def dev_score(ev: dict) -> float:
    car_cov = ev["cars_covered"] / max(1, ev["cars_total"])
    return (
        2.5 * ev["real_accuracy"]
        + 2.0 * ev["purity"]
        + 1.5 * ev["epoch_coverage"]
        + 1.0 * car_cov
        - 1.5 * ev["clutter_fp_rate"]
        - 0.03 * ev["fragments"]
        - 0.04 * ev["flagged_cars"]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--d-model", type=int, default=72)
    p.add_argument("--n-layers", type=int, default=5)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--prop-heads", type=int, default=6)
    p.add_argument("--num-slots", type=int, default=8)
    p.add_argument("--slot-iters", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--dev-count", type=int, default=24)
    p.add_argument("--max-minutes", type=float, default=22.0)
    args = p.parse_args()

    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(TRAIN_ROOT_V2)
    model = TraceSlotAssociatorV2(
        state_dim=4,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        num_slots=args.num_slots,
        slot_iters=args.slot_iters,
        prop_heads=args.prop_heads,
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
        print(f"Resumed V2 from step {start_step} (best_score={best_score:.4f})", flush=True)

    print(f"V2 Model params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    t0 = time.monotonic()
    dev_tw = build_threeway_bank(DEV_THREEWAY_ROOT, args.dev_count)
    dev_mk = build_markov_bank(DEV_MARKOV_ROOT, args.dev_count, varying_j=False)
    print(f"Dev banks (24 threeway + 24 markov) ready in {time.monotonic() - t0:.1f} s", flush=True)

    def set_lr(step: int):
        warmup = min(60, max(1, args.steps // 15))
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
            seed = draw(TRAIN_ROOT_V2, 1, idx, 4)[n_target]
            # 50% threeway_scene, 25% markov fixed-J, 25% markov varying-J
            if a % 2 == 0:
                _, raw, _, _, src, _, _, _ = scene(seed, 0.15, measurement_sd=0.004)
            else:
                vary = (a == 3)
                _, raw, _, _, src, _, _, _ = markov_scene(seed, varying_j=vary, measurement_sd=0.004)
            out = model(raw, return_aux=True)
            loss, m = cold_start_loss(out, torch.from_numpy(src))
            (loss / args.accum).backward()
            step_metrics.append(m)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()

        avg_m = {k: float(np.mean([x[k] for x in step_metrics])) for k in step_metrics[0]}
        running.append(avg_m)

        if step % 20 == 0:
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
            ev_tw = evaluate_bank_general(model, dev_tw)
            ev_mk = evaluate_bank_general(model, dev_mk)
            s_tw, s_mk = dev_score(ev_tw), dev_score(ev_mk)
            score = 0.5 * (s_tw + s_mk)
            el = elapsed_prev + (time.monotonic() - t_train)
            rec = dict(step=step, scenes=step * args.accum, elapsed=round(el, 1), dev_score=round(score, 4), threeway=ev_tw, markov=ev_mk)
            with hist_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"  [DEV step {step:4d}] combined={score:.3f}\n"
                f"    3WAY: cars={ev_tw['cars_covered']}/{ev_tw['cars_total']} cov={ev_tw['epoch_coverage']:.3f} "
                f"acc={ev_tw['real_accuracy']:.3f} pur={ev_tw['purity']:.3f} cl_fp={ev_tw['clutter_fp_rate']:.3f} "
                f"empty={ev_tw['empty_clean']} frags={ev_tw['fragments']} flags={ev_tw['flagged_cars']} "
                f"med_rms={ev_tw['median_car_rms']} (or={ev_tw['oracle_median_rms']})\n"
                f"    MKV5: cars={ev_mk['cars_covered']}/{ev_mk['cars_total']} cov={ev_mk['epoch_coverage']:.3f} "
                f"acc={ev_mk['real_accuracy']:.3f} pur={ev_mk['purity']:.3f} cl_fp={ev_mk['clutter_fp_rate']:.3f} "
                f"empty={ev_mk['empty_clean']} frags={ev_mk['fragments']} flags={ev_mk['flagged_cars']} "
                f"med_rms={ev_mk['median_car_rms']} (or={ev_mk['oracle_median_rms']})",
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
                threeway=ev_tw,
                markov=ev_mk,
            )
            atomic_save(payload, resume_path)
            if score > best_score:
                best_score = score
                atomic_save(payload, best_path)
                print(f"    -> Saved new best.pt (score={best_score:.4f})", flush=True)
            if time_up:
                print(f"Reached time budget ({args.max_minutes} min) cleanly at step {step}.", flush=True)
                break


if __name__ == "__main__":
    main()
