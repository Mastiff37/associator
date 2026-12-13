"""Resumable Phase 1E Trainer for TraceSlotAssociatorV4 (Pure-ML Cold-Start, 0-6 Cars).

Strict Zero-Leakage Contract:
  - Trains exclusively on synthetic scenes sampled from the supplied disjoint training
    root (never frozen test roots or dev roots).
  - Supports clean --max-minutes resumable chunks via atomic resume.pt / best.pt /
    history.jsonl checkpoints, cosine LR warmup + decay, and multi-regime 0-6 car batching.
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

from eval_harness import dev_score, evaluate_model_bank, precompute_bank_oracles
from model_v4 import TraceSlotAssociatorV4, cold_start_loss_v4
from roots import (
    DEV_MARKOV06_FIXED_DOMAIN,
    DEV_MARKOV06_ROOT,
    DEV_MARKOV06_VARYJ_DOMAIN,
    DEV_THREEWAY_ROOT,
    FROZEN_TEST_ROOTS,
    build_markov_bank,
    build_threeway_bank,
    sample_training_scene,
)

CAR_3W = (0, 1, 2, 2, 3, 3, 3)
CAR_MK = (0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6, 6)
REGIME_SCHEDULE = ("threeway_fixed", "markov_fixed", "markov_varyj", "threeway_varyj")


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_lr_scale: float = 0.1):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.2 + 0.8 * (step / max(1, warmup_steps))
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_scale + (1.0 - min_lr_scale) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def count_active_slots_6car(model: TraceSlotAssociatorV4, mk_bank) -> float:
    model.eval()
    used = []
    with torch.no_grad():
        for entry in mk_bank:
            d = entry[1]
            src = d[4]
            n_true = int(src.max() + 1) if (src >= 0).any() else 0
            if n_true >= 5:
                pred = model.predict(d[1])
                s = set(int(x) for x in pred if x >= 0)
                used.append(len(s))
                if len(used) >= 4:
                    break
    return round(float(np.mean(used)), 2) if used else 0.0


def evaluate_dev(model: TraceSlotAssociatorV4, bank_3w, bank_mk_fix, bank_mk_vj):
    was_training = model.training
    model.eval()
    s_3w = evaluate_model_bank(model, bank_3w)
    s_mk = evaluate_model_bank(model, bank_mk_fix)
    s_vj = evaluate_model_bank(model, bank_mk_vj)
    slots_56 = count_active_slots_6car(model, bank_mk_fix)
    if was_training:
        model.train()
    cmp_score = float(dev_score(s_3w) + dev_score(s_mk))
    full_score = float(dev_score(s_3w) + 0.5 * (dev_score(s_mk) + dev_score(s_vj)))
    return full_score, cmp_score, s_3w, s_mk, s_vj, slots_56


def _compact_metrics(s: dict) -> dict:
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
        "dev_score": round(float(dev_score(s)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Train TraceSlotAssociatorV4 (Phase 1E)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", type=int, required=True)
    ap.add_argument("--total-steps", type=int, default=1600)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on step index for short runs (0=none)")
    ap.add_argument("--eval-every", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--warmup-steps", type=int, default=60)
    ap.add_argument("--d-model", type=int, default=80)
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--slot-iters", type=int, default=5)
    ap.add_argument("--window-s", type=float, default=4.5)
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--max-minutes", type=float, default=6.5)
    args = ap.parse_args()

    if int(args.root) in FROZEN_TEST_ROOTS:
        raise ValueError(f"Refusing to train on frozen test root {args.root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = args.out_dir / "resume.pt"
    best_path = args.out_dir / "best.pt"
    hist_path = args.out_dir / "history.jsonl"

    torch.manual_seed(int(args.root) % (2**31 - 1))

    if resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        cfg = dict(ckpt["config"])
        model = TraceSlotAssociatorV4(
            state_dim=cfg["state_dim"],
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            num_slots=cfg["num_slots"],
            slot_iters=cfg["slot_iters"],
            prop_heads=cfg["prop_heads"],
            window_s=cfg["window_s"],
            d_aff=cfg["d_aff"],
            edge_hidden=cfg["edge_hidden"],
            d_ev=cfg["d_ev"],
            n_edge_heads=cfg["n_edge_heads"],
            time_basis=cfg["time_basis"],
        )
        model.load_state_dict(ckpt["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler = build_scheduler(optimizer, args.total_steps, args.warmup_steps)
        scheduler.load_state_dict(ckpt["scheduler"])
        step = int(ckpt["step"])
        scenes_seen = int(ckpt["scenes_seen"])
        best_score = float(ckpt["best_score"])
        elapsed_prev = float(ckpt["elapsed_sec"])
        print(f"Resumed Phase 1E from {resume_path} at step={step} scenes={scenes_seen} best={best_score:.4f}", flush=True)
    else:
        model = TraceSlotAssociatorV4(
            d_model=args.d_model,
            n_layers=args.n_layers,
            slot_iters=args.slot_iters,
            window_s=args.window_s,
        )
        if args.init_from is not None:
            init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
            model.load_state_dict(init_ckpt["model"], strict=True)
            print(f"Initialized weights from {args.init_from}", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = build_scheduler(optimizer, args.total_steps, args.warmup_steps)
        step = 0
        scenes_seen = 0
        best_score = -1e9
        elapsed_prev = 0.0
        print(f"Starting fresh Phase 1E V4 training | root={args.root} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    bank_3w = precompute_bank_oracles(build_threeway_bank(DEV_THREEWAY_ROOT, 16))
    bank_mk_fix = precompute_bank_oracles(
        build_markov_bank(
            DEV_MARKOV06_ROOT,
            21,
            varying_j=False,
            max_cars=6,
            domain=DEV_MARKOV06_FIXED_DOMAIN,
        )
    )
    bank_mk_vj = precompute_bank_oracles(
        build_markov_bank(
            DEV_MARKOV06_ROOT,
            14,
            varying_j=True,
            max_cars=6,
            domain=DEV_MARKOV06_VARYJ_DOMAIN,
        )
    )

    if step == 0:
        fscore, cscore, s3w, smk, svj, s56 = evaluate_dev(model, bank_3w, bank_mk_fix, bank_mk_vj)
        print(
            f"[step 0] dev={fscore:.4f} (cmp={cscore:.4f}) | "
            f"3w pur={s3w['purity']:.3f} cov={s3w['car_coverage']:.3f} | "
            f"mk pur={smk['purity']:.3f} cov={smk['car_coverage']:.3f} | "
            f"vj pur={svj['purity']:.3f} cov={svj['car_coverage']:.3f} | slots_56={s56}",
            flush=True,
        )
        best_score = max(best_score, fscore)

    t_chunk_start = time.perf_counter()
    max_sec = float(args.max_minutes) * 60.0
    running = {}
    running_n = 0

    model.train()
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
            if regime.startswith("threeway"):
                nc = int(rng.choice(CAR_3W))
            else:
                nc = int(rng.choice(CAR_MK))
            _, d, _ = sample_training_scene(args.root, step, acc_idx, regime, nc)
            raw = d[1]
            src = torch.from_numpy(d[4])
            out = model(raw, return_aux=True)
            loss, m = cold_start_loss_v4(out, src)
            (loss / float(n_reg)).backward()
            scenes_seen += 1
            for k, v in m.items():
                step_metrics[k] = step_metrics.get(k, 0.0) + v / float(n_reg)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0))
        optimizer.step()
        scheduler.step()
        step += 1

        for k, v in step_metrics.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1

        if step % 10 == 0:
            avg = {k: v / max(1, running_n) for k, v in running.items()}
            lr_now = optimizer.param_groups[0]["lr"]
            elapsed = elapsed_prev + (time.perf_counter() - t_chunk_start)
            print(
                f"step={step:4d} scenes={scenes_seen:5d} lr={lr_now:.2e} g={grad_norm:.2f} "
                f"loss={avg.get('total', 0.0):.3f} (slot={avg.get('slot', 0.0):.3f} "
                f"real={avg.get('real', 0.0):.3f} aw={avg.get('aff_within', 0.0):.3f} "
                f"ac={avg.get('aff_cross', 0.0):.3f} al={avg.get('aff_local', 0.0):.3f} "
                f"prop={avg.get('prop', 0.0):.3f}) elapsed={elapsed:.0f}s",
                flush=True,
            )
            running.clear()
            running_n = 0

        if step % args.eval_every == 0 or step == args.total_steps:
            fscore, cscore, s3w, smk, svj, s56 = evaluate_dev(model, bank_3w, bank_mk_fix, bank_mk_vj)
            elapsed = elapsed_prev + (time.perf_counter() - t_chunk_start)
            is_best = fscore > best_score
            if is_best:
                best_score = fscore
            print(
                f"[eval step={step}] dev={fscore:.4f} (cmp={cscore:.4f}, best={best_score:.4f}) {'*BEST*' if is_best else ''} | "
                f"3w pur={s3w['purity']:.3f} cov={s3w['car_coverage']:.3f} emp={s3w['empty_clean_str']} | "
                f"mk pur={smk['purity']:.3f} cov={smk['car_coverage']:.3f} emp={smk['empty_clean_str']} | "
                f"vj pur={svj['purity']:.3f} cov={svj['car_coverage']:.3f} emp={svj['empty_clean_str']} | "
                f"slots_56={s56}",
                flush=True,
            )
            ckpt_state = {
                "config": model.config(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "scenes_seen": scenes_seen,
                "best_score": best_score,
                "dev_score": fscore,
                "dev_cmp_score": cscore,
                "elapsed_sec": elapsed,
                "root": int(args.root),
            }
            atomic_save(ckpt_state, resume_path)
            if is_best:
                atomic_save({"config": model.config(), "model": model.state_dict(), "step": step, "dev_score": fscore, "dev_cmp_score": cscore, "root": int(args.root)}, best_path)

            hist_row = {
                "step": step,
                "scenes": scenes_seen,
                "elapsed": round(elapsed, 1),
                "dev_score": round(fscore, 4),
                "dev_cmp_score": round(cscore, 4),
                "slots_56": s56,
                "threeway": _compact_metrics(s3w),
                "markov_fixed": _compact_metrics(smk),
                "markov_varyj": _compact_metrics(svj),
            }
            with open(hist_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(hist_row) + "\n")

    elapsed = elapsed_prev + (time.perf_counter() - t_chunk_start)
    atomic_save(
        {
            "config": model.config(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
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
