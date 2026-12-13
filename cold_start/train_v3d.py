"""Resumable Phase 1E-V3d Fine-Tune Trainer (warm-started from Phase 1D V3c).

Wakes dead slots (4, 6 alongside partially-awake slot 1) via gentle orthogonal
manifold projection without breaking slot_self_attn, adds direct same-car
propagation supervision (prop_loss) and local crossing-knot affinity (|dt|<=10s),
and shifts training toward 4-6 car Markov & 2-3 car three-way scenes.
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
from model_v3 import (
    TraceSlotAssociatorV3,
    _balanced_bce,
    cold_start_loss_v3,
    load_phase1_checkpoint,
)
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
CAR_MK = (0, 1, 2, 3, 4, 4, 5, 5, 5, 6, 6, 6)
REGIME_SCHEDULE = ("threeway_fixed", "markov_fixed", "markov_varyj", "threeway_varyj")


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int, min_lr_scale: float = 0.2):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.25 + 0.75 * (step / max(1, warmup_steps))
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_scale + (1.0 - min_lr_scale) * cos

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def wake_slots_4_6(model: TraceSlotAssociatorV3, seed: int = 7) -> None:
    """Gently place dead slots 4 & 6 near partially-awake slot 1 in active subspace."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        si = model.slot_init.data
        u1 = si[1] / si[1].norm().clamp_min(1e-6)
        rand_mat = torch.randn((si.shape[1], 2), generator=g, dtype=si.dtype)
        q, _ = torch.linalg.qr(rand_mat)
        for j, k in enumerate((4, 6)):
            orth = q[:, j] - (q[:, j] @ u1) * u1
            orth = orth / orth.norm().clamp_min(1e-6)
            v = 0.92 * si[1] + 0.35 * orth
            si[k] = v * (si[1].norm() / v.norm().clamp_min(1e-6))


def loss_v3d(out: dict, raw, src: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    base_loss, m = cold_start_loss_v3(out, src)
    n = src.shape[0]
    prop_loss = base_loss.new_zeros(())
    if n > 1 and (src >= 0).any():
        pa = out["prop_attn"]
        pm = pa.mean(dim=0)
        same_all = (src[:, None] == src[None, :]) & (src[:, None] >= 0) & (src[None, :] >= 0)
        same_all.fill_diagonal_(False)
        hs = same_all.any(dim=-1)
        if hs.any():
            sf = same_all[hs].to(pm.dtype)
            p_m = (pm[hs] * sf).sum(dim=-1)
            p_h = (pa[:, hs] * sf[None]).sum(dim=-1)
            prop_loss = 0.5 * (-torch.log(p_m.clamp_min(1e-4))).mean() + 0.5 * (-torch.log(p_h.clamp_min(1e-4))).mean()

    aff_local = base_loss.new_zeros(())
    if n > 1:
        t_v = raw[0]
        idx = torch.randperm(n, device=src.device)[: min(n, 256)]
        adt = (t_v[None, :] - t_v[idx, None]).abs()
        u = out["aff_emb"]
        aff = out["aff_scale"] * (u[idx] @ u.T) + out["aff_bias"]
        off = idx[:, None] != torch.arange(n, device=src.device)[None, :]
        src_a = src[idx]
        rp = (src_a[:, None] >= 0) & (src[None, :] >= 0) & off & (adt <= 10.0)
        sc = ((src_a[:, None] >= 0) & (src_a[:, None] == src[None, :])).to(aff.dtype)
        aff_local = _balanced_bce(aff, sc, rp)

    total = base_loss + 0.30 * prop_loss + 0.30 * aff_local
    m = dict(m)
    m["prop"] = float(prop_loss.detach())
    m["aff_local"] = float(aff_local.detach())
    m["total"] = float(total.detach())
    return total, m


def count_active_slots_56(model: TraceSlotAssociatorV3, mk_bank) -> float:
    model.eval()
    used = []
    with torch.no_grad():
        for entry in mk_bank:
            d = entry[1]
            src = d[4]
            n_true = int(src.max() + 1) if (src >= 0).any() else 0
            if n_true >= 5:
                pred = model.predict(d[1])
                used.append(len(set(int(x) for x in pred if x >= 0)))
                if len(used) >= 6:
                    break
    return round(float(np.mean(used)), 2) if used else 0.0


def evaluate_dev(model: TraceSlotAssociatorV3, bank_3w, bank_mk_fix, bank_mk_vj):
    was_training = model.training
    model.eval()
    s_3w = evaluate_model_bank(model, bank_3w)
    s_mk = evaluate_model_bank(model, bank_mk_fix)
    s_vj = evaluate_model_bank(model, bank_mk_vj)
    s56 = count_active_slots_56(model, bank_mk_fix)
    if was_training:
        model.train()
    cmp_score = float(dev_score(s_3w) + dev_score(s_mk))
    full_score = float(dev_score(s_3w) + 0.5 * (dev_score(s_mk) + dev_score(s_vj)))
    return full_score, cmp_score, s_3w, s_mk, s_vj, s56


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
    ap = argparse.ArgumentParser(description="Fine-tune Phase 1E-V3d from V3c")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--init-from", type=Path, default=Path("runs/cold_start_phase1d_v3c/best.pt"))
    ap.add_argument("--root", type=int, required=True)
    ap.add_argument("--total-steps", type=int, default=320)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--wake-slots", action="store_true", default=True)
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
        cfg_model = {k: v for k, v in cfg.items() if k not in ("arch", "num_time_anchors")}
        model = TraceSlotAssociatorV3(**cfg_model)
        model.load_state_dict(ckpt["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler = build_scheduler(optimizer, args.total_steps, args.warmup_steps)
        scheduler.load_state_dict(ckpt["scheduler"])
        step = int(ckpt["step"])
        scenes_seen = int(ckpt["scenes_seen"])
        best_score = float(ckpt["best_score"])
        elapsed_prev = float(ckpt["elapsed_sec"])
        print(f"Resumed Phase 1E-V3d from {resume_path} at step={step} best={best_score:.4f}", flush=True)
    else:
        model, init_ck = load_phase1_checkpoint(args.init_from)
        cfg = dict(init_ck["config"])
        if args.wake_slots:
            wake_slots_4_6(model, seed=7)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = build_scheduler(optimizer, args.total_steps, args.warmup_steps)
        step = 0
        scenes_seen = 0
        best_score = -1e9
        elapsed_prev = 0.0
        print(f"Starting Phase 1E-V3d from {args.init_from} | root={args.root} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    bank_3w = precompute_bank_oracles(build_threeway_bank(DEV_THREEWAY_ROOT, 16))
    bank_mk_fix = precompute_bank_oracles(
        build_markov_bank(DEV_MARKOV06_ROOT, 21, varying_j=False, max_cars=6, domain=DEV_MARKOV06_FIXED_DOMAIN)
    )
    bank_mk_vj = precompute_bank_oracles(
        build_markov_bank(DEV_MARKOV06_ROOT, 14, varying_j=True, max_cars=6, domain=DEV_MARKOV06_VARYJ_DOMAIN)
    )

    if step == 0:
        fscore, cscore, s3w, smk, svj, s56 = evaluate_dev(model, bank_3w, bank_mk_fix, bank_mk_vj)
        best_score = fscore
        print(
            f"[step 0] dev={fscore:.4f} (cmp={cscore:.4f}) | "
            f"3w pur={s3w['purity']:.3f} cov={s3w['car_coverage']:.3f} | "
            f"mk pur={smk['purity']:.3f} cov={smk['car_coverage']:.3f} | "
            f"vj pur={svj['purity']:.3f} cov={svj['car_coverage']:.3f} | slots_56={s56}",
            flush=True,
        )
        atomic_save(
            {"config": cfg, "model": model.state_dict(), "step": 0, "dev_score": fscore, "dev_cmp_score": cscore, "root": int(args.root)},
            best_path,
        )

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
            nc = int(rng.choice(CAR_3W)) if regime.startswith("threeway") else int(rng.choice(CAR_MK))
            _, d, _ = sample_training_scene(args.root, step, acc_idx, regime, nc)
            raw = d[1]
            src = torch.from_numpy(d[4])
            out = model(raw, return_aux=True)
            loss, m = loss_v3d(out, raw, src)
            (loss / float(n_reg)).backward()
            scenes_seen += 1
            for k, v in m.items():
                step_metrics[k] = step_metrics.get(k, 0.0) + v / float(n_reg)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0))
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
                f"step={step:4d} scenes={scenes_seen:4d} lr={lr_now:.2e} g={grad_norm:.2f} "
                f"loss={avg.get('total', 0.0):.3f} (slot={avg.get('slot', 0.0):.3f} "
                f"real={avg.get('real', 0.0):.3f} al={avg.get('aff_local', 0.0):.3f} "
                f"prop={avg.get('prop', 0.0):.3f}) elapsed={elapsed:.0f}s",
                flush=True,
            )
            running.clear()
            running_n = 0

        if step % args.eval_every == 0 or step == args.total_steps or (args.max_steps > 0 and step >= args.max_steps):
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
                "config": cfg,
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
                atomic_save(
                    {"config": cfg, "model": model.state_dict(), "step": step, "dev_score": fscore, "dev_cmp_score": cscore, "root": int(args.root)},
                    best_path,
                )
            with open(hist_path, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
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
                    )
                    + "\n"
                )

    elapsed = elapsed_prev + (time.perf_counter() - t_chunk_start)
    atomic_save(
        {
            "config": cfg,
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
