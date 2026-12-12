"""Diagnostic: measure how well bidirectional KF/RTS residuals separate Phase 1B's remaining errors.

Takes Phase 1B cold-start predictions (all-null start, zero KF) and computes
forward + backward (no clutter_shift!) predictive LLR for every report to quantify:
  1. How strongly bidirectional KF LLR separates correct vs wrong-car assignments.
  2. How strongly bidirectional KF LLR separates real reports vs admitted clutter.
  3. Whether a zero-training greedy/threshold check or learned Phase 2 refiner has strong signal.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "raw_operator"))
sys.path.insert(0, str(ROOT / "cold_start"))

from audit_scored_iteration import match_for_reports
from fit_evidence import predictive_llr
from maneuver import MOTION
from markov_scene import MARKOV_EVAL_MOTION, markov_scene
from model_v2 import TraceSlotAssociatorV2
from sensor_scene import draw
from threeway_scene import scene


def bidirectional_llr(reports, noise, labels, motion):
    labels = np.asarray(labels)
    ids = np.unique(labels[labels >= 0])
    if not len(ids):
        n = len(labels)
        z = np.zeros((n, 0))
        b = np.zeros((n, 0), dtype=bool)
        return ids, z, b, z, b
    idx = np.where(labels >= 0, np.searchsorted(ids, labels), -1)
    fwd, fwd_ok = predictive_llr(reports, noise, idx, len(ids), motion=motion, history_support=True, future=False)
    bwd, bwd_ok = predictive_llr(reports, noise, idx, len(ids), motion=motion, history_support=True, future=True)
    return ids, fwd, fwd_ok, bwd, bwd_ok


def summarize_signal(model, seeds, *, is_markov=False):
    motion = MARKOV_EVAL_MOTION if is_markov else MOTION
    correct_own, wrong_own, clutter_own = [], [], []
    wrong_best_better = 0
    wrong_total = 0

    for s in seeds:
        d = markov_scene(s) if is_markov else scene(s, 0.15)
        reports, raw, _, _, src, _, sigmas, _ = d
        pred = model.predict(raw)
        mapping = match_for_reports(pred, src)
        attributed = np.array([mapping.get(int(g), -1) for g in pred])
        ids, fwd, fwd_ok, bwd, bwd_ok = bidirectional_llr(reports, sigmas, pred, motion)
        if not len(ids):
            continue
        # Combine available forward + backward LLR (average where both supported, else whichever is supported).
        both = fwd_ok & bwd_ok
        any_ok = fwd_ok | bwd_ok
        comb = np.where(both, 0.5 * (fwd + bwd), np.where(fwd_ok, fwd, np.where(bwd_ok, bwd, 0.0)))
        idx = np.where(pred >= 0, np.searchsorted(ids, pred), -1)

        for i in range(len(reports)):
            if pred[i] < 0:
                continue
            k = idx[i]
            if not any_ok[i, k]:
                continue
            val = float(comb[i, k])
            if src[i] < 0:
                clutter_own.append(val)
            elif attributed[i] == src[i]:
                correct_own.append(val)
            else:
                wrong_own.append(val)
                wrong_total += 1
                # Check if the true car's majority group scores higher!
                true_groups = [g for g, c in mapping.items() if c == src[i]]
                if true_groups:
                    tg = max(true_groups, key=lambda g: int((pred == g).sum()))
                    tk = int(np.searchsorted(ids, tg))
                    if any_ok[i, tk] and comb[i, tk] > val:
                        wrong_best_better += 1

    def stats(arr):
        if not arr:
            return "empty"
        a = np.asarray(arr)
        return f"n={len(a)} med={np.median(a):+.2f} p25={np.percentile(a,25):+.2f} p75={np.percentile(a,75):+.2f}"

    label = "MARKOV5" if is_markov else "3WAY"
    print(f"[{label}] Bidirectional KF LLR (no clutter_shift) on Phase 1B predictions:")
    print(f"  Correct real own-LLR:  {stats(correct_own)}")
    print(f"  Wrong-car own-LLR:     {stats(wrong_own)} | true group scores higher: {wrong_best_better}/{wrong_total} ({100*wrong_best_better/max(1,wrong_total):.1f}%)")
    print(f"  Admitted clutter LLR:  {stats(clutter_own)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    m = TraceSlotAssociatorV2(**ck["config"]).eval()
    m.load_state_dict(ck["model"])
    summarize_signal(m, draw(77002, 7, 0, 24), is_markov=False)
    summarize_signal(m, draw(88002, 7, 0, 24), is_markov=True)
