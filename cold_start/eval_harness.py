"""Generalized 0-6 car RTS evaluation harness with exact parity to `raw_operator/tracklet_rms.py`.

Supports arbitrary car counts (`0..max_cars`), arbitrary slot counts (`num_slots >= 1`,
including `num_slots=12`), both 3-tuple `(seed, data, motion)` and 4-tuple
`(seed, data, oracle, motion)` banks, dynamic `by_n` reporting, bank-size-invariant
`dev_score`, and markdown summary table formatters.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _path in (str(ROOT / "raw_operator"), str(ROOT / "cold_start")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from audit_rts import grid_states
from audit_scored_iteration import match_for_reports
from iteration_paths import broken_cars
from maneuver import GRID


# ---------------------------------------------------------------------------
# Numeric & Formatting Helpers
# ---------------------------------------------------------------------------

def _safe_round(val: float | None, ndigits: int) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def _safe_ratio(num: float | None, den: float | None, ndigits: int = 4) -> float | None:
    if num is None or den is None or not (math.isfinite(num) and math.isfinite(den)):
        return None
    if den > 0.0:
        r = num / den
        return round(float(r), ndigits) if math.isfinite(r) else None
    return 1.0 if num == 0.0 else None


def _unpack_bank_entry(entry: tuple) -> tuple[Any, tuple, dict | None, Any]:
    if len(entry) == 3:
        seed, data, motion = entry
        return seed, data, None, motion
    if len(entry) == 4:
        seed, data, oracle, motion = entry
        return seed, data, oracle, motion
    raise ValueError(
        f"Bank entry must be a 3-tuple (seed, data, motion) or "
        f"4-tuple (seed, data, oracle, motion), got length {len(entry)}"
    )


def _new_by_n_bucket() -> dict[str, Any]:
    return {
        "scenes": 0,
        "cars_total": 0,
        "cars_covered": 0,
        "covered_epochs": 0,
        "oracle_epochs": 0,
        "purity_num": 0,
        "purity_den": 0,
        "real_total": 0,
        "real_assigned": 0,
        "real_correct": 0,
        "clutter_total": 0,
        "clutter_admitted": 0,
        "fragments": 0,
        "flagged": 0,
        "car_rms_list": [],
        "oracle_car_rms_list": [],
    }


# ---------------------------------------------------------------------------
# Core Single-Scene RTS Path Scoring (100% Parity with raw_operator/tracklet_rms.py)
# ---------------------------------------------------------------------------

def oracle_paths_with_motion(data: tuple, motion) -> dict:
    """Compute oracle RTS grid trajectories under `motion`.

    Identical to `raw_operator/tracklet_rms.oracle_paths(data)` when `motion` is `MOTION`.
    """
    reports, _, _, _, src, _, noise, _ = data
    return grid_states(reports, noise, src, GRID, motion)


def evaluate_paths_with_motion(data: tuple, pred, oracle: dict | None, motion) -> dict:
    """Score predicted RTS tracklets against truth & oracle on `GRID`.

    Matches `raw_operator/tracklet_rms.evaluate_paths` and
    `cold_start/train_v2.evaluate_paths_with_motion` bit-for-bit across all car counts.
    """
    b, _, _, _, src, states, noise, _ = data
    p = np.asarray(pred, dtype=np.int64).reshape(-1)
    if len(p) != len(b):
        raise ValueError(f"len(pred)={len(p)} does not match len(reports)={len(b)}")
    src_arr = np.asarray(src, dtype=np.int64)
    n = int(states.shape[1])
    t = np.array([v.time for v in b], dtype=float)

    if oracle is None:
        oracle = oracle_paths_with_motion(data, motion)

    tracks = grid_states(b, noise, p, GRID, motion)
    covered = np.zeros((n, len(GRID)), bool)
    truth_support = (
        np.stack([
            np.isfinite(oracle[c][1][:, 0]) if c in oracle else np.zeros(len(GRID), bool)
            for c in range(n)
        ])
        if n
        else covered.copy()
    )

    rows: list[dict[str, Any]] = []
    for label, (_, smooth) in tracks.items():
        epochs = np.flatnonzero(np.isfinite(smooth[:, 0]))
        for ix in np.split(epochs, np.flatnonzero(np.diff(epochs) > 1) + 1):
            if not len(ix):
                continue
            reports_mask = (p == label) & (t >= GRID[ix[0]]) & (t <= GRID[ix[-1]])
            counts = np.bincount(src_arr[reports_mask & (src_arr >= 0)], minlength=n)
            row: dict[str, Any] = dict(
                group=int(label),
                start=float(GRID[ix[0]]),
                end=float(GRID[ix[-1]]),
                real=int(counts.sum()),
                clutter=int((reports_mask & (src_arr < 0)).sum()),
                members=int(reports_mask.sum()),
                majority=int(counts.argmax()) if counts.sum() else -1,
                majority_count=int(counts.max(initial=0)),
            )
            if n:
                sq = np.square(smooth[ix, None] - states[ix, :, :2]).sum(-1)
                available = truth_support[:, ix].T
                n_common = available.sum(0)
                mean = np.divide(
                    (sq * available).sum(0),
                    n_common,
                    out=np.full(n, np.inf),
                    where=n_common > 0,
                )
                car = int(mean.argmin())
                common = ix[truth_support[car, ix]]
                row.update(car=car, common=int(len(common)))
                if len(common):
                    delta = np.linalg.norm(smooth[common] - states[common, car, :2], axis=1)
                    ref = np.linalg.norm(oracle[car][1][common] - states[common, car, :2], axis=1)
                    excess = delta - ref
                    sustained = (
                        np.convolve(excess, np.ones(5) / 5, "valid")
                        if len(common) >= 5
                        else np.array([])
                    )
                    if len(sustained):
                        continuous = (common[4:] - common[:-4]) == 4
                        sustained[~continuous] = -np.inf
                    mid = (
                        int(np.argmax(sustained)) + 2
                        if np.isfinite(sustained).any()
                        else int(np.argmax(excess))
                    )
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
        member_purity_numerator=int(sum(q["majority_count"] for q in rows)),
        member_purity_denominator=int(sum(q["members"] for q in rows)),
    )


# ---------------------------------------------------------------------------
# Bank-Level Evaluation (Dynamic 0..max_cars)
# ---------------------------------------------------------------------------

def precompute_bank_oracles(bank: Iterable[tuple]) -> list[tuple]:
    """Convert a 3-tuple `(seed, data, motion)` bank into 4-tuples `(seed, data, oracle, motion)`."""
    out: list[tuple] = []
    for entry in bank:
        seed, data, oracle, motion = _unpack_bank_entry(entry)
        if oracle is None:
            oracle = oracle_paths_with_motion(data, motion)
        out.append((seed, data, oracle, motion))
    return out


def evaluate_predictions_bank(
    bank: Iterable[tuple],
    predict_fn: Callable[[tuple, Any], Any],
) -> dict[str, Any]:
    """Evaluate `predict_fn(data, motion) -> int[N]` over a bank of scenes (0..max_cars).

    Supports both 3-tuple `(seed, data, motion)` and 4-tuple `(seed, data, oracle, motion)`
    bank entries. Returns strictly JSON-serializable Python native types (`allow_nan=False`).
    """
    scenes = 0
    cars_covered = 0
    cars_total = 0
    covered_epochs = 0
    oracle_epochs = 0
    purity_num = 0
    purity_den = 0
    real_total = 0
    real_assigned = 0
    real_correct = 0
    clutter_total = 0
    clutter_admitted = 0
    empty_total = 0
    empty_clean = 0
    empty_fp = 0
    fragments = 0
    flagged_cars = 0

    sq_err_sum = 0.0
    sq_oracle_sum = 0.0
    sq_weight = 0
    car_rms_list: list[float] = []
    oracle_car_rms_list: list[float] = []

    by_n_acc: dict[int, dict[str, Any]] = {}

    for entry in bank:
        _, data, oracle, motion = _unpack_bank_entry(entry)
        if oracle is None:
            oracle = oracle_paths_with_motion(data, motion)

        reports, _, _, _, src, truth, _, _ = data
        src_arr = np.asarray(src, dtype=np.int64)
        n_cars = int(truth.shape[1])

        pred_raw = predict_fn(data, motion)
        pred = np.asarray(pred_raw, dtype=np.int64).reshape(-1)
        if len(pred) != len(reports):
            raise ValueError(
                f"predict_fn returned length {len(pred)}, expected {len(reports)}"
            )

        scenes += 1

        mapping = match_for_reports(pred, src_arr)
        attributed = (
            np.array([mapping.get(int(g), -1) for g in pred], dtype=np.int64)
            if len(pred)
            else np.zeros(0, dtype=np.int64)
        )

        real_mask = src_arr >= 0
        clutter_mask = ~real_mask
        s_real_total = int(real_mask.sum())
        s_real_assigned = int((real_mask & (pred >= 0)).sum())
        s_real_correct = int((real_mask & (attributed == src_arr)).sum())
        s_clutter_total = int(clutter_mask.sum())
        s_clutter_admitted = int((clutter_mask & (pred >= 0)).sum())

        real_total += s_real_total
        real_assigned += s_real_assigned
        real_correct += s_real_correct
        clutter_total += s_clutter_total
        clutter_admitted += s_clutter_admitted

        if n_cars == 0:
            empty_total += 1
            fp = int((pred >= 0).sum())
            empty_fp += fp
            if fp == 0:
                empty_clean += 1

        ev = evaluate_paths_with_motion(data, pred, oracle, motion)
        n_flagged = len(broken_cars({"paths": ev}))

        cars_covered += int(ev["covered_cars"])
        cars_total += int(ev["truth_count"])
        covered_epochs += int(ev["covered_epochs"])
        oracle_epochs += int(ev["oracle_epochs"])
        purity_num += int(ev["member_purity_numerator"])
        purity_den += int(ev["member_purity_denominator"])
        fragments += int(ev["fragments"])
        flagged_cars += int(n_flagged)

        bn = by_n_acc.setdefault(n_cars, _new_by_n_bucket())
        bn["scenes"] += 1
        bn["cars_total"] += int(ev["truth_count"])
        bn["cars_covered"] += int(ev["covered_cars"])
        bn["covered_epochs"] += int(ev["covered_epochs"])
        bn["oracle_epochs"] += int(ev["oracle_epochs"])
        bn["purity_num"] += int(ev["member_purity_numerator"])
        bn["purity_den"] += int(ev["member_purity_denominator"])
        bn["real_total"] += s_real_total
        bn["real_assigned"] += s_real_assigned
        bn["real_correct"] += s_real_correct
        bn["clutter_total"] += s_clutter_total
        bn["clutter_admitted"] += s_clutter_admitted
        bn["fragments"] += int(ev["fragments"])
        bn["flagged"] += int(n_flagged)

        per_car_sq: dict[int, float] = {}
        per_car_or: dict[int, float] = {}
        per_car_cnt: dict[int, int] = {}
        for tr in ev["tracklets"]:
            c_len = int(tr.get("common", 0))
            if c_len > 0 and "rms" in tr and "oracle_rms" in tr:
                rms_sq = (float(tr["rms"]) ** 2) * c_len
                or_sq = (float(tr["oracle_rms"]) ** 2) * c_len
                sq_err_sum += rms_sq
                sq_oracle_sum += or_sq
                sq_weight += c_len
                car = int(tr["car"])
                per_car_sq[car] = per_car_sq.get(car, 0.0) + rms_sq
                per_car_or[car] = per_car_or.get(car, 0.0) + or_sq
                per_car_cnt[car] = per_car_cnt.get(car, 0) + c_len

        for car, cnt in per_car_cnt.items():
            c_rms = math.sqrt(per_car_sq[car] / cnt)
            o_rms = math.sqrt(per_car_or[car] / cnt)
            car_rms_list.append(c_rms)
            oracle_car_rms_list.append(o_rms)
            bn["car_rms_list"].append(c_rms)
            bn["oracle_car_rms_list"].append(o_rms)

    pooled_rms_raw = math.sqrt(sq_err_sum / sq_weight) if sq_weight > 0 else None
    oracle_rms_raw = math.sqrt(sq_oracle_sum / sq_weight) if sq_weight > 0 else None
    med_car_rms_raw = float(np.median(car_rms_list)) if car_rms_list else None
    oracle_med_rms_raw = float(np.median(oracle_car_rms_list)) if oracle_car_rms_list else None

    by_n: dict[str, dict[str, Any]] = {}
    for n in sorted(by_n_acc):
        v = by_n_acc[n]
        med_n_raw = float(np.median(v["car_rms_list"])) if v["car_rms_list"] else None
        or_med_n_raw = float(np.median(v["oracle_car_rms_list"])) if v["oracle_car_rms_list"] else None
        by_n[str(n)] = {
            "scenes": int(v["scenes"]),
            "cars_covered": int(v["cars_covered"]),
            "cars_total": int(v["cars_total"]),
            "covered": f"{v['cars_covered']}/{v['cars_total']}",
            "car_coverage": round(v["cars_covered"] / max(1, v["cars_total"]), 4),
            "epoch_coverage": round(v["covered_epochs"] / max(1, v["oracle_epochs"]), 4),
            "purity": round(v["purity_num"] / max(1, v["purity_den"]), 4),
            "real_accuracy": round(v["real_correct"] / max(1, v["real_total"]), 4),
            "real_assigned_rate": round(v["real_assigned"] / max(1, v["real_total"]), 4),
            "clutter_fp_rate": round(v["clutter_admitted"] / max(1, v["clutter_total"]), 4),
            "fragments": int(v["fragments"]),
            "flagged": int(v["flagged"]),
            "median_car_rms": _safe_round(med_n_raw, 5),
            "oracle_median_rms": _safe_round(or_med_n_raw, 5),
            "median_rms_ratio": _safe_ratio(med_n_raw, or_med_n_raw, 4),
        }

    return {
        "scenes": int(scenes),
        "cars_covered": int(cars_covered),
        "cars_total": int(cars_total),
        "car_coverage": round(cars_covered / max(1, cars_total), 4),
        "epoch_coverage": round(covered_epochs / max(1, oracle_epochs), 4),
        "purity": round(purity_num / max(1, purity_den), 4),
        "real_accuracy": round(real_correct / max(1, real_total), 4),
        "real_assigned_rate": round(real_assigned / max(1, real_total), 4),
        "clutter_fp_rate": round(clutter_admitted / max(1, clutter_total), 4),
        "clutter_admitted": int(clutter_admitted),
        "clutter_total": int(clutter_total),
        "empty_clean": int(empty_clean),
        "empty_total": int(empty_total),
        "empty_clean_str": f"{empty_clean}/{empty_total}",
        "empty_fp": int(empty_fp),
        "fragments": int(fragments),
        "flagged_cars": int(flagged_cars),
        "pooled_rts_rms": _safe_round(pooled_rms_raw, 5),
        "oracle_rts_rms": _safe_round(oracle_rms_raw, 5),
        "median_car_rms": _safe_round(med_car_rms_raw, 5),
        "oracle_median_rms": _safe_round(oracle_med_rms_raw, 5),
        "median_rms_ratio": _safe_ratio(med_car_rms_raw, oracle_med_rms_raw, 4),
        "by_n": by_n,
    }


def evaluate_model_bank(model, bank: Iterable[tuple]) -> dict[str, Any]:
    """Convenience wrapper evaluating any pure-ML model exposing `.eval()` and `.predict(raw)`."""
    import torch

    was_training = getattr(model, "training", False)
    model.eval()
    try:
        with torch.no_grad():
            return evaluate_predictions_bank(bank, lambda data, _motion: model.predict(data[1]))
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# Bank-Size-Invariant Selection Score (`dev_score`)
# ---------------------------------------------------------------------------

def dev_score(summary: Mapping[str, Any]) -> float:
    """Bank-size-invariant scalar selection score aligned with campaign targets.

    Supports both `eval_harness.evaluate_predictions_bank` summaries and legacy
    `eval_summary.json` dicts (where `empty_clean` is a `"k/n"` string).
    """
    cars_total = int(summary.get("cars_total", 0))
    cars_covered = int(summary.get("cars_covered", 0))
    car_cov = (
        float(summary["car_coverage"])
        if "car_coverage" in summary and summary["car_coverage"] is not None
        else cars_covered / max(1, cars_total)
    )
    epoch_cov = float(summary.get("epoch_coverage", 0.0))
    purity = float(summary.get("purity", 0.0))
    real_acc = float(summary.get("real_accuracy", 0.0))
    clutter_fp = float(summary.get("clutter_fp_rate", 0.0))

    raw_ec = summary.get("empty_clean")
    if isinstance(raw_ec, str) and "/" in raw_ec:
        a, b = raw_ec.split("/", 1)
        e_clean, e_tot = int(a), int(b)
    else:
        e_clean = int(raw_ec or 0)
        e_tot = int(summary.get("empty_total", 0))
    empty_fail_rate = (e_tot - e_clean) / e_tot if e_tot > 0 else 0.0

    if cars_total == 0:
        return float(-1.5 * clutter_fp - 1.5 * empty_fail_rate)

    frag_rate = float(summary.get("fragments", 0)) / cars_total
    flag_rate = float(summary.get("flagged_cars", 0)) / cars_total

    ratio = summary.get("median_rms_ratio")
    if ratio is None:
        med = summary.get("median_car_rms")
        or_med = summary.get("oracle_median_rms")
        if med is not None and or_med is not None and float(or_med) > 0.0:
            ratio = float(med) / float(or_med)
    if ratio is None or not math.isfinite(float(ratio)) or cars_covered == 0:
        rms_penalty = 1.5
    else:
        rms_penalty = min(1.5, 0.25 * math.log1p(max(0.0, float(ratio) - 1.0)))

    return float(
        2.5 * purity
        + 2.0 * real_acc
        + 1.5 * epoch_cov
        + 1.5 * car_cov
        - 1.5 * clutter_fp
        - 1.5 * empty_fail_rate
        - 0.8 * frag_rate
        - 0.8 * flag_rate
        - rms_penalty
    )


# ---------------------------------------------------------------------------
# Markdown Reporting Helpers
# ---------------------------------------------------------------------------

def _fmt_pct(val: float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    return f"{100.0 * float(val):.1f}%"


def _fmt_rms(val: float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    v = float(val)
    return f"{v:.5f}" if abs(v) < 0.01 else f"{v:.4f}"


def _fmt_ratio(val: float | None) -> str:
    if val is None or not math.isfinite(float(val)):
        return "—"
    r = float(val)
    return f"{r:.2f}×" if r < 10.0 else f"{r:.1f}×"


def format_metrics_markdown_table(
    rows: list[tuple[str, Mapping[str, Any]]] | Mapping[str, Mapping[str, Any]],
    *,
    include_dev_score: bool = False,
) -> str:
    """Format one or more evaluation summaries as a GitHub-flavored Markdown table."""
    items = list(rows.items()) if isinstance(rows, Mapping) else list(rows)
    headers = [
        "Regime",
        "Scenes",
        "Cars Cov",
        "Epoch Cov",
        "Purity",
        "Real Acc",
        "Clutter FP",
        "Empty Clean",
        "Frags",
        "Flags",
        "Med Car RMS",
        "Oracle Med RMS",
        "Ratio",
        "Pooled RMS",
    ]
    aligns = [
        "---",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
    ]
    if include_dev_score:
        headers.append("Dev Score")
        aligns.append("---:")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for label, s in items:
        scenes_val = s.get("scenes")
        scenes_str = str(int(scenes_val)) if scenes_val is not None else "—"

        cc = int(s.get("cars_covered", 0))
        ct = int(s.get("cars_total", 0))
        car_cov = (
            float(s["car_coverage"])
            if "car_coverage" in s and s["car_coverage"] is not None
            else (cc / max(1, ct))
        )
        cars_str = f"{cc}/{ct} ({100.0 * car_cov:.1f}%)"

        if "empty_clean_str" in s and s["empty_clean_str"] is not None:
            empty_str = str(s["empty_clean_str"])
        elif isinstance(s.get("empty_clean"), str):
            empty_str = str(s["empty_clean"])
        elif "empty_total" in s:
            empty_str = f"{int(s.get('empty_clean', 0))}/{int(s['empty_total'])}"
        else:
            empty_str = "—"

        med = s.get("median_car_rms")
        or_med = s.get("oracle_median_rms")
        ratio = s.get("median_rms_ratio")
        if ratio is None and med is not None and or_med is not None:
            ratio = _safe_ratio(float(med), float(or_med), 4)

        cols = [
            str(label),
            scenes_str,
            cars_str,
            _fmt_pct(s.get("epoch_coverage")),
            _fmt_pct(s.get("purity")),
            _fmt_pct(s.get("real_accuracy")),
            _fmt_pct(s.get("clutter_fp_rate")),
            empty_str,
            str(int(s.get("fragments", 0))),
            str(int(s.get("flagged_cars", 0))),
            _fmt_rms(med),
            _fmt_rms(or_med),
            _fmt_ratio(ratio),
            _fmt_rms(s.get("pooled_rts_rms")),
        ]
        if include_dev_score:
            cols.append(f"{dev_score(s):.3f}")
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def format_by_n_markdown_table(summary: Mapping[str, Any]) -> str:
    """Format the per-car-count `summary['by_n']` breakdown as a Markdown table."""
    by_n = summary.get("by_n", {})
    headers = [
        "n_cars",
        "Scenes",
        "Cars Cov",
        "Purity",
        "Real Acc",
        "Clutter FP",
        "Frags",
        "Flags",
        "Med Car RMS",
        "Oracle Med RMS",
        "Ratio",
    ]
    aligns = [
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(aligns) + " |",
    ]
    for k in sorted(by_n.keys(), key=lambda x: int(x)):
        v = by_n[k]
        scenes_str = str(int(v["scenes"])) if "scenes" in v and v["scenes"] is not None else "—"
        if "cars_covered" in v and "cars_total" in v:
            cc, ct = int(v["cars_covered"]), int(v["cars_total"])
            cov_pct = (
                float(v["car_coverage"])
                if "car_coverage" in v and v["car_coverage"] is not None
                else (cc / max(1, ct))
            )
            cars_str = f"{cc}/{ct} ({100.0 * cov_pct:.1f}%)" if ct > 0 else "0/0"
        else:
            cars_str = str(v.get("covered", "—"))

        med = v.get("median_car_rms")
        or_med = v.get("oracle_median_rms")
        ratio = v.get("median_rms_ratio")
        if ratio is None and med is not None and or_med is not None:
            ratio = _safe_ratio(float(med), float(or_med), 4)

        cols = [
            str(k),
            scenes_str,
            cars_str,
            _fmt_pct(v.get("purity")),
            _fmt_pct(v.get("real_accuracy")),
            _fmt_pct(v.get("clutter_fp_rate")),
            str(int(v.get("fragments", 0))),
            str(int(v.get("flagged", 0))),
            _fmt_rms(med),
            _fmt_rms(or_med),
            _fmt_ratio(ratio),
        ]
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)
