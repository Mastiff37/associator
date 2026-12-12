"""Phase 2B: Closed-Loop Robust Bidirectional KF/RTS Neural Refiner & End-to-End Pipeline.

Strict Contract:
  - Runs strictly on top of 100% cold-start Phase 1 outputs (zero oracle seeds).
  - Allowed inputs: Phase 1 features (h, logits_p1, prop_attn), per-report sigmas (R),
    generic approximate motion prior (MOTION / MARKOV_EVAL_MOTION), and robust
    bidirectional KF + LOO-RTS evidence from cold_start/robust_kf_evidence.py.
  - Strictly ZERO clutter_shift, ZERO sensor IDs, ZERO truth leakage, ZERO hand-coded
    gating or association heuristics.
  - Strictly invariant to row sign flips and strictly equivariant to report and slot
    permutations.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from model_v3 import slot_set_loss_v3
from robust_kf_evidence import compute_robust_kf_evidence


class ClosedLoopKFRefiner(nn.Module):
    """Shared per-pass neural refiner for closed-loop KF/RTS try-and-check iteration."""

    def __init__(
        self,
        d_model: int = 64,
        prop_heads: int = 6,
        d_slot: int = 48,
        slot_heads: int = 4,
        pass_cond: bool = False,
        kin_slot: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.prop_heads = prop_heads
        self.d_slot = d_slot
        self.slot_heads = slot_heads
        self.pass_cond = bool(pass_cond)
        self.kin_slot = bool(kin_slot)

        p_dim = 2 if self.pass_cond else 0
        k_dim = 2 if self.kin_slot else 0
        slot_h_mult = 3 if self.kin_slot else 2

        # Slot state encoder (active pooled h + orphan birth h [+ p1 residual orphan h] + E_slot[6] [+ kin + pass])
        self.slot_enc = nn.Sequential(
            nn.Linear(slot_h_mult * d_model + 6 + k_dim + p_dim, d_slot),
            nn.GELU(),
            nn.Linear(d_slot, d_slot),
            nn.LayerNorm(d_slot),
        )
        # Edge-biased K x K slot self-attention driven by E_ss[K, K, 4]
        assert d_slot % slot_heads == 0
        self.slot_d_head = d_slot // slot_heads
        self.slot_qkv = nn.Linear(d_slot, 3 * d_slot)
        self.slot_edge_mlp = nn.Sequential(
            nn.Linear(5, 16),  # 4 E_ss channels + is_self
            nn.SiLU(),
            nn.Linear(16, slot_heads),
        )
        self.slot_attn_out = nn.Linear(d_slot, d_slot)
        self.slot_norm1 = nn.LayerNorm(d_slot)
        self.slot_ffn = nn.Sequential(
            nn.Linear(d_slot, 2 * d_slot),
            nn.GELU(),
            nn.Linear(2 * d_slot, d_slot),
        )
        self.slot_norm2 = nn.LayerNorm(d_slot)

        # Report-slot compatibility projection
        self.rep_proj = nn.Linear(d_model, d_slot)
        self.slot_proj = nn.Linear(d_slot, d_slot)

        # Per-(report, slot) kinematic + neural fusion MLP
        pair_in_dim = 16 + 6 + k_dim + 4 + 7 + p_dim
        self.pair_enc = nn.Sequential(
            nn.Linear(pair_in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        self.pair_out = nn.Linear(96, 1)
        nn.init.zeros_(self.pair_out.weight)
        nn.init.zeros_(self.pair_out.bias)

        # Dedicated NIS/LLR clutter head (ZERO clutter_shift)
        self.h_clut_proj = nn.Linear(d_model, 16)
        self.clutter_head = nn.Sequential(
            nn.Linear(48 + 16 + 12 + p_dim, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.clutter_head[-1].weight)
        nn.init.zeros_(self.clutter_head[-1].bias)

        # Optional windowed belief propagation reusing Phase 1's prop_attn
        self.prop_track_mlp = nn.Sequential(
            nn.Linear(2 + 3 * prop_heads, 36),
            nn.SiLU(),
            nn.Linear(36, 1),
        )
        nn.init.zeros_(self.prop_track_mlp[-1].weight)
        nn.init.zeros_(self.prop_track_mlp[-1].bias)

        self.prop_clutter_mlp = nn.Sequential(
            nn.Linear(2 + 2 * prop_heads, 28),
            nn.SiLU(),
            nn.Linear(28, 1),
        )
        nn.init.zeros_(self.prop_clutter_mlp[-1].weight)
        nn.init.zeros_(self.prop_clutter_mlp[-1].bias)

        # Recurrent keep/edit gate with detached pass memory [N, 4]
        self.keep_gate = nn.Sequential(
            nn.Linear(10 + p_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.keep_gate[-1].weight)
        nn.init.zeros_(self.keep_gate[-1].bias)

    def config(self) -> dict[str, Any]:
        cfg = dict(
            d_model=self.d_model,
            prop_heads=self.prop_heads,
            d_slot=self.d_slot,
            slot_heads=self.slot_heads,
        )
        if self.pass_cond:
            cfg["pass_cond"] = True
        if self.kin_slot:
            cfg["kin_slot"] = True
        return cfg

    @staticmethod
    def next_memory(logits: torch.Tensor, prev_logits: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            probs = logits.softmax(dim=-1)
            top2 = logits.topk(2, dim=-1)
            margin = (top2.values[:, 0] - top2.values[:, 1]).asinh()
            prev_arg = prev_logits.argmax(dim=-1)
            cur_arg = top2.indices[:, 0]
            edited = (cur_arg != prev_arg).to(logits.dtype)
            return torch.stack(
                (torch.ones_like(margin), probs.amax(dim=-1), margin, edited), dim=-1
            )

    def step(
        self,
        h: torch.Tensor,
        logits_p1: torch.Tensor,
        prop_attn: torch.Tensor | None,
        logits_prev: torch.Tensor,
        mem_prev: torch.Tensor | None,
        kf_evidence: dict[str, Any],
        pass_ctx: tuple[float, float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, kp1 = logits_prev.shape
        k = kp1 - 1
        device = logits_prev.device
        dtype = logits_prev.dtype

        if n == 0:
            return logits_prev.clone(), torch.empty((0, 4), device=device, dtype=dtype)

        e_pair = torch.as_tensor(kf_evidence["E_pair"], device=device, dtype=dtype)  # [N, K, 16]
        e_slot = torch.as_tensor(kf_evidence["E_slot"], device=device, dtype=dtype)  # [K, 6]
        e_ss = torch.as_tensor(kf_evidence["E_ss"], device=device, dtype=dtype)  # [K, K, 4]
        e_slot_kin = (
            torch.as_tensor(kf_evidence["E_slot_kin"], device=device, dtype=dtype)
            if (self.kin_slot and "E_slot_kin" in kf_evidence)
            else torch.zeros((k, 2), device=device, dtype=dtype)
        )
        if self.pass_cond:
            p_frac, p_contam = pass_ctx if pass_ctx is not None else (0.5, 0.15)
            pass_vec = torch.tensor(
                [float(p_frac), (math.log(max(float(p_contam), 1e-3)) + 2.0) / 2.0],
                device=device,
                dtype=dtype,
            )  # [2]
        else:
            pass_vec = None

        logp_prev = logits_prev.log_softmax(dim=-1)
        probs_prev = logp_prev.exp()
        logp_p1 = logits_p1.log_softmax(dim=-1)
        probs_p1 = logp_p1.exp()

        # Unique incumbent index per report (in 0..K, where K = clutter)
        inc_idx = logits_prev.argmax(dim=-1)  # [N]
        is_unassigned = inc_idx == k
        is_inc_track = F.one_hot(inc_idx, num_classes=kp1)[:, :-1].to(dtype)  # [N, K]

        # Best LOO-RTS fit per report across active slots (channels 8=llr_s, 9=nis_s, 10=unc_s, 11=ok_s)
        llr_s = e_pair[:, :, 8]
        nis_s = e_pair[:, :, 9]
        unc_s = e_pair[:, :, 10]
        ok_s = e_pair[:, :, 11]
        ok_bool = ok_s > 0.5
        any_ok = ok_bool.any(dim=-1)

        masked_llr = llr_s.masked_fill(~ok_bool, -1e4)
        best_llr, best_k = masked_llr.max(dim=-1)
        best_llr = torch.where(any_ok, best_llr, torch.zeros_like(best_llr))
        best_nis = torch.where(
            any_ok, nis_s.gather(1, best_k[:, None]).squeeze(1), torch.zeros_like(best_llr)
        )
        best_unc = torch.where(
            any_ok, unc_s.gather(1, best_k[:, None]).squeeze(1), torch.zeros_like(best_llr)
        )

        # Incumbent LOO-RTS fit
        safe_inc = inc_idx.clamp(max=k - 1)
        inc_llr = torch.where(
            is_unassigned, torch.zeros_like(best_llr), llr_s.gather(1, safe_inc[:, None]).squeeze(1)
        )
        inc_nis = torch.where(
            is_unassigned, torch.zeros_like(best_llr), nis_s.gather(1, safe_inc[:, None]).squeeze(1)
        )
        inc_ok = torch.where(
            is_unassigned, torch.ones_like(best_llr), ok_s.gather(1, safe_inc[:, None]).squeeze(1)
        )

        # Orphan / poorly-explained weight (high when P1 thinks real, yet no slot explains it well)
        p_real_p1 = 1.0 - probs_p1[:, -1]
        orphan_score = p_real_p1 * torch.sigmoid(-best_llr)  # [N]

        # Step A: Slot state encoding + edge-biased K x K slot self-attention
        w_trk = probs_prev[:, :-1]  # [N, K]
        mass = w_trk.sum(dim=0).clamp_min(1e-4)  # [K]
        slot_h = (w_trk.T @ h) / mass[:, None]  # [K, D]
        orphan_h = (orphan_score[:, None] * h).sum(dim=0) / orphan_score.sum().clamp_min(1e-4)  # [D]
        slot_parts = [slot_h, orphan_h[None, :].expand(k, -1), e_slot]
        if self.kin_slot:
            w_p1_orph = probs_p1[:, :-1] * orphan_score[:, None]  # [N, K]
            p1_orph_h = (w_p1_orph.T @ h) / w_p1_orph.sum(dim=0).clamp_min(1e-4)[:, None]
            slot_parts.append(p1_orph_h)
            slot_parts.append(e_slot_kin)
        if pass_vec is not None:
            slot_parts.append(pass_vec[None, :].expand(k, -1))
        slot_in = torch.cat(slot_parts, dim=-1)
        s = self.slot_enc(slot_in)  # [K, Ds]

        # Edge-biased K x K attention
        s_norm = self.slot_norm1(s)
        qkv = self.slot_qkv(s_norm).reshape(k, 3, self.slot_heads, self.slot_d_head)
        sq = qkv[:, 0].transpose(0, 1)  # [H, K, Dh]
        sk = qkv[:, 1].transpose(0, 1)
        sv = qkv[:, 2].transpose(0, 1)
        eye_k = torch.eye(k, device=device, dtype=dtype).unsqueeze(-1)
        e_ss_in = torch.cat((e_ss, eye_k), dim=-1)  # [K, K, 5]
        s_bias = self.slot_edge_mlp(e_ss_in).permute(2, 0, 1)  # [H, K, K]
        s_attn = (torch.matmul(sq, sk.transpose(-2, -1)) * (self.slot_d_head ** -0.5) + s_bias).softmax(dim=-1)
        s_msg = torch.matmul(s_attn, sv).transpose(0, 1).reshape(k, self.d_slot)
        s = s + self.slot_attn_out(s_msg)
        s = s + self.slot_ffn(self.slot_norm2(s))

        # Step B: Per-(report, slot) kinematic + neural fusion
        compat_dot = (self.rep_proj(h) @ self.slot_proj(s).T) * (self.d_slot ** -0.5)  # [N, K]
        # Stitch affinity between incumbent slot and every candidate slot k
        e_ss_inc = e_ss[safe_inc]  # [N, K, 4]
        e_ss_inc = torch.where(is_unassigned[:, None, None], torch.zeros_like(e_ss_inc), e_ss_inc)

        pair_parts = [
            e_pair,  # [N, K, 16]
            e_slot[None, :, :].expand(n, -1, -1),  # [N, K, 6]
            e_ss_inc,  # [N, K, 4]
            logp_prev[:, :-1].unsqueeze(-1) / 5.0,
            probs_prev[:, :-1].unsqueeze(-1),
            logp_p1[:, :-1].unsqueeze(-1) / 5.0,
            is_inc_track.unsqueeze(-1),
            probs_prev[:, -1:].unsqueeze(-1).expand(n, k, 1),
            compat_dot.unsqueeze(-1),
            orphan_score[:, None, None].expand(n, k, 1),
        ]
        if self.kin_slot:
            pair_parts.append(e_slot_kin[None, :, :].expand(n, -1, -1))  # [N, K, 2]
        if pass_vec is not None:
            pair_parts.append(pass_vec[None, None, :].expand(n, k, -1))
        pair_feats = torch.cat(pair_parts, dim=-1)
        p_enc = self.pair_enc(pair_feats)  # [N, K, 48]
        ctx = p_enc.amax(dim=1, keepdim=True)  # [N, 1, 48]
        delta_track = self.pair_out(
            torch.cat((p_enc, ctx.expand_as(p_enc)), dim=-1)
        ).squeeze(-1)  # [N, K]
        cand_track = logp_prev[:, :-1] + delta_track

        # Step C: Dedicated NIS/LLR clutter head (ZERO clutter_shift)
        best_track_val = cand_track.amax(dim=-1, keepdim=True)
        clut_parts = [
            ctx[:, 0, :],
            self.h_clut_proj(h),
            best_llr[:, None],
            best_nis[:, None],
            best_unc[:, None],
            any_ok.to(dtype)[:, None],
            inc_llr[:, None],
            inc_nis[:, None],
            inc_ok[:, None],
            logp_p1[:, -1:] / 5.0,
            logp_prev[:, -1:] / 5.0,
            probs_prev[:, -1:],
            is_unassigned.to(dtype)[:, None],
            best_track_val / 5.0,
        ]
        if pass_vec is not None:
            clut_parts.append(pass_vec[None, :].expand(n, -1))
        clut_in = torch.cat(clut_parts, dim=-1)
        cand_clutter = logp_prev[:, -1:] + self.clutter_head(clut_in)

        # Step D: Windowed belief propagation using Phase 1's learned prop_attn
        if prop_attn is not None and prop_attn.shape[0] == self.prop_heads:
            pre_probs = torch.cat((cand_track, cand_clutter), dim=-1).softmax(dim=-1)
            msg = torch.matmul(prop_attn, pre_probs.unsqueeze(0)).permute(1, 2, 0)  # [N, K+1, Hp]
            t_msg = msg[:, :-1, :]
            c_msg = msg[:, -1:, :]
            top2_msg = t_msg.topk(2, dim=1)
            best_v = top2_msg.values[:, 0:1, :]
            second_v = top2_msg.values[:, 1:2, :]
            is_top = (
                torch.arange(k, device=device)[None, :, None] == top2_msg.indices[:, 0:1, :]
            )
            other_max = torch.where(is_top, second_v, best_v)
            tp_in = torch.cat(
                (
                    cand_track.unsqueeze(-1) / 5.0,
                    pre_probs[:, :-1].unsqueeze(-1),
                    t_msg,
                    c_msg.expand_as(t_msg),
                    other_max,
                ),
                dim=-1,
            )
            cand_track = cand_track + self.prop_track_mlp(tp_in).squeeze(-1)

            cp_in = torch.cat(
                (
                    cand_clutter / 5.0,
                    pre_probs[:, -1:],
                    c_msg[:, 0, :],
                    best_v[:, 0, :],
                ),
                dim=-1,
            )
            cand_clutter = cand_clutter + self.prop_clutter_mlp(cp_in)

        full = torch.cat((cand_track, cand_clutter), dim=-1)  # [N, K+1]

        # Step E: Recurrent keep/edit gate for multi-pass stability (no 2-cycles)
        if mem_prev is None:
            mem_prev = torch.zeros((n, 4), device=device, dtype=dtype)
        inc_logit = full.gather(1, inc_idx[:, None])
        alts = full.scatter(1, inc_idx[:, None], -torch.inf)
        raw_odds = inc_logit - alts.logsumexp(dim=-1, keepdim=True)
        keep_parts = [
            mem_prev,
            raw_odds.asinh(),
            inc_llr[:, None],
            inc_nis[:, None],
            inc_ok[:, None],
            is_unassigned.to(dtype)[:, None],
            full.softmax(dim=-1)[:, -1:],
        ]
        if pass_vec is not None:
            keep_parts.append(pass_vec[None, :].expand(n, -1))
        keep_in = torch.cat(keep_parts, dim=-1)
        keep_odds = raw_odds + self.keep_gate(keep_in)
        edit_logp = F.logsigmoid(-keep_odds) + alts.log_softmax(dim=-1)
        out_logits = edit_logp.scatter(1, inc_idx[:, None], F.logsigmoid(keep_odds))
        mem_next = self.next_memory(out_logits, logits_prev)
        return out_logits, mem_next


def run_cold_start_pipeline(
    phase1_model: nn.Module,
    phase2_refiner: ClosedLoopKFRefiner,
    reports,
    raw,
    sigmas,
    motion,
    *,
    n_passes: int = 3,
    kf_kwargs: dict[str, Any] | None = None,
    contam_schedule: list[float] | tuple[float, ...] | None = None,
    detach_phase1: bool = True,
) -> dict[str, Any]:
    """Run 100% cold-start Phase 1 followed by n_passes closed-loop KF -> Refiner passes."""
    kf_cfg = dict(contamination=0.20, weight_mode="conf_argmax", weight_gamma=1.0, w_min=0.05)
    if kf_kwargs:
        kf_cfg.update(kf_kwargs)
    if contam_schedule is not None:
        sched = [float(c) for c in contam_schedule]
        n_passes = len(sched)
    else:
        sched = [float(kf_cfg["contamination"])] * int(n_passes)

    if detach_phase1:
        with torch.no_grad():
            p1_out = phase1_model(raw, return_aux=True)
            logits_p1 = p1_out["logits"].detach()
            h = p1_out["h"].detach()
            prop_attn = p1_out["prop_attn"].detach() if "prop_attn" in p1_out else None
    else:
        p1_out = phase1_model(raw, return_aux=True)
        logits_p1 = p1_out["logits"]
        h = p1_out["h"]
        prop_attn = p1_out.get("prop_attn")

    num_slots = logits_p1.shape[1] - 1

    def to_pred(lg: torch.Tensor) -> np.ndarray:
        if lg.shape[0] == 0:
            return np.empty(0, dtype=int)
        a = lg.detach().argmax(dim=-1).cpu().numpy()
        return np.where(a == num_slots, -1, a)

    logits_cur = logits_p1
    mem = None
    pass_logits = [logits_p1]
    pass_preds = [to_pred(logits_p1)]

    m_sched = len(sched)
    for pass_i, pass_c in enumerate(sched):
        probs_np = logits_cur.detach().softmax(dim=-1).cpu().numpy()
        step_kf = dict(kf_cfg, contamination=pass_c)
        kf_ev = compute_robust_kf_evidence(reports, sigmas, probs_np, motion, **step_kf)
        p_frac = pass_i / max(1, m_sched - 1)
        logits_next, mem = phase2_refiner.step(
            h, logits_p1, prop_attn, logits_cur.detach(), mem, kf_ev, pass_ctx=(p_frac, pass_c)
        )
        pass_logits.append(logits_next)
        pass_preds.append(to_pred(logits_next))
        logits_cur = logits_next

    return dict(
        pred=pass_preds[-1],
        logits=pass_logits[-1],
        pass_preds=pass_preds,
        pass_logits=pass_logits,
    )


def phase2_unrolled_loss(
    pass_logits: list[torch.Tensor],
    src: torch.Tensor,
    *,
    clutter_start: float = 0.35,
    clutter_end: float = 0.55,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Deep-supervised permutation-invariant set loss over Phase 2 passes with progressive clutter precision."""
    ref_logits = pass_logits[1:]
    m = len(ref_logits)
    weights = [0.30 + 0.70 * (i / max(1, m - 1)) for i in range(m)]
    w_sum = sum(weights)
    losses = []
    for i, lg in enumerate(ref_logits):
        frac = i / max(1, m - 1)
        cw = clutter_start + (clutter_end - clutter_start) * frac
        losses.append(slot_set_loss_v3(lg, src, clutter_weight=cw))
    total = sum((w / w_sum) * l for w, l in zip(weights, losses))
    metrics = {f"p{i+1}": float(l.detach()) for i, l in enumerate(losses)}
    metrics["total"] = float(total.detach())
    return total, metrics
