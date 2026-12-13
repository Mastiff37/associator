"""Phase 2E ClosedLoopKFRefinerV2: Directional-Protected Multi-Orphan KF Refiner.

Upgrades over Phase 2D (ClosedLoopKFRefiner):
  1. Directional Disagreement Protection (llr_adp, nis_adp, dir_agree, E_slot_dir):
     Smoothly blends Fraser-Potter 2-filter LOO-RTS LLR with the cleaner directional
     filter (max(LLR_f, LLR_b)) when Forward & Backward disagree (d2_fb large), preventing
     a poisoned pass inside the t<15s crossing knot from dragging down the clean half or
     locking 2-view scenes into Ghost Chimeras.
  2. Equivariant Multi-Orphan Diversity + Birth Residual (birth_mlp):
     Instead of broadcasting one identical orphan_h to every empty slot, extracts greedy
     distinct uncovered modes from Phase 1 affinity over poorly-explained reports (including
     merged cars trapped in overloaded slots) and assigns them 1-to-1 to empty slots ranked
     strictly by permutation-equivariant slot keys so multiple missed cars birth at once.
  3. Seam-Cleaned E_ss (median over t - t0 >= 0.18*T) + Student-t IRLS (robust_df) +
     Directional Slot Health E_slot_dir [K, 6].

Strict Zero-Leakage Contract:
  - Uses ONLY (t, z, J, valid), measurement sigmas, generic motion prior, Phase 1 outputs,
    and causal/LOO KF evidence computed from running predictions.
  - Strictly invariant to row sign flips and report permutations (with ties).
  - Strictly equivariant to 12-slot permutations.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from robust_kf_evidence import compute_robust_kf_evidence


class ClosedLoopKFRefinerV2(nn.Module):
    """Directional-protected, multi-orphan closed-loop KF evidence refiner."""

    def __init__(
        self,
        d_model: int = 64,
        prop_heads: int = 6,
        d_slot: int = 56,
        slot_heads: int = 4,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.prop_heads = int(prop_heads)
        self.d_slot = int(d_slot)
        self.slot_heads = int(slot_heads)
        assert d_slot % slot_heads == 0
        self.slot_d_head = d_slot // slot_heads

        # Slot encoder inputs:
        # slot_h(D) + orphan_h_slot(D) + e_slot(6) + e_slot_kin(2) + e_slot_dir(6)
        # + p1_orph_h(D) + empty_soft(1) + orphan_mass(1) + pass_vec(2) = 3D + 18
        slot_in_dim = 3 * self.d_model + 18
        self.slot_enc = nn.Sequential(
            nn.Linear(slot_in_dim, d_slot),
            nn.SiLU(),
            nn.Linear(d_slot, d_slot),
            nn.LayerNorm(d_slot),
        )
        self.slot_norm1 = nn.LayerNorm(d_slot)
        self.slot_qkv = nn.Linear(d_slot, 3 * d_slot)
        self.slot_edge_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(),
            nn.Linear(16, slot_heads),
        )
        self.slot_attn_out = nn.Linear(d_slot, d_slot)
        self.slot_norm2 = nn.LayerNorm(d_slot)
        self.slot_ffn = nn.Sequential(
            nn.Linear(d_slot, 2 * d_slot),
            nn.GELU(),
            nn.Linear(2 * d_slot, d_slot),
        )

        self.rep_proj = nn.Linear(self.d_model, d_slot)
        self.slot_proj = nn.Linear(d_slot, d_slot)

        # Pair encoder inputs (52 channels):
        # e_pair(16) + dir_feats(7) + e_slot(6) + e_slot_kin(2) + e_slot_dir(6) + e_ss_inc(4)
        # + logp_prev(1) + probs_prev(1) + logp_p1(1) + is_inc(1) + probs_clut(1)
        # + compat_dot(1) + orphan_score(1) + orphan_compat(1) + empty_soft(1) + pass_vec(2)
        pair_in_dim = 52
        self.pair_enc = nn.Sequential(
            nn.Linear(pair_in_dim, d_slot),
            nn.SiLU(),
            nn.Linear(d_slot, d_slot),
            nn.LayerNorm(d_slot),
        )
        self.pair_out = nn.Linear(2 * d_slot, 1)
        nn.init.zeros_(self.pair_out.weight)
        nn.init.zeros_(self.pair_out.bias)

        # Equivariant empty-slot multi-orphan birth head (10 channels)
        self.birth_scale = nn.Parameter(torch.tensor(2.5))
        self.birth_mlp = nn.Sequential(
            nn.Linear(10, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.birth_mlp[-1].weight)
        nn.init.zeros_(self.birth_mlp[-1].bias)

        # Clutter head inputs:
        # ctx(Ds) + h_clut_proj(16) + scalar_kin(12) + priors(5) + pass_vec(2) = Ds + 35
        self.h_clut_proj = nn.Linear(self.d_model, 16)
        clut_in_dim = d_slot + 35
        self.clutter_head = nn.Sequential(
            nn.Linear(clut_in_dim, d_slot),
            nn.SiLU(),
            nn.Linear(d_slot, 1),
        )
        nn.init.zeros_(self.clutter_head[-1].weight)
        nn.init.zeros_(self.clutter_head[-1].bias)

        # Propagation refinement over Phase 1's prop_attn
        self.prop_track_mlp = nn.Sequential(
            nn.Linear(2 + 3 * prop_heads, 40),
            nn.SiLU(),
            nn.Linear(40, 1),
        )
        nn.init.zeros_(self.prop_track_mlp[-1].weight)
        nn.init.zeros_(self.prop_track_mlp[-1].bias)

        self.prop_clutter_mlp = nn.Sequential(
            nn.Linear(2 + 2 * prop_heads, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.prop_clutter_mlp[-1].weight)
        nn.init.zeros_(self.prop_clutter_mlp[-1].bias)

        # Conservative residual update gate
        self.keep_gate = nn.Sequential(
            nn.Linear(6, 20),
            nn.SiLU(),
            nn.Linear(20, 1),
        )
        nn.init.zeros_(self.keep_gate[-1].weight)
        nn.init.constant_(self.keep_gate[-1].bias, 0.5)

    def config(self) -> dict[str, Any]:
        return dict(
            arch="ClosedLoopKFRefinerV2",
            d_model=self.d_model,
            prop_heads=self.prop_heads,
            d_slot=self.d_slot,
            slot_heads=self.slot_heads,
        )

    @staticmethod
    def _tie_safe_margin_and_gain(
        scores: torch.Tensor,
        ok_mask: torch.Tensor,
        inc_idx: torch.Tensor,
        is_unassigned: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute tie-safe rival margin and own gain from score matrix [N, K]."""
        n, k = scores.shape
        masked = scores.masked_fill(~ok_mask, -1e4)
        if k >= 2:
            top2 = masked.topk(2, dim=1)
            top1_val = top2.values[:, 0:1]
            top2_val = top2.values[:, 1:2]
            top1_idx = top2.indices[:, 0:1]
            is_top1 = torch.arange(k, device=scores.device)[None, :] == top1_idx
            best_other = torch.where(is_top1, top2_val, top1_val)
            has_other = best_other > -5e3
            valid_rival = ok_mask & has_other
            rival_margin = torch.where(valid_rival, scores - best_other, torch.zeros_like(scores))
        else:
            rival_margin = torch.zeros_like(scores)

        safe_inc = inc_idx.clamp(max=k - 1)
        inc_val = scores.gather(1, safe_inc[:, None]).squeeze(1)
        inc_ok = ok_mask.gather(1, safe_inc[:, None]).squeeze(1)
        own_val = torch.where(is_unassigned, torch.zeros_like(inc_val), inc_val)
        own_ok = torch.where(is_unassigned, torch.ones_like(inc_ok), inc_ok)
        valid_gain = ok_mask & own_ok[:, None]
        own_gain = torch.where(valid_gain, scores - own_val[:, None], torch.zeros_like(scores))
        return rival_margin, own_gain

    @torch.no_grad()
    def _multi_orphan_targets(
        self,
        h: torch.Tensor,
        aff_emb: torch.Tensor | None,
        aff_scale: float,
        aff_bias: float,
        orphan_score: torch.Tensor,
        p_real_p1: torch.Tensor,
        probs_prev: torch.Tensor,
        logits_prev: torch.Tensor,
        inc_cnt: torch.Tensor,
        has_kf: torch.Tensor,
        prop_attn: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Equivariantly assign K distinct uncovered residual modes to empty slots."""
        n, k = probs_prev.shape[0], probs_prev.shape[1] - 1
        device, dtype = h.device, h.dtype
        is_empty = (~has_kf) | (inc_cnt < 3)

        global_orph_h = (orphan_score[:, None] * h).sum(dim=0) / orphan_score.sum().clamp_min(1e-4)
        orphan_h_slot = global_orph_h[None, :].expand(k, -1).clone()
        orphan_compat = torch.zeros((n, k), device=device, dtype=dtype)
        orphan_mass = torch.zeros((k,), device=device, dtype=dtype)
        orphan_gate = torch.zeros((k,), device=device, dtype=dtype)

        if not bool(is_empty.any().item()):
            return orphan_h_slot, orphan_compat, orphan_mass, orphan_gate, is_empty

        if aff_emb is None:
            u_aff = F.normalize(h, dim=-1, eps=1e-6)
        else:
            u_aff = F.normalize(aff_emb.to(device=device, dtype=dtype), dim=-1, eps=1e-6)

        soft_mass = probs_prev[:, :-1].sum(dim=0)
        slot_key = (
            inc_cnt.to(dtype)
            + 1e-2 * soft_mass
            + 1e-3 * probs_prev[:, :-1].amax(dim=0)
            + 1e-4 * logits_prev[:, :-1].mean(dim=0)
            + 1e-5 * logits_prev[:, :-1].amax(dim=0)
        )
        empty_keys = torch.where(is_empty, slot_key, torch.full_like(slot_key, -1e9))
        order_desc = torch.argsort(empty_keys, descending=True)
        n_empty = int(is_empty.sum().item())

        w_o = orphan_score * p_real_p1
        cos_mat = u_aff @ u_aff.T
        if prop_attn is not None and prop_attn.shape[-1] == n:
            pa = prop_attn.mean(dim=0)
            psym = 0.5 * (pa + pa.T)
            density_o = w_o * ((cos_mat > 0.35).to(dtype) @ w_o + 5.0 * (psym @ w_o))
        else:
            psym = None
            density_o = w_o * ((cos_mat > 0.35).to(dtype) @ w_o)
        h_energy = torch.sigmoid((h * h).mean(dim=-1) - 1.0)
        uncov_o = torch.ones((n,), device=device, dtype=dtype)

        for r in range(n_empty):
            slot_k = int(order_desc[r].item())
            tie_brk = 1e-3 * w_o * (probs_prev[:, slot_k] + 0.1 * h_energy)
            sc_r = (density_o + tie_brk) * uncov_o.square()
            sc_std = sc_r.std().clamp_min(1e-4)
            sc_norm = (sc_r - sc_r.amax()) / sc_std
            a_r = (25.0 * sc_norm).softmax(dim=0)
            u_r = F.normalize(a_r @ u_aff, dim=-1, eps=1e-6)
            cos_r = u_aff @ u_r
            sim = ((cos_r - 0.35) / 0.55).clamp(0.0, 1.0)
            if psym is not None:
                psim_r = psym @ a_r
                psim_r = (psim_r / psim_r.amax().clamp_min(1e-6) * 2.0).clamp(0.0, 1.0)
                sim = torch.maximum(sim, psim_r)
            m_r = w_o * uncov_o * sim.square()
            m_sum = m_r.sum()
            gate_r = torch.sigmoid(0.35 * (m_sum - 8.0))
            orphan_h_slot[slot_k] = (m_r[:, None] * h).sum(dim=0) / m_sum.clamp_min(1e-4)
            orphan_compat[:, slot_k] = m_r
            orphan_mass[slot_k] = torch.log1p(m_sum) / 5.0
            orphan_gate[slot_k] = gate_r
            uncov_o = uncov_o * (1.0 - sim)

        return orphan_h_slot, orphan_compat, orphan_mass, orphan_gate, is_empty

    def step(
        self,
        h: torch.Tensor,
        logits_p1: torch.Tensor,
        prop_attn: torch.Tensor | None,
        logits_prev: torch.Tensor,
        kf_evidence: dict[str, Any],
        pass_ctx: tuple[float, float],
        *,
        aff_emb: torch.Tensor | None = None,
        aff_scale: float = 2.25,
        aff_bias: float = -1.0,
    ) -> torch.Tensor:
        n, kp1 = logits_prev.shape
        k = kp1 - 1
        device = logits_prev.device
        dtype = logits_prev.dtype

        if n == 0:
            return logits_prev.clone()

        e_pair = torch.as_tensor(kf_evidence["E_pair"], device=device, dtype=dtype)
        e_slot = torch.as_tensor(kf_evidence["E_slot"], device=device, dtype=dtype)
        e_slot_kin = torch.as_tensor(kf_evidence["E_slot_kin"], device=device, dtype=dtype)
        e_slot_dir = (
            torch.as_tensor(kf_evidence["E_slot_dir"], device=device, dtype=dtype)
            if "E_slot_dir" in kf_evidence
            else torch.zeros((k, 6), device=device, dtype=dtype)
        )
        e_ss = torch.as_tensor(kf_evidence["E_ss"], device=device, dtype=dtype)

        p_frac, p_contam = pass_ctx
        pass_vec = torch.tensor(
            [float(p_frac), (math.log(max(float(p_contam), 1e-3)) + 2.0) / 2.0],
            device=device,
            dtype=dtype,
        )

        logp_prev = logits_prev.log_softmax(dim=-1)
        probs_prev = logp_prev.exp()
        logp_p1 = logits_p1.log_softmax(dim=-1)
        probs_p1 = logp_p1.exp()

        inc_idx = logits_prev.argmax(dim=-1)
        is_unassigned = inc_idx == k
        is_inc_track = F.one_hot(inc_idx, num_classes=kp1)[:, :-1].to(dtype)

        # Directional disagreement-protected KF evidence
        llr_f, nis_f, ok_f = e_pair[:, :, 0], e_pair[:, :, 1], e_pair[:, :, 3] > 0.5
        llr_b, nis_b, ok_b = e_pair[:, :, 4], e_pair[:, :, 5], e_pair[:, :, 7] > 0.5
        llr_s, nis_s, unc_s, ok_s = (
            e_pair[:, :, 8],
            e_pair[:, :, 9],
            e_pair[:, :, 10],
            e_pair[:, :, 11] > 0.5,
        )
        d2_fb_c = e_pair[:, :, 13]

        any_dir = ok_f | ok_b
        any_ok_mat = ok_s | any_dir
        best_dir_llr = torch.maximum(
            llr_f.masked_fill(~ok_f, -1e4),
            llr_b.masked_fill(~ok_b, -1e4),
        )
        best_dir_llr = torch.where(any_dir, best_dir_llr, llr_s)

        nis_min_dir = torch.minimum(
            nis_f.masked_fill(~ok_f, 1e4),
            nis_b.masked_fill(~ok_b, 1e4),
        )
        nis_min_dir = torch.where(any_dir, nis_min_dir, nis_s)

        both_fb = ok_f & ok_b
        alpha_agree = torch.where(
            both_fb & ok_s,
            torch.exp(-3.0 * torch.relu(d2_fb_c - 0.35)),
            torch.zeros_like(llr_s),
        )
        llr_adp = alpha_agree * llr_s + (1.0 - alpha_agree) * best_dir_llr
        nis_adp = alpha_agree * nis_s + (1.0 - alpha_agree) * nis_min_dir

        rival_adp, own_gain_adp = self._tie_safe_margin_and_gain(
            llr_adp, any_ok_mat, inc_idx, is_unassigned
        )

        any_ok = any_ok_mat.any(dim=-1)
        masked_adp = llr_adp.masked_fill(~any_ok_mat, -1e4)
        best_llr_adp, best_k = masked_adp.max(dim=-1)
        best_llr_adp = torch.where(any_ok, best_llr_adp, torch.zeros_like(best_llr_adp))
        best_nis_adp = torch.where(
            any_ok, nis_adp.gather(1, best_k[:, None]).squeeze(1), torch.zeros_like(best_llr_adp)
        )
        best_nis_min = torch.where(
            any_ok, nis_min_dir.gather(1, best_k[:, None]).squeeze(1), torch.zeros_like(best_llr_adp)
        )
        best_dir_row = torch.where(
            any_ok, best_dir_llr.gather(1, best_k[:, None]).squeeze(1), torch.zeros_like(best_llr_adp)
        )
        best_unc = torch.where(
            any_ok, unc_s.gather(1, best_k[:, None]).squeeze(1), torch.zeros_like(best_llr_adp)
        )
        best_llr_s = torch.where(
            any_ok, llr_s.gather(1, best_k[:, None]).squeeze(1), torch.zeros_like(best_llr_adp)
        )

        safe_inc = inc_idx.clamp(max=k - 1)
        inc_llr_adp = torch.where(
            is_unassigned, torch.zeros_like(best_llr_adp), llr_adp.gather(1, safe_inc[:, None]).squeeze(1)
        )
        inc_nis_adp = torch.where(
            is_unassigned, torch.zeros_like(best_llr_adp), nis_adp.gather(1, safe_inc[:, None]).squeeze(1)
        )
        inc_nis_min = torch.where(
            is_unassigned, torch.zeros_like(best_llr_adp), nis_min_dir.gather(1, safe_inc[:, None]).squeeze(1)
        )
        inc_d2_fb = torch.where(
            is_unassigned, torch.zeros_like(best_llr_adp), d2_fb_c.gather(1, safe_inc[:, None]).squeeze(1)
        )
        inc_ok = torch.where(
            is_unassigned,
            torch.ones_like(best_llr_adp),
            any_ok_mat.gather(1, safe_inc[:, None]).squeeze(1).to(dtype),
        )

        # Unexplained real score (catches both clutter-dropped cars AND merged extra cars!)
        p_real_p1 = 1.0 - probs_p1[:, -1]
        orphan_score = p_real_p1 * torch.sigmoid(-best_llr_adp * 2.0)

        w_trk = probs_prev[:, :-1]
        mass = w_trk.sum(dim=0)
        inc_cnt = is_inc_track.sum(dim=0)
        has_kf = e_slot[:, 0] > 0.5
        empty_soft = torch.maximum(1.0 - e_slot[:, 0], torch.sigmoid(3.0 - inc_cnt))
        orphan_h_slot, orphan_compat, orphan_mass, orphan_gate, _ = self._multi_orphan_targets(
            h,
            aff_emb,
            aff_scale,
            aff_bias,
            orphan_score,
            p_real_p1,
            probs_prev,
            logits_prev,
            inc_cnt,
            has_kf,
            prop_attn=prop_attn,
        )

        # Step A: Slot state encoding + edge-biased K x K attention
        slot_h = (w_trk.T @ h) / mass.clamp_min(1e-4)[:, None]
        w_p1_orph = probs_p1[:, :-1] * orphan_score[:, None]
        p1_orph_h = (w_p1_orph.T @ h) / w_p1_orph.sum(dim=0).clamp_min(1e-4)[:, None]
        slot_in = torch.cat(
            (
                slot_h,
                orphan_h_slot,
                e_slot,
                e_slot_kin,
                e_slot_dir,
                p1_orph_h,
                empty_soft[:, None],
                orphan_mass[:, None],
                pass_vec[None, :].expand(k, -1),
            ),
            dim=-1,
        )
        s = self.slot_enc(slot_in)

        s_norm = self.slot_norm1(s)
        qkv = self.slot_qkv(s_norm).reshape(k, 3, self.slot_heads, self.slot_d_head)
        sq = qkv[:, 0].transpose(0, 1)
        sk = qkv[:, 1].transpose(0, 1)
        sv = qkv[:, 2].transpose(0, 1)
        eye_k = torch.eye(k, device=device, dtype=dtype).unsqueeze(-1)
        s_bias = self.slot_edge_mlp(torch.cat((e_ss, eye_k), dim=-1)).permute(2, 0, 1)
        s_attn = (torch.matmul(sq, sk.transpose(-2, -1)) * (self.slot_d_head ** -0.5) + s_bias).softmax(dim=-1)
        s_msg = torch.matmul(s_attn, sv).transpose(0, 1).reshape(k, self.d_slot)
        s = s + self.slot_attn_out(s_msg)
        s = s + self.slot_ffn(self.slot_norm2(s))

        # Step B: Per-(report, slot) kinematic + directional + neural fusion
        compat_dot = (self.rep_proj(h) @ self.slot_proj(s).T) * (self.d_slot ** -0.5)
        e_ss_inc = torch.where(is_unassigned[:, None, None], torch.zeros_like(e_ss[safe_inc]), e_ss[safe_inc])

        dir_feats = torch.stack(
            (llr_adp, nis_adp, best_dir_llr, nis_min_dir, rival_adp, own_gain_adp, alpha_agree),
            dim=-1,
        )
        pair_feats = torch.cat(
            (
                e_pair,
                dir_feats,
                e_slot[None, :, :].expand(n, -1, -1),
                e_slot_kin[None, :, :].expand(n, -1, -1),
                e_slot_dir[None, :, :].expand(n, -1, -1),
                e_ss_inc,
                logp_prev[:, :-1].unsqueeze(-1) / 5.0,
                probs_prev[:, :-1].unsqueeze(-1),
                logp_p1[:, :-1].unsqueeze(-1) / 5.0,
                is_inc_track.unsqueeze(-1),
                probs_prev[:, -1:].unsqueeze(-1).expand(n, k, 1),
                compat_dot.unsqueeze(-1),
                orphan_score[:, None, None].expand(n, k, 1),
                orphan_compat.unsqueeze(-1),
                empty_soft[None, :, None].expand(n, -1, 1),
                pass_vec[None, None, :].expand(n, k, -1),
            ),
            dim=-1,
        )
        p_enc = self.pair_enc(pair_feats)
        ctx = p_enc.amax(dim=1, keepdim=True)
        delta_track = self.pair_out(torch.cat((p_enc, ctx.expand_as(p_enc)), dim=-1)).squeeze(-1)

        # Equivariant birth boost ONLY on empty slots aligned with uncovered residual modes
        birth_in = torch.stack(
            (
                orphan_compat,
                orphan_score[:, None].expand(n, k),
                p_real_p1[:, None].expand(n, k),
                best_llr_adp[:, None].expand(n, k),
                llr_adp,
                nis_adp,
                empty_soft[None, :].expand(n, k),
                orphan_mass[None, :].expand(n, k),
                pass_vec[0].expand(n, k),
                pass_vec[1].expand(n, k),
            ),
            dim=-1,
        )
        birth_delta = (
            empty_soft[None, :]
            * orphan_gate[None, :]
            * (self.birth_scale * orphan_compat + self.birth_mlp(birth_in).squeeze(-1))
        )
        cand_track = logp_prev[:, :-1] + delta_track + birth_delta

        # Step C: Calibrated directional clutter head
        best_track_val = cand_track.amax(dim=-1, keepdim=True)
        clut_in = torch.cat(
            (
                ctx[:, 0, :],
                self.h_clut_proj(h),
                best_llr_adp[:, None],
                best_llr_s[:, None],
                best_dir_row[:, None],
                best_nis_adp[:, None],
                best_nis_min[:, None],
                best_unc[:, None],
                any_ok.to(dtype)[:, None],
                inc_llr_adp[:, None],
                inc_nis_adp[:, None],
                inc_nis_min[:, None],
                inc_d2_fb[:, None],
                inc_ok[:, None],
                p_real_p1[:, None],
                logp_p1[:, -1:] / 5.0,
                logp_prev[:, -1:] / 5.0,
                probs_prev[:, -1:],
                best_track_val / 5.0,
                pass_vec[None, :].expand(n, -1),
            ),
            dim=-1,
        )
        cand_clutter = logp_prev[:, -1:] + self.clutter_head(clut_in)

        # Step D: Propagation refinement over Phase 1's learned prop_attn
        if prop_attn is not None and prop_attn.shape[0] == self.prop_heads:
            pre_probs = torch.cat((cand_track, cand_clutter), dim=-1).softmax(dim=-1)
            msg = torch.matmul(prop_attn, pre_probs.unsqueeze(0)).permute(1, 2, 0)
            t_msg = msg[:, :-1, :]
            c_msg = msg[:, -1:, :]
            top2_msg = t_msg.topk(min(2, k), dim=1)
            best_v = top2_msg.values[:, 0:1, :]
            if k >= 2:
                second_v = top2_msg.values[:, 1:2, :]
                is_top = torch.arange(k, device=device)[None, :, None] == top2_msg.indices[:, 0:1, :]
                other_max = torch.where(is_top, second_v, best_v)
            else:
                other_max = torch.zeros_like(best_v)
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

        cand = torch.cat((cand_track, cand_clutter), dim=-1)

        # Residual gate (slightly stronger blend on high-confidence KF OR empty-slot birth)
        max_birth = (empty_soft[None, :] * orphan_gate[None, :] * orphan_compat).amax(dim=-1)
        gate_in = torch.stack(
            (
                any_ok.to(dtype),
                best_llr_adp,
                inc_llr_adp,
                orphan_score,
                max_birth,
                1.0 - probs_prev.amax(dim=-1),
            ),
            dim=-1,
        )
        gate = torch.sigmoid(self.keep_gate(gate_in))
        logits_next = (1.0 - gate) * logits_prev + gate * cand
        return logits_next - logits_next.logsumexp(dim=-1, keepdim=True)


def run_phase2e_pipeline(
    phase1_model: nn.Module,
    phase2_refiner: ClosedLoopKFRefinerV2,
    reports,
    raw,
    sigmas,
    motion,
    *,
    n_passes: int = 6,
    kf_kwargs: dict[str, Any] | None = None,
    contam_schedule: list[float] | tuple[float, ...] | None = None,
    detach_phase1: bool = True,
) -> dict[str, Any]:
    """Run Phase 1 followed by multi-pass closed-loop KF evidence refinement (V2)."""
    if contam_schedule is not None:
        sched = [float(c) for c in contam_schedule]
    else:
        sched = [0.30, 0.24, 0.18, 0.12, 0.08, 0.05][: max(1, int(n_passes))]
    n_passes = len(sched)

    if detach_phase1:
        with torch.no_grad():
            p1_out = phase1_model(raw, return_aux=True)
    else:
        p1_out = phase1_model(raw, return_aux=True)

    logits_p1 = p1_out["logits"].detach() if detach_phase1 else p1_out["logits"]
    h = p1_out["h"].detach() if detach_phase1 else p1_out["h"]
    prop_attn = p1_out.get("prop_attn")
    if prop_attn is not None and detach_phase1:
        prop_attn = prop_attn.detach()
    aff_emb = p1_out.get("aff_emb")
    if aff_emb is not None and detach_phase1:
        aff_emb = aff_emb.detach()
    aff_scale = float(p1_out["aff_scale"].item()) if "aff_scale" in p1_out else 2.25
    aff_bias = float(p1_out["aff_bias"].item()) if "aff_bias" in p1_out else -1.0

    n = logits_p1.shape[0]
    k = logits_p1.shape[1] - 1
    if n == 0:
        empty = logits_p1.clone()
        return dict(logits=empty, pass_logits=[empty], pred=np.empty(0, dtype=int))

    base_kw = dict(
        weight_mode="conf_argmax",
        weight_gamma=1.5,
        w_min=0.05,
        clutter_scale=1.0,
        robust_df=0.0,
    )
    if kf_kwargs:
        base_kw.update(kf_kwargs)
    base_kw.pop("contamination", None)

    cur_logits = logits_p1 - logits_p1.logsumexp(dim=-1, keepdim=True)
    pass_logits = []
    denom = float(max(1, n_passes - 1))

    for pass_idx, contam_p in enumerate(sched):
        probs_np = cur_logits.detach().softmax(dim=-1).cpu().numpy()
        ev = compute_robust_kf_evidence(
            reports, sigmas, probs_np, motion, contamination=contam_p, **base_kw
        )
        cur_logits = phase2_refiner.step(
            h,
            logits_p1,
            prop_attn,
            cur_logits,
            ev,
            pass_ctx=(pass_idx / denom, contam_p),
            aff_emb=aff_emb,
            aff_scale=aff_scale,
            aff_bias=aff_bias,
        )
        pass_logits.append(cur_logits)

    pred = cur_logits.detach().argmax(dim=-1).cpu().numpy()
    pred = np.where(pred == k, -1, pred)
    return dict(logits=cur_logits, pass_logits=pass_logits, pred=pred)


def load_phase2_checkpoint(path, device: str = "cpu"):
    """Load either Phase 2E ClosedLoopKFRefinerV2 or legacy Phase 2 ClosedLoopKFRefiner."""
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = dict(ck["config"])
    arch = cfg.pop("arch", "ClosedLoopKFRefiner")
    if arch == "ClosedLoopKFRefinerV2":
        model = ClosedLoopKFRefinerV2(**cfg).to(device).eval()
    else:
        from phase2_refiner import ClosedLoopKFRefiner

        model = ClosedLoopKFRefiner(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck
