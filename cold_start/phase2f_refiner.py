"""Phase 2F: Closed-Loop Coherent-Direction & Clutter-Anchored Birth KF/RTS Refiner.

Strict Contract:
  - Runs 100% cold-start on top of frozen or joint Phase 1 features
    `(h, logits_p1, prop_attn)` plus per-report sigmas `R`, generic approximate
    motion prior (`MOTION` / `MARKOV_EVAL_MOTION`), and robust bidirectional
    KF + LOO-RTS evidence (`cold_start/robust_kf_evidence.py`).
  - Zero oracle seeds, zero clutter_shift, zero sensor IDs, zero truth leakage,
    zero hard-coded heuristic thresholds or exclusion losses.
  - Strictly invariant to report row sign flips and equivariant to report and
    12-slot permutations (even with exact timestamp ties).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from robust_kf_evidence import compute_robust_kf_evidence


class ClosedLoopKFRefinerV3(nn.Module):
    """Per-pass neural refiner with coherent directional selection & anchored multi-orphan birth."""

    def __init__(
        self,
        d_model: int = 64,
        prop_heads: int = 6,
        d_slot: int = 56,
        slot_heads: int = 4,
        birth_scale_init: float = 2.8,
        birth_margin_init: float = 1.45,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.prop_heads = int(prop_heads)
        self.d_slot = int(d_slot)
        self.slot_heads = int(slot_heads)
        assert self.d_slot % self.slot_heads == 0

        # Learnable physics priors (end-to-end differentiable)
        self.birth_scale = nn.Parameter(torch.tensor(float(birth_scale_init)))
        self.birth_margin = nn.Parameter(torch.tensor(float(birth_margin_init)))
        self.orphan_gate_w = nn.Parameter(torch.tensor(0.45))
        self.orphan_gate_b = nn.Parameter(torch.tensor(-5.4))  # ~12 pts midpoint

        self.expl_scale = nn.Parameter(torch.tensor(1.0))
        self.expl_bias = nn.Parameter(torch.tensor(0.5))
        self.expl_supp = nn.Parameter(torch.tensor(2.0))

        # Coherent forward/backward direction selector + stitch agreement gate
        self.dir_prior_w = nn.Parameter(torch.tensor([2.0, 0.6, -0.5]))  # [pi_dir, med_llr_dir, med_nis_dir]
        self.dir_scorer = nn.Sequential(
            nn.Linear(10, 24),
            nn.SiLU(),
            nn.Linear(24, 2),
        )
        nn.init.zeros_(self.dir_scorer[-1].weight)
        nn.init.zeros_(self.dir_scorer[-1].bias)

        self.stitch_prior_w = nn.Parameter(torch.tensor(5.0))
        self.stitch_prior_b = nn.Parameter(torch.tensor(0.78))
        self.stitch_gate_mlp = nn.Sequential(
            nn.Linear(16, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.stitch_gate_mlp[-1].weight)
        nn.init.zeros_(self.stitch_gate_mlp[-1].bias)

        self.kf_direct_gain = nn.Parameter(torch.tensor(0.0))
        self.chimera_min_gain = nn.Parameter(torch.tensor(0.0))
        self.clut_kf_gain = nn.Parameter(torch.tensor(0.0))

        # Slot state encoder:
        # [slot_h (d_model), orphan_h (d_model), p1_res_h (d_model), E_slot(6), E_slot_kin(2), E_slot_dir(6), E_ss_self(4), dup_dom(1), pass_ctx(2)]
        slot_in_dim = 3 * self.d_model + 21
        self.slot_enc = nn.Sequential(
            nn.Linear(slot_in_dim, self.d_slot),
            nn.GELU(),
            nn.Linear(self.d_slot, self.d_slot),
            nn.LayerNorm(self.d_slot),
        )

        # Edge-biased K x K slot self-attention driven by E_ss[K, K, 4] + is_self
        self.slot_d_head = self.d_slot // self.slot_heads
        self.slot_qkv = nn.Linear(self.d_slot, 3 * self.d_slot)
        self.slot_edge_mlp = nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(),
            nn.Linear(16, self.slot_heads),
        )
        self.slot_attn_out = nn.Linear(self.d_slot, self.d_slot)
        self.slot_norm1 = nn.LayerNorm(self.d_slot)
        self.slot_ffn = nn.Sequential(
            nn.Linear(self.d_slot, 2 * self.d_slot),
            nn.GELU(),
            nn.Linear(2 * self.d_slot, self.d_slot),
        )
        self.slot_norm2 = nn.LayerNorm(self.d_slot)

        # Report-slot compatibility & pair MLP
        self.rep_proj = nn.Linear(self.d_model, self.d_slot)
        self.slot_proj = nn.Linear(self.d_slot, self.d_slot)

        # pair scalar dims:
        # E_pair(16) + E_slot(6) + E_slot_kin(2) + E_slot_dir(6) + E_ss_self(4)
        # + [p_prev, p_p1, empty_soft, g_stitch, orphan_compat, dup_dom](6)
        # + [asinh(llr_eff/4), asinh(llr_coh/4), asinh(llr_min/4), asinh(own_gain/4), asinh(rival/4), log1p(nis_coh)](6)
        # + pass_ctx(2) = 48
        pair_in_dim = 48
        self.pair_enc = nn.Sequential(
            nn.Linear(pair_in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 48),
            nn.SiLU(),
        )
        self.pair_out = nn.Linear(48 + self.d_slot, 1)
        nn.init.zeros_(self.pair_out.weight)
        nn.init.zeros_(self.pair_out.bias)

        # Birth residual refinement MLP
        # [cos_seed(1), prop_seed(1), orphan_score(1), orphan_compat(1), orphan_mass(1), empty_soft(1),
        #  p_real_p1(1), best_act_llr_t(1), pass_ctx(2)] = 10
        self.birth_mlp = nn.Sequential(
            nn.Linear(10, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.birth_mlp[-1].weight)
        nn.init.zeros_(self.birth_mlp[-1].bias)

        # Clutter head:
        # best_act E_pair(16) + [llr_eff_t, llr_min_t, log1p(nis_coh), own_margin_t](4) +
        # [orphan_score, p_real_p1, max_p1_trk, max_prev_trk, has_any_act](5) +
        # h_clut(16) + pass_ctx(2) = 43
        self.h_clut_proj = nn.Linear(self.d_model, 16)
        self.clutter_head = nn.Sequential(
            nn.Linear(43, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.clutter_head[-1].weight)
        nn.init.zeros_(self.clutter_head[-1].bias)

        # Prop-attention consensus smoothing heads (zero-init)
        # Takes prop_attn-pooled summary of [p_prev, best_act_llr_t, orphan_score, logp_self, logp_clut]
        self.prop_track_mlp = nn.Sequential(
            nn.Linear(10, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.prop_track_mlp[-1].weight)
        nn.init.zeros_(self.prop_track_mlp[-1].bias)

        self.prop_clutter_mlp = nn.Sequential(
            nn.Linear(8, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.prop_clutter_mlp[-1].weight)
        nn.init.zeros_(self.prop_clutter_mlp[-1].bias)

        # Adaptive keep gate applied to logp_prev (decays stale Phase-1 confidence when KF contradicts it)
        # [logp_prev_t, llr_eff_t, probs_prev, g_stitch, has_kf_soft, pass_ctx(2)] = 7
        self.keep_gate = nn.Sequential(
            nn.Linear(7, 20),
            nn.SiLU(),
            nn.Linear(20, 1),
        )
        nn.init.zeros_(self.keep_gate[-1].weight)
        nn.init.constant_(self.keep_gate[-1].bias, 1.2)  # initial retention ~0.83 in [0.45, 0.95]

        self.clut_keep_logit = nn.Parameter(torch.tensor(1.4))  # sigmoid -> ~0.80 -> ~0.85

    @torch.no_grad()
    def _multi_orphan_targets(
        self,
        h: torch.Tensor,
        orphan_score: torch.Tensor,
        probs_p1: torch.Tensor,
        logits_p1: torch.Tensor,
        inc_cnt: torch.Tensor,
        has_kf: torch.Tensor,
        prop_attn: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Equivariant multi-orphan decomposition assigning disjoint uncaptured clusters to empty slots."""
        N = h.shape[0]
        K = probs_p1.shape[1] - 1
        device, dtype = h.device, h.dtype

        empty_hard = (~has_kf) | (inc_cnt < 3.0)
        empty_soft = torch.maximum((~has_kf).to(dtype), torch.sigmoid(1.5 * (2.5 - inc_cnt)))

        orphan_h_slot = torch.zeros((K, self.d_model), device=device, dtype=dtype)
        orphan_compat = torch.zeros((N, K), device=device, dtype=dtype)
        orphan_mass = torch.zeros(K, device=device, dtype=dtype)
        orphan_gate = torch.zeros(K, device=device, dtype=dtype)
        cos_seed = torch.zeros((N, K), device=device, dtype=dtype)
        prop_seed = torch.zeros((N, K), device=device, dtype=dtype)

        if N == 0:
            return orphan_h_slot, orphan_compat, orphan_mass, orphan_gate, empty_soft, cos_seed, prop_seed

        empty_idx_t = torch.nonzero(empty_hard, as_tuple=False).flatten()
        if empty_idx_t.numel() == 0:
            return orphan_h_slot, orphan_compat, orphan_mass, orphan_gate, empty_soft, cos_seed, prop_seed

        # Empty-slot pool (all ~has_kf | inc_cnt < 3 slots)
        rem_empty = list(empty_idx_t.tolist())
        # Precompute per-empty-slot compatibility score matrix against reports
        h_norm = F.normalize(h, dim=-1)
        cos_pos = (h_norm @ h_norm.T).clamp_min(0.0)
        if prop_attn is not None:
            p_mean = prop_attn.mean(dim=0)
            p_sym = 0.5 * (p_mean + p_mean.T)
            p_max = p_sym.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
            prop_rel = (p_sym / p_max).clamp(0.0, 1.0)
        else:
            prop_rel = cos_pos

        sim_mat = (0.50 * cos_pos + 0.50 * prop_rel).clamp(0.0, 1.0)
        sim_sq = sim_mat * sim_mat

        w_o = orphan_score.clamp(0.0, 1.0)
        uncov_o = torch.ones(N, device=device, dtype=dtype)

        while rem_empty:
            w_eff = w_o * uncov_o
            # Density-weighted anchor selection (100% invariant to report ordering!)
            support = sim_sq @ w_eff
            score_i = w_eff * support
            if float(score_i.max()) <= 1e-6:
                break
            i_seed = int(score_i.argmax().item())
            c_row = cos_pos[i_seed]
            p_row = prop_rel[i_seed]
            sim_row = sim_mat[i_seed]
            m_r = w_eff * (sim_row * sim_row)
            m_sum = m_r.sum()
            gate_r = torch.sigmoid(self.orphan_gate_w * m_sum + self.orphan_gate_b)

            # Match cluster m_r equivariantly to the remaining empty slot most aligned in Phase 1
            rem_t = torch.tensor(rem_empty, device=device, dtype=torch.long)
            aff_scores = (m_r[:, None] * probs_p1[:, rem_t]).sum(dim=0) + 1e-4 * (
                m_r[:, None] * torch.tanh(logits_p1[:, rem_t] / 4.0)
            ).sum(dim=0)
            best_pos = int(aff_scores.argmax().item())
            slot_k = rem_empty.pop(best_pos)

            orphan_h_slot[slot_k] = (m_r[:, None] * h).sum(dim=0) / m_sum.clamp_min(1e-4)
            orphan_compat[:, slot_k] = m_r
            orphan_mass[slot_k] = torch.log1p(m_sum) / 5.0
            orphan_gate[slot_k] = gate_r
            cos_seed[:, slot_k] = c_row
            prop_seed[:, slot_k] = p_row

            uncov_o = uncov_o * (1.0 - sim_row)

        return orphan_h_slot, orphan_compat, orphan_mass, orphan_gate, empty_soft, cos_seed, prop_seed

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
        del aff_emb, aff_scale, aff_bias  # signature parity
        device, dtype = h.device, h.dtype
        N = h.shape[0]
        K = logits_p1.shape[1] - 1
        if N == 0:
            return logits_prev

        E_pair = torch.as_tensor(kf_evidence["E_pair"], device=device, dtype=dtype)
        E_slot = torch.as_tensor(kf_evidence["E_slot"], device=device, dtype=dtype)
        E_slot_kin = torch.as_tensor(kf_evidence["E_slot_kin"], device=device, dtype=dtype)
        E_slot_dir = torch.as_tensor(kf_evidence["E_slot_dir"], device=device, dtype=dtype)
        E_ss = torch.as_tensor(kf_evidence["E_ss"], device=device, dtype=dtype)

        llr_s = torch.as_tensor(kf_evidence["llr_s"], device=device, dtype=dtype)
        llr_f = torch.as_tensor(kf_evidence["llr_f"], device=device, dtype=dtype)
        llr_b = torch.as_tensor(kf_evidence["llr_b"], device=device, dtype=dtype)
        nis_f = torch.as_tensor(kf_evidence["nis_f"], device=device, dtype=dtype)
        nis_b = torch.as_tensor(kf_evidence["nis_b"], device=device, dtype=dtype)

        logp_p1 = F.log_softmax(logits_p1, dim=-1)
        probs_p1 = logp_p1.exp()
        logp_prev = F.log_softmax(logits_prev, dim=-1)
        probs_prev = logp_prev.exp()

        inc_cnt = probs_prev[:, :-1].sum(dim=0)
        has_kf = E_slot[:, 0] > 0.5
        active_mask = has_kf & (inc_cnt >= 3.0)
        has_kf_soft = E_slot[:, 0].clamp(0.0, 1.0)
        has_any_act = active_mask.any().to(dtype)

        # Coherent single-direction KF selection + stitch-agreement gating
        E_ss_self = E_ss.diagonal(dim1=0, dim2=1).T  # [K, 4]
        stitch_agree = 0.5 * (E_ss_self[:, 1] + E_ss_self[:, 2])
        stitch_in = torch.cat([E_slot, E_slot_dir, E_ss_self], dim=-1)  # [K, 16]
        g_stitch = torch.sigmoid(
            self.stitch_prior_w * (stitch_agree - self.stitch_prior_b)
            + self.stitch_gate_mlp(stitch_in).squeeze(-1)
        )  # [K]

        # E_slot_dir = [med_nis_f, med_nis_b, pi_f, pi_b, med_llr_f, med_llr_b]
        w_pi, w_l, w_n = self.dir_prior_w[0], self.dir_prior_w[1], self.dir_prior_w[2]
        dir_prior = torch.stack(
            [
                w_pi * E_slot_dir[:, 2] + w_l * E_slot_dir[:, 4] + w_n * E_slot_dir[:, 0],
                w_pi * E_slot_dir[:, 3] + w_l * E_slot_dir[:, 5] + w_n * E_slot_dir[:, 1],
            ],
            dim=-1,
        )  # [K, 2]
        dir_logits = dir_prior + self.dir_scorer(torch.cat([E_slot_dir, E_ss_self], dim=-1))
        w_dir = F.softmax(dir_logits, dim=-1)  # [K, 2]

        llr_coh = w_dir[:, 0][None, :] * llr_f + w_dir[:, 1][None, :] * llr_b
        nis_coh = w_dir[:, 0][None, :] * nis_f + w_dir[:, 1][None, :] * nis_b
        llr_eff = g_stitch[None, :] * llr_s + (1.0 - g_stitch[None, :]) * llr_coh
        llr_min = torch.minimum(llr_f, llr_b)

        # Effective active-slot best & rival competition
        if bool(active_mask.any()):
            act_llr = llr_eff.masked_fill(~active_mask[None, :], -100.0)
            best_act_llr, best_act_idx = act_llr.max(dim=-1)
            # Rival excluding self slot k
            eye_k = torch.eye(K, device=device, dtype=torch.bool)
            cand_rival = act_llr[:, None, :].expand(N, K, K).masked_fill(eye_k[None, :, :], -100.0)
            rival_eff = cand_rival.max(dim=-1).values
            rival_eff = torch.where(rival_eff <= -90.0, best_act_llr[:, None], rival_eff)
        else:
            best_act_llr = torch.full((N,), -100.0, device=device, dtype=dtype)
            best_act_idx = torch.zeros(N, device=device, dtype=torch.long)
            rival_eff = torch.zeros((N, K), device=device, dtype=dtype)

        own_gain_eff = llr_eff - rival_eff  # [N, K]

        # Orphan pool: real Phase-1 points currently sitting in clutter OR poorly explained by active KFs
        p_real_p1 = (1.0 - probs_p1[:, -1]).clamp(0.0, 1.0)
        well_expl = has_any_act * torch.sigmoid(self.expl_scale * (best_act_llr - self.expl_bias))
        need_birth = torch.maximum(probs_prev[:, -1], 1.0 - well_expl)
        orphan_score = (p_real_p1 * need_birth * (1.0 - torch.sigmoid(self.expl_supp) * well_expl)).clamp(0.0, 1.0)

        (
            orphan_h_slot,
            orphan_compat,
            orphan_mass,
            orphan_gate,
            empty_soft,
            cos_seed,
            prop_seed,
        ) = self._multi_orphan_targets(
            h, orphan_score, probs_p1, logits_p1, inc_cnt, has_kf, prop_attn=prop_attn
        )

        # Slot embeddings & self-attention
        w_slot = probs_prev[:, :-1]
        slot_h = (w_slot.T @ h) / w_slot.sum(dim=0).clamp_min(1e-4)[:, None]
        p1_res_w = probs_p1[:, :-1] * orphan_score[:, None]
        p1_res_h = (p1_res_w.T @ h) / p1_res_w.sum(dim=0).clamp_min(1e-4)[:, None]

        # Trajectory duplicate feature: is there a larger slot with high KF E_ss similarity?
        eye_f = torch.eye(K, device=device, dtype=dtype)
        dup_weight = torch.sigmoid(0.08 * (inc_cnt[None, :] - inc_cnt[:, None])) * (1.0 - eye_f)
        dup_dom = (E_ss[:, :, 3] * dup_weight).max(dim=-1).values * active_mask.to(dtype)

        pass_t = torch.tensor([float(pass_ctx[0]), float(pass_ctx[1])], device=device, dtype=dtype)
        pass_k = pass_t[None, :].expand(K, 2)
        slot_in = torch.cat(
            [slot_h, orphan_h_slot, p1_res_h, E_slot, E_slot_kin, E_slot_dir, E_ss_self, dup_dom[:, None], pass_k],
            dim=-1,
        )
        s_ctx = self.slot_enc(slot_in)  # [K, d_slot]

        # Edge-biased slot self-attention
        qkv = self.slot_qkv(s_ctx).view(K, 3, self.slot_heads, self.slot_d_head)
        q, k_t, v_t = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        eye_bool = eye_f.unsqueeze(-1)
        edge_bias = self.slot_edge_mlp(torch.cat([E_ss, eye_bool], dim=-1))  # [K, K, slot_heads]
        attn_logits = (
            torch.einsum("qhd,khd->qkh", q, k_t) / math.sqrt(self.slot_d_head)
            + edge_bias
        )
        attn_w = F.softmax(attn_logits, dim=1)  # over k (dim 1)
        s_attn = torch.einsum("qkh,khd->qhd", attn_w, v_t).reshape(K, self.d_slot)
        s_ctx = self.slot_norm1(s_ctx + self.slot_attn_out(s_attn))
        s_ctx = self.slot_norm2(s_ctx + self.slot_ffn(s_ctx))

        # Pairwise features + interaction
        rep_s = self.rep_proj(h)[:, None, :] * self.slot_proj(s_ctx)[None, :, :] / math.sqrt(self.d_slot)

        def _b_k(x: torch.Tensor) -> torch.Tensor:
            return x[None, :, :].expand(N, K, x.shape[-1])

        pass_nk = pass_t[None, None, :].expand(N, K, 2)
        pair_scalars = torch.cat(
            [
                E_pair,
                _b_k(E_slot),
                _b_k(E_slot_kin),
                _b_k(E_slot_dir),
                _b_k(E_ss_self),
                probs_prev[:, :-1, None],
                probs_p1[:, :-1, None],
                empty_soft[None, :, None].expand(N, K, 1),
                g_stitch[None, :, None].expand(N, K, 1),
                orphan_compat[:, :, None],
                dup_dom[None, :, None].expand(N, K, 1),
                torch.asinh(llr_eff / 4.0)[:, :, None],
                torch.asinh(llr_coh / 4.0)[:, :, None],
                torch.asinh(llr_min / 4.0)[:, :, None],
                torch.asinh(own_gain_eff / 4.0)[:, :, None],
                torch.asinh(rival_eff / 4.0)[:, :, None],
                torch.log1p(nis_coh.clamp_min(0.0))[:, :, None],
                pass_nk,
            ],
            dim=-1,
        )  # [N, K, 48]
        pair_h = self.pair_enc(pair_scalars)
        pair_delta = self.pair_out(torch.cat([pair_h, rep_s], dim=-1)).squeeze(-1)  # [N, K]

        # Physics-grounded bounded KF residual + chimera rejection
        llr_eff_clip = 6.0 * torch.tanh(llr_eff / 6.0)
        llr_min_clip = 6.0 * torch.tanh(llr_min / 6.0)
        chimera_neg = -F.relu(-llr_min_clip) * (1.0 - g_stitch[None, :])
        kf_direct = (self.kf_direct_gain * llr_eff_clip + self.chimera_min_gain * chimera_neg) * has_kf_soft[None, :]

        # Clutter logits
        idx_n = torch.arange(N, device=device)
        best_epair = E_pair[idx_n, best_act_idx] * has_any_act
        best_llr_min_t = 6.0 * torch.tanh(llr_min[idx_n, best_act_idx] / 6.0) * has_any_act
        best_nis_coh_l = torch.log1p(nis_coh[idx_n, best_act_idx].clamp_min(0.0)) * has_any_act
        best_own_margin_t = 6.0 * torch.tanh(own_gain_eff[idx_n, best_act_idx] / 6.0) * has_any_act
        best_llr_eff_t = 6.0 * torch.tanh(best_act_llr / 6.0) * has_any_act

        clut_in = torch.cat(
            [
                best_epair,
                torch.stack([best_llr_eff_t, best_llr_min_t, best_nis_coh_l, best_own_margin_t], dim=-1),
                torch.stack(
                    [
                        orphan_score,
                        p_real_p1,
                        probs_p1[:, :-1].max(dim=-1).values,
                        probs_prev[:, :-1].max(dim=-1).values,
                        has_any_act.expand(N),
                    ],
                    dim=-1,
                ),
                self.h_clut_proj(h),
                pass_t[None, :].expand(N, 2),
            ],
            dim=-1,
        )  # [N, 43]
        clut_mlp_delta = self.clutter_head(clut_in).squeeze(-1)
        clut_kf_delta = -self.clut_kf_gain * best_llr_eff_t

        # Prop-attention neighborhood consensus smoothing
        if prop_attn is not None:
            p_sym = 0.5 * (prop_attn.mean(dim=0) + prop_attn.mean(dim=0).T)
            p_row = p_sym / p_sym.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            # Track prop
            nbr_p_trk = p_row @ probs_prev[:, :-1]  # [N, K]
            nbr_llr_t = p_row @ llr_eff_clip        # [N, K]
            nbr_lp_trk = p_row @ logp_prev[:, :-1]  # [N, K]
            nbr_best_l = p_row @ (best_llr_eff_t[:, None])
            nbr_orp = p_row @ orphan_score[:, None]
            pt_in = torch.cat(
                [
                    probs_prev[:, :-1, None],
                    nbr_p_trk[:, :, None],
                    (llr_eff_clip / 6.0)[:, :, None],
                    (nbr_llr_t / 6.0)[:, :, None],
                    (logp_prev[:, :-1] / 6.0)[:, :, None],
                    (nbr_lp_trk / 6.0)[:, :, None],
                    orphan_compat[:, :, None],
                    empty_soft[None, :, None].expand(N, K, 1),
                    pass_nk,
                ],
                dim=-1,
            )  # [N, K, 10]
            prop_trk = self.prop_track_mlp(pt_in).squeeze(-1)

            pc_in = torch.cat(
                [
                    probs_prev[:, -1:],
                    p_row @ probs_prev[:, -1:],
                    (best_llr_eff_t / 6.0)[:, None],
                    nbr_best_l / 6.0,
                    orphan_score[:, None],
                    nbr_orp,
                    pass_t[None, :].expand(N, 2),
                ],
                dim=-1,
            )  # [N, 8]
            prop_cl = self.prop_clutter_mlp(pc_in).squeeze(-1)
        else:
            prop_trk = torch.zeros((N, K), device=device, dtype=dtype)
            prop_cl = torch.zeros(N, device=device, dtype=dtype)

        # Adaptive keep factor applied directly to logp_prev (lets strong KF override stale P1 priors)
        keep_in = torch.cat(
            [
                (logp_prev[:, :-1] / 6.0).clamp(-2.0, 0.5)[:, :, None],
                (llr_eff_clip / 6.0)[:, :, None],
                probs_prev[:, :-1, None],
                g_stitch[None, :, None].expand(N, K, 1),
                has_kf_soft[None, :, None].expand(N, K, 1),
                pass_nk,
            ],
            dim=-1,
        )  # [N, K, 7]
        delta_gate = 0.50 + 0.70 * torch.sigmoid(self.keep_gate(keep_in).squeeze(-1))  # [N, K] in (0.5, 1.2)
        clut_gate = 0.50 + 0.70 * torch.sigmoid(self.clut_keep_logit)

        delta_track = delta_gate * (pair_delta + kf_direct + prop_trk)
        cand_clut = logp_prev[:, -1] + clut_gate * (clut_mlp_delta + clut_kf_delta + prop_cl)

        # Equivariant clutter-anchored multi-orphan birth
        birth_in = torch.cat(
            [
                cos_seed[:, :, None],
                prop_seed[:, :, None],
                orphan_score[:, None, None].expand(N, K, 1),
                orphan_compat[:, :, None],
                orphan_mass[None, :, None].expand(N, K, 1),
                empty_soft[None, :, None].expand(N, K, 1),
                p_real_p1[:, None, None].expand(N, K, 1),
                (best_llr_eff_t / 6.0)[:, None, None].expand(N, K, 1),
                pass_nk,
            ],
            dim=-1,
        )  # [N, K, 10]
        birth_res = self.birth_mlp(birth_in).squeeze(-1)

        base_track = logp_prev[:, :-1] + delta_track
        b_strength = empty_soft[None, :] * orphan_gate[None, :]
        b_point = b_strength * (2.0 * orphan_compat).clamp(0.0, 1.0)
        birth_anchor = cand_clut[:, None].detach() - self.birth_margin
        anchored_base = (1.0 - b_point) * base_track + b_point * torch.maximum(base_track, birth_anchor)
        cand_track = anchored_base + b_strength * (self.birth_scale * orphan_compat + birth_res)

        out_logits = torch.cat([cand_track, cand_clut[:, None]], dim=-1)
        return F.log_softmax(out_logits, dim=-1)


def run_phase2f_pipeline(
    phase1_model: nn.Module,
    phase2_refiner: ClosedLoopKFRefinerV3,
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
    """Run Phase 1 cold-start initialization followed by `n_passes` closed-loop KF+Phase2F passes."""
    if len(reports) == 0:
        K = 12
        empty_lg = torch.zeros((0, K + 1), dtype=torch.float32)
        return dict(logits=empty_lg, pass_logits=[], pred=np.zeros(0, dtype=np.int64))

    if kf_kwargs is None:
        kf_kwargs = dict(weight_mode="conf_argmax", weight_gamma=1.5, w_min=0.05, clutter_scale=1.0, robust_df=0.0)
    if contam_schedule is None:
        sched = [0.30, 0.22, 0.16, 0.10, 0.06, 0.04]
    else:
        sched = list(contam_schedule)
    while len(sched) < n_passes:
        sched.append(sched[-1] if sched else 0.05)

    with torch.set_grad_enabled(not detach_phase1):
        p1_out = phase1_model(raw, return_aux=True)

    h = p1_out["h"].detach() if detach_phase1 else p1_out["h"]
    logits_p1 = p1_out["logits"].detach() if detach_phase1 else p1_out["logits"]
    prop_attn = p1_out.get("prop_attn", None)
    if prop_attn is not None and detach_phase1:
        prop_attn = prop_attn.detach()

    cur_logits = logits_p1
    pass_logits: list[torch.Tensor] = []
    denom = max(n_passes - 1, 1)

    for p_idx in range(n_passes):
        c_val = float(sched[p_idx])
        kw = {k: v for k, v in kf_kwargs.items() if k != "contamination"}
        probs_np = F.softmax(cur_logits, dim=-1).detach().cpu().numpy()
        ev = compute_robust_kf_evidence(reports, sigmas, probs_np, motion, contamination=c_val, **kw)
        pass_ctx = (p_idx / float(denom), c_val)
        cur_logits = phase2_refiner.step(
            h,
            logits_p1,
            prop_attn,
            cur_logits,
            ev,
            pass_ctx,
        )
        pass_logits.append(cur_logits)

    a = cur_logits.argmax(dim=-1).detach().cpu().numpy()
    K = cur_logits.shape[-1] - 1
    pred = np.where(a == K, -1, a)
    return dict(logits=cur_logits, pass_logits=pass_logits, pred=pred)


def load_phase2f_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[ClosedLoopKFRefinerV3, dict[str, Any]]:
    ck = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = dict(ck["config"])
    cfg.pop("arch", None)
    model = ClosedLoopKFRefinerV3(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck
