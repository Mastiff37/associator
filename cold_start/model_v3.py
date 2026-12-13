"""Phase 1C/V3b Pure-ML Cold-Start Associator: TraceSlotAssociatorV3 (num_slots=12, 0-6 cars).

Strict Pure-ML Cold-Start Contract:
  - Input is raw packed (t, rows, valid) ONLY.
  - Zero KF, zero R (sigmas), zero MOTION, zero clutter_shift, zero explicit x(t),
    zero sensor IDs, zero oracle seeds, zero hand-coded association heuristics.
  - Strictly invariant to row sign flips (z, J) -> (-z, -J) and multi-row order.
  - Strictly equivariant to report permutations and slot permutations.

Architecture (incorporating lessons from V3a ablation):
  1. Hybrid Global + Local Relational Encoder:
     - Rich 18-channel nonlinear edge MLP (including fine-scale 250*r_ij glint & rate
       channels) evaluated sparsely on |dt| <= window_s (6.0 s) edges.
     - Lightweight learned global bias (on subspace alignment + log1p(|dt|)) across
       ALL pairs so reports at t=5 s and t=45 s communicate directly at every layer
       (preventing long-range fragmentation while keeping BLAS GEMM speed).
  2. Competitive Iterative Slot Attention (num_slots=12) with time-conditioned slot
     readout (q_k + t_norm * q_k_vel) + slot-to-slot self-attention + learned
     slot-equivariant belief propagation (reusable prop_attn for Phase 2).
  3. Balanced Hungarian CE + Soft Dice + anchor-subsampled affinity loss (no early
     all-clutter collapse).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F

from model import RelationalBlock, canonical_geometry


class TraceSlotAssociatorV3(nn.Module):
    """Pure-ML hybrid global+local relational encoder + 12-slot iterative associator."""

    def __init__(
        self,
        state_dim: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 4,
        num_slots: int = 12,
        slot_iters: int = 5,
        prop_heads: int = 6,
        window_s: float = 6.0,
        d_aff: int = 32,
        edge_hidden: int = 20,
        time_basis: int = 1,
        data_init_slots: bool = False,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.num_slots = num_slots
        self.slot_iters = slot_iters
        self.prop_heads = prop_heads
        self.window_s = float(window_s)
        self.d_aff = d_aff
        self.edge_hidden = edge_hidden
        self.time_basis = int(time_basis)
        self.data_init_slots = bool(data_init_slots)

        tri = torch.triu_indices(state_dim, state_dim)
        self.register_buffer("tri_row", tri[0], persistent=False)
        self.register_buffer("tri_col", tri[1], persistent=False)
        n_tri = tri.shape[1]

        unary_dim = state_dim + n_tri + 9
        self.unary_enc = nn.Sequential(
            nn.Linear(unary_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Fine local edge MLP (|dt| <= window_s) + fast analytical global bias (all pairs)
        total_h = n_layers * n_heads + prop_heads
        self.edge_mlp = nn.Sequential(
            nn.Linear(18, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, total_h),
        )
        # Lightweight global bias weights per head over [align, log1p(|dt|)/4, |dt|/50, bias]
        self.global_bias_w = nn.Parameter(torch.zeros(total_h, 4))
        with torch.no_grad():
            # Gentle temporal decay prior outside window (learnable, never a hard cutoff)
            self.global_bias_w[:, 1] = -0.35

        self.blocks = nn.ModuleList(
            [RelationalBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)

        # Learned multi-head propagation attention
        self.prop_d_head = max(8, d_model // prop_heads)
        prop_inner = self.prop_d_head * prop_heads
        self.prop_norm = nn.LayerNorm(d_model)
        self.prop_q = nn.Linear(d_model, prop_inner)
        self.prop_k = nn.Linear(d_model, prop_inner)

        # Shared per-(report, slot) residual refinement MLP (slot-permutation equivariant)
        self.track_prop_mlp = nn.Sequential(
            nn.Linear(2 + 3 * prop_heads, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.track_prop_mlp[-1].weight)
        nn.init.zeros_(self.track_prop_mlp[-1].bias)

        self.clutter_prop_mlp = nn.Sequential(
            nn.Linear(2 + 2 * prop_heads, 36),
            nn.SiLU(),
            nn.Linear(36, 1),
        )
        nn.init.zeros_(self.clutter_prop_mlp[-1].weight)
        nn.init.zeros_(self.clutter_prop_mlp[-1].bias)

        # Auxiliary heads (also drive calibrated soft farthest-embedding slot seeding when data_init_slots=True)
        self.real_aux = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.aff_proj = nn.Linear(d_model, d_aff)
        self.aff_log_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        self.aff_bias = nn.Parameter(torch.tensor(0.0))

        # Iterative competitive slot attention (12 slots)
        self.slot_init = nn.Parameter(torch.randn(num_slots, d_model) * 0.20)
        self.slot_ctx = nn.Linear(d_model, d_model)

        if self.data_init_slots:
            self.seed_score = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.SiLU(),
                nn.Linear(d_model // 2, 1),
            )
            self.seed_log_beta = nn.Parameter(torch.tensor(math.log(2.5)))
            self.seed_log_gamma = nn.Parameter(torch.tensor(math.log(9.0)))
            self.slot_seed_proj = nn.Sequential(
                nn.Linear(2 * d_model + 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )

        self.rep_k = nn.Linear(d_model, d_model)
        self.rep_v = nn.Linear(d_model, d_model)
        self.slot_q = nn.Linear(d_model, d_model)
        # Lightweight time-conditioned slot drift (no explicit x(t), pure latent modulation)
        self.slot_q_time = nn.Linear(d_model, self.time_basis * d_model)
        nn.init.zeros_(self.slot_q_time.weight)
        nn.init.zeros_(self.slot_q_time.bias)

        self.pair_compat = nn.Sequential(
            nn.Linear(d_model + 1, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.clutter_base = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        nn.init.constant_(self.clutter_base[-1].bias, -0.4)

        self.clutter_refine = nn.Sequential(
            nn.Linear(4, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.clutter_refine[-1].weight)
        nn.init.zeros_(self.clutter_refine[-1].bias)

        self.slot_gru = nn.GRUCell(d_model + 3, d_model)
        self.slot_norm1 = nn.LayerNorm(d_model)
        self.slot_self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.slot_norm2 = nn.LayerNorm(d_model)
        self.slot_ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def config(self) -> dict[str, Any]:
        cfg = dict(
            arch="TraceSlotAssociatorV3",
            state_dim=self.state_dim,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            num_slots=self.num_slots,
            slot_iters=self.slot_iters,
            prop_heads=self.prop_heads,
            window_s=self.window_s,
            d_aff=self.d_aff,
            edge_hidden=self.edge_hidden,
        )
        if self.time_basis != 1:
            cfg["time_basis"] = self.time_basis
        if self.data_init_slots:
            cfg["data_init_slots"] = True
        return cfg

    def _build_features(self, raw):
        t, rows, valid = raw
        n = t.shape[0]
        p, proj, j_hat, z_tilde, j_norm, rank = canonical_geometry(rows, valid)

        span = t.amax().clamp_min(1.0)
        t_norm = t / span
        u = 2.0 * t_norm - 1.0
        p_norm = p.norm(dim=-1)
        tri_p = proj[:, self.tri_row, self.tri_col]

        unary = torch.cat(
            (
                p,
                tri_p,
                p_norm[:, None],
                torch.log1p(p_norm)[:, None],
                torch.log1p(j_norm)[:, None],
                rank[:, None] / float(self.state_dim),
                t_norm[:, None],
                torch.sin(math.pi * u)[:, None],
                torch.cos(math.pi * u)[:, None],
                torch.sin(2.0 * math.pi * u)[:, None],
                torch.cos(2.0 * math.pi * u)[:, None],
            ),
            dim=-1,
        )

        # Global cheap matrices for analytical global bias
        adt_full = (t[None, :] - t[:, None]).abs()
        if j_hat is not None:
            align_full = (j_hat @ j_hat.T).square().clamp(0.0, 1.0)
        else:
            p_flat = proj.reshape(n, -1)
            denom = (rank[:, None] * rank[None, :]).sqrt().clamp_min(1e-6)
            align_full = ((p_flat @ p_flat.T) / denom).clamp(0.0, 1.0)

        # Exact sparse local window edges: |t_src - t_dst| <= window_s
        order = torch.argsort(t, stable=True)
        t_sorted = t[order]
        lo = torch.searchsorted(t_sorted, t_sorted - self.window_s, side="left")
        hi = torch.searchsorted(t_sorted, t_sorted + self.window_s, side="right")
        counts = hi - lo
        total_e = int(counts.sum().item())

        dst_sorted = torch.repeat_interleave(
            torch.arange(n, device=t.device, dtype=torch.long), counts
        )
        cum = torch.cumsum(counts, dim=0) - counts
        offsets = torch.arange(total_e, device=t.device, dtype=torch.long) - torch.repeat_interleave(cum, counts)
        src_sorted = torch.repeat_interleave(lo, counts) + offsets

        edge_dst = order[dst_sorted]
        edge_src = order[src_sorted]

        dt = t[edge_src] - t[edge_dst]
        adt = dt.abs()
        dp = (p[edge_src] - p[edge_dst]).norm(dim=-1)
        align = align_full[edge_dst, edge_src]

        if j_hat is not None:
            r_ij = ((j_hat[edge_dst] * p[edge_src]).sum(dim=-1) - z_tilde[edge_dst]).abs()
            r_ji = ((j_hat[edge_src] * p[edge_dst]).sum(dim=-1) - z_tilde[edge_src]).abs()
        else:
            proj_dst_psrc = torch.einsum("eab,eb->ea", proj[edge_dst], p[edge_src])
            r_ij = (proj_dst_psrc - p[edge_dst]).norm(dim=-1)
            proj_src_pdst = torch.einsum("eab,eb->ea", proj[edge_src], p[edge_dst])
            r_ji = (proj_src_pdst - p[edge_src]).norm(dim=-1)

        rate_ij = r_ij / (adt + 0.25)
        rate_ji = r_ji / (adt + 0.25)
        is_self = (edge_src == edge_dst).to(t.dtype)

        edge_feat = torch.stack(
            (
                dt / self.window_s,
                torch.asinh(dt),
                torch.asinh(dt / 3.0),
                adt / self.window_s,
                torch.log1p(adt),
                torch.exp(-adt / 0.5),
                torch.exp(-adt / 1.5),
                torch.exp(-adt / 4.5),
                align,
                torch.log1p(25.0 * (1.0 - align)),
                torch.log1p(25.0 * dp),
                torch.log1p(25.0 * r_ij),
                torch.log1p(250.0 * r_ij),  # fine-scale real (0.004) vs glint (0.018)
                torch.log1p(25.0 * r_ji),
                torch.log1p(250.0 * r_ji),
                torch.log1p(10.0 * rate_ij),
                torch.log1p(100.0 * (0.5 * (rate_ij + rate_ji))),
                is_self,
            ),
            dim=-1,
        )
        return unary, edge_src, edge_dst, edge_feat, adt_full, align_full, t_norm, u

    def forward(self, raw, *, return_aux: bool = False):
        t, rows, valid = raw
        n = t.shape[0]
        if n == 0:
            empty = torch.empty((0, self.num_slots + 1), device=t.device, dtype=t.dtype)
            if return_aux:
                return dict(
                    logits=empty,
                    iter_logits=[empty],
                    h=torch.empty((0, self.d_model), device=t.device, dtype=t.dtype),
                    prop_attn=torch.empty((self.prop_heads, 0, 0), device=t.device, dtype=t.dtype),
                    real_logit=torch.empty((0,), device=t.device, dtype=t.dtype),
                    aff_emb=torch.empty((0, self.d_aff), device=t.device, dtype=t.dtype),
                    aff_scale=self.aff_log_scale.exp(),
                    aff_bias=self.aff_bias,
                    align_full=torch.empty((0, 0), device=t.device, dtype=t.dtype),
                )
            return empty

        unary, edge_src, edge_dst, edge_feat, adt_full, align_full, t_norm, u_time = self._build_features(raw)
        x = self.unary_enc(unary)

        # Global analytical bias [total_h, N, N] + sparse fine-local residual bias on |dt|<=window_s!
        total_h = self.n_layers * self.n_heads + self.prop_heads
        log_adt = torch.log1p(adt_full) / 4.0
        adt_norm = adt_full / 50.0
        w_g = self.global_bias_w  # [total_h, 4]
        global_bias = (
            w_g[:, 0, None, None] * align_full[None]
            + w_g[:, 1, None, None] * log_adt[None]
            + w_g[:, 2, None, None] * adt_norm[None]
            + w_g[:, 3, None, None]
        )  # [total_h, N, N]

        edge_out = self.edge_mlp(edge_feat)  # [E, total_h]
        local_flat = torch.zeros((n * n, total_h), device=t.device, dtype=t.dtype)
        local_flat[edge_dst * n + edge_src] = edge_out
        all_biases = global_bias + local_flat.reshape(n, n, total_h).permute(2, 0, 1)

        enc_biases = all_biases[: self.n_layers * self.n_heads].reshape(
            self.n_layers, self.n_heads, n, n
        )
        prop_bias = all_biases[self.n_layers * self.n_heads :]  # [Hp, N, N]

        for layer_idx, block in enumerate(self.blocks):
            x = block(x, enc_biases[layer_idx])
        h = self.enc_norm(x)

        # Learned multi-head propagation attention (zero self-loop when N > 1)
        hp_in = self.prop_norm(h)
        pq = self.prop_q(hp_in).reshape(n, self.prop_heads, self.prop_d_head).transpose(0, 1)
        pk = self.prop_k(hp_in).reshape(n, self.prop_heads, self.prop_d_head).transpose(0, 1)
        p_logits = torch.matmul(pq, pk.transpose(-2, -1)) * (self.prop_d_head ** -0.5) + prop_bias
        if n > 1:
            eye_mask = torch.eye(n, device=t.device, dtype=torch.bool)[None]
            p_logits = p_logits.masked_fill(eye_mask, -1e4)
        prop_attn = p_logits.softmax(dim=-1)  # [Hp, N, N]

        real_logit = self.real_aux(h).squeeze(-1)
        aff_emb = F.normalize(self.aff_proj(h), dim=-1)
        aff_scale = self.aff_log_scale.exp().clamp(max=30.0)

        rep_k = self.rep_k(h)
        rep_v = self.rep_v(h)
        clutter_base = self.clutter_base(h)

        global_ctx = self.slot_ctx(h.mean(dim=0, keepdim=True))
        k_slots = self.num_slots
        if self.data_init_slots:
            real_prob = torch.sigmoid(real_logit)
            real_lprob = F.logsigmoid(real_logit)
            prio = self.seed_score(h).squeeze(-1)
            beta = self.seed_log_beta.exp().clamp(0.5, 20.0)
            gamma = self.seed_log_gamma.exp().clamp(1.0, 25.0)
            cov = torch.zeros((n,), device=t.device, dtype=t.dtype)
            seed_feats = []
            g_flat = global_ctx[0]
            for _ in range(k_slots):
                sc = beta * real_lprob + prio - gamma * cov
                a_k = sc.softmax(dim=0)
                u_k = F.normalize(a_k @ aff_emb, dim=-1, eps=1e-6)
                seed_h = a_k @ h
                seed_real = (a_k * real_prob).sum().unsqueeze(0)
                seed_nov = (1.0 - (a_k * cov).sum()).unsqueeze(0)
                seed_feats.append(torch.cat((seed_h, g_flat, seed_real, seed_nov), dim=-1))
                p_same = torch.sigmoid(aff_scale * (aff_emb @ u_k) + self.aff_bias)
                cov = torch.maximum(cov, p_same)
            slots = self.slot_seed_proj(torch.stack(seed_feats, dim=0))  # [K, D]
        else:
            slots = self.slot_init + global_ctx  # [K, D]

        if self.time_basis == 1:
            t_basis = None
        elif self.time_basis == 3:
            t_basis = torch.stack(
                (u_time, torch.sin(math.pi * u_time), torch.cos(math.pi * u_time)), dim=-1
            )  # [N, 3]
        else:
            raise ValueError(f"Unsupported time_basis={self.time_basis}")

        iter_logits = []
        prev_probs = None
        scale = self.d_model ** -0.5

        for _ in range(self.slot_iters):
            q = self.slot_q(slots)  # [K, D]
            if self.time_basis == 1:
                qt = self.slot_q_time(slots)  # [K, D]
                q_at_t = q[None, :, :] + u_time[:, None, None] * qt[None, :, :]  # [N, K, D]
            else:
                qt = self.slot_q_time(slots).reshape(k_slots, self.time_basis, self.d_model)
                q_at_t = q[None, :, :] + torch.einsum("nb,kbd->nkd", t_basis, qt)
            hadamard = rep_k[:, None, :] * q_at_t  # [N, K, D]
            dot = hadamard.sum(dim=-1) * scale  # [N, K]
            compat = self.pair_compat(
                torch.cat((hadamard, dot.unsqueeze(-1)), dim=-1)
            ).squeeze(-1)
            track_logits = dot + compat

            top2 = track_logits.topk(min(2, k_slots), dim=-1).values
            best_track = top2[:, 0:1]
            margin = (top2[:, 0:1] - top2[:, 1:2]) if top2.shape[1] > 1 else best_track
            lse_track = track_logits.logsumexp(dim=-1, keepdim=True)
            clutter_feat = torch.cat(
                (clutter_base, best_track - clutter_base, lse_track - clutter_base, margin),
                dim=-1,
            )
            clutter_logit = clutter_base + self.clutter_refine(clutter_feat)

            if prev_probs is not None:
                msg = torch.matmul(prop_attn, prev_probs.unsqueeze(0)).permute(1, 2, 0)
                track_msg = msg[:, :-1, :]
                clutter_msg = msg[:, -1:, :]
                top2_msg = track_msg.topk(2, dim=1)
                best_val = top2_msg.values[:, 0:1, :]
                second_val = top2_msg.values[:, 1:2, :]
                is_top = (
                    torch.arange(k_slots, device=t.device)[None, :, None]
                    == top2_msg.indices[:, 0:1, :]
                )
                other_max_msg = torch.where(is_top, second_val, best_val)

                t_feat = torch.cat(
                    (
                        track_logits.unsqueeze(-1),
                        prev_probs[:, :-1].unsqueeze(-1),
                        track_msg,
                        clutter_msg.expand_as(track_msg),
                        other_max_msg,
                    ),
                    dim=-1,
                )
                track_logits = track_logits + self.track_prop_mlp(t_feat).squeeze(-1)

                c_feat = torch.cat(
                    (
                        clutter_logit,
                        prev_probs[:, -1:],
                        clutter_msg[:, 0, :],
                        best_val[:, 0, :],
                    ),
                    dim=-1,
                )
                clutter_logit = clutter_logit + self.clutter_prop_mlp(c_feat)

            logits = torch.cat((track_logits, clutter_logit), dim=-1)
            iter_logits.append(logits)

            probs = logits.softmax(dim=-1)
            prev_probs = probs
            w = probs[:, :-1]
            mass = w.sum(dim=0)
            denom = mass.clamp_min(1e-4)[:, None]
            pooled = (w.T @ rep_v) / denom
            mean_t = (w.T @ t_norm) / denom.squeeze(-1)
            var_t = ((w.T @ (t_norm * t_norm)) / denom.squeeze(-1) - mean_t * mean_t).clamp_min(0.0)
            slot_stats = torch.stack(
                (torch.log1p(mass) / 5.0, mean_t, var_t.sqrt()), dim=-1
            )
            slots = self.slot_gru(torch.cat((pooled, slot_stats), dim=-1), slots)

            s_norm = self.slot_norm1(slots)[None]
            s_attn, _ = self.slot_self_attn(s_norm, s_norm, s_norm, need_weights=False)
            slots = slots + s_attn[0]
            slots = slots + self.slot_ffn(self.slot_norm2(slots))

        final_logits = iter_logits[-1]
        if not return_aux:
            return final_logits

        return dict(
            logits=final_logits,
            iter_logits=iter_logits,
            h=h,
            prop_attn=prop_attn,
            real_logit=real_logit,
            aff_emb=aff_emb,
            aff_scale=aff_scale,
            aff_bias=self.aff_bias,
            align_full=align_full,
        )

    @torch.inference_mode()
    def predict(self, raw) -> np.ndarray:
        logits = self.forward(raw, return_aux=False)
        if logits.shape[0] == 0:
            return np.empty(0, dtype=int)
        pred = logits.argmax(dim=-1).cpu().numpy()
        return np.where(pred == self.num_slots, -1, pred)


def _balanced_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not mask.any():
        return logits.new_zeros(())
    l = logits[mask]
    y = target[mask]
    pos = y > 0.5
    neg = ~pos
    loss = logits.new_zeros(())
    parts = 0
    if pos.any():
        loss = loss + F.binary_cross_entropy_with_logits(l[pos], y[pos])
        parts += 1
    if neg.any():
        loss = loss + F.binary_cross_entropy_with_logits(l[neg], y[neg])
        parts += 1
    return loss / max(1, parts)


def slot_set_loss_v3(logits: torch.Tensor, src: torch.Tensor, *, clutter_weight: float = 0.30) -> torch.Tensor:
    """Balanced permutation-invariant Hungarian matching NLL + Soft Dice loss."""
    n, kp1 = logits.shape
    k = kp1 - 1
    logp = logits.log_softmax(dim=-1)
    probs = logp.exp()
    cars = torch.unique(src[src >= 0])
    target = torch.full((n,), k, dtype=torch.long, device=logits.device)

    dice_loss = logits.new_zeros(())
    if len(cars) > 0:
        if len(cars) > k:
            raise ValueError(f"Scene has {len(cars)} cars but model has only {k} slots")
        with torch.no_grad():
            costs = []
            for c in cars:
                m = (src == c).to(probs.dtype)
                ce_c = -(logp[src == c, :k].mean(dim=0))
                inter = (probs[:, :k] * m[:, None]).sum(dim=0)
                denom = probs[:, :k].sum(dim=0) + m.sum() + 1e-4
                dice_c = 1.0 - (2.0 * inter / denom)
                costs.append(ce_c + 2.0 * dice_c)
            cost_mat = torch.stack(costs, dim=0).cpu().numpy()
            rows, cols = linear_sum_assignment(cost_mat)
        dice_terms = []
        for r, col in zip(rows, cols):
            c = cars[r]
            m_bool = src == c
            target[m_bool] = int(col)
            m = m_bool.to(probs.dtype)
            p_col = probs[:, int(col)]
            inter = (p_col * m).sum()
            dice_terms.append(1.0 - (2.0 * inter + 1e-4) / (p_col.sum() + m.sum() + 1e-4))
        dice_loss = torch.stack(dice_terms).mean()

    per_item = F.nll_loss(logp, target, reduction="none")
    clutter_mask = target == k
    real_mask = ~clutter_mask
    ce = per_item.mean()
    if clutter_mask.any():
        ce = ce + clutter_weight * per_item[clutter_mask].mean()
    if real_mask.any():
        ce = ce + 0.35 * per_item[real_mask].mean()

    if len(cars) == 0:
        clutter_dice = 1.0 - (2.0 * probs[:, k].sum() + 1e-4) / (probs[:, k].sum() + n + 1e-4)
        dice_loss = clutter_dice

    return ce + 0.80 * dice_loss


def cold_start_loss_v3(
    out: dict[str, Any],
    src: torch.Tensor,
    *,
    max_anchors: int = 256,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Deep-supervised V3 slot loss + anchor-subsampled dense encoder auxiliary losses."""
    iter_logits = out["iter_logits"]
    t_steps = len(iter_logits)
    weights = [0.2 + 0.8 * (i / max(1, t_steps - 1)) for i in range(t_steps)]
    w_sum = sum(weights)
    slot_total = sum(
        (w / w_sum) * slot_set_loss_v3(lg, src) for w, lg in zip(weights, iter_logits)
    )

    is_real = (src >= 0).to(out["real_logit"].dtype)
    real_loss = _balanced_bce(
        out["real_logit"], is_real, torch.ones_like(is_real, dtype=torch.bool)
    )

    n = src.shape[0]
    u = out["aff_emb"]
    if n > max_anchors:
        idx = torch.randperm(n, device=src.device)[:max_anchors]
    else:
        idx = torch.arange(n, device=src.device)

    aff = out["aff_scale"] * (u[idx] @ u.T) + out["aff_bias"]
    align = out["align_full"][idx].detach()

    off_diag = idx[:, None] != torch.arange(n, device=src.device)[None, :]
    src_a = src[idx]
    real_pair = (src_a[:, None] >= 0) & (src[None, :] >= 0) & off_diag
    same_car = ((src_a[:, None] >= 0) & (src_a[:, None] == src[None, :])).to(aff.dtype)
    same_view = align >= 0.90
    cross_view = ~same_view

    aff_within = _balanced_bce(aff, same_car, real_pair & same_view)
    aff_cross = _balanced_bce(aff, same_car, real_pair & cross_view)
    clutter_pair = ((src_a[:, None] < 0) ^ (src[None, :] < 0)) & off_diag
    aff_clutter = _balanced_bce(aff, same_car, clutter_pair)
    aff_loss = 0.35 * aff_within + 0.45 * aff_cross + 0.20 * aff_clutter

    total = slot_total + 0.35 * real_loss + 0.60 * aff_loss
    metrics = dict(
        total=float(total.detach()),
        slot=float(slot_total.detach()),
        real=float(real_loss.detach()),
        aff_within=float(aff_within.detach()),
        aff_cross=float(aff_cross.detach()),
    )
    return total, metrics


def load_phase1_checkpoint(path: str | Path, device: str = "cpu"):
    """Load TraceSlotAssociatorV4, TraceSlotAssociatorV3, or legacy TraceSlotAssociatorV2 checkpoint."""
    ck = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = dict(ck["config"])
    arch = cfg.pop("arch", None)
    if arch == "TraceSlotAssociatorV4":
        from model_v4 import TraceSlotAssociatorV4
        model = TraceSlotAssociatorV4(**cfg).to(device).eval()
    elif arch == "TraceSlotAssociatorV3" or "window_s" in cfg:
        cfg.pop("num_time_anchors", None)
        model = TraceSlotAssociatorV3(**cfg).to(device).eval()
    else:
        from model_v2 import TraceSlotAssociatorV2
        model = TraceSlotAssociatorV2(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck
