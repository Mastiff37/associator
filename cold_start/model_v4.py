"""Phase 1E Pure-ML Cold-Start Associator: TraceSlotAssociatorV4 (num_slots=12, 0-6 cars).

Strict Pure-ML Cold-Start Contract:
  - Input is raw packed (t, rows, valid) ONLY.
  - Zero KF, zero R (sigmas), zero explicit x(t), zero sensor IDs, zero oracle
    seeds, zero hand-coded association heuristics.
  - Strictly invariant to row sign flips (z, J) -> (-z, -J) and multi-row order.
  - Strictly equivariant to report permutations (including equal-time ties).

Key Innovations over V3:
  1. Sign-flip-invariant 4D Relative Geometric Edge Features + Edge-Value Message Passing:
     - Computes exact sign-flip-invariant 4D displacement (p_src - p_dst), orthogonal
       hyperplane residual delta_ij = P_dst p_src - p_dst, and smooth signed velocities
       (vel_dp, vel_delta_ij) on |dt| <= window_s, plus fine-scale asinh(25*p) unary
       resolution inside the t < 15s near-origin spawn knot.
     - Injects learned edge-value embeddings directly into attention message aggregation
       (local-biased heads in early layers + global heads across all 50s).
  2. Detached Density-Peak Affinity Slot Seeding (Zero Dead Slots):
     - Seeds K=12 competitive slots from uncovered density modes of learned (real_logit,
       aff_emb) with detached seeding masks so encoder gradients never destabilize, while
       sharing all slot parameters across all 12 slots (mathematically zero dead slots).
  3. Crossing-Knot Local Affinity + Same-Car Propagation Supervision:
     - Adds local-window affinity BCE (|dt| <= 10s) and direct same-car prop_attn
       supervision so propagation graphs avoid leaking beliefs across crossing tracks.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from model import canonical_geometry
from model_v3 import _balanced_bce, slot_set_loss_v3


def _canonical_geometry_safe(rows: torch.Tensor, valid: torch.Tensor):
    """Wrap canonical_geometry with float64 multi-row solve to avoid float32 rank-deficient drift."""
    if rows.shape[1] == 1:
        return canonical_geometry(rows, valid)
    with torch.no_grad():
        rows64 = rows.double()
        valid_f = valid.double()
        d = rows64.shape[-1] - 1
        z = rows64[..., 0] * valid_f
        j = rows64[..., 1:] * valid_f[..., None]
        jtj = torch.einsum("nri,nrj->nij", j, j)
        jtz = torch.einsum("nri,nr->ni", j, z)
        eye = torch.eye(d, device=rows.device, dtype=torch.float64)[None]
        reg = jtj + 1e-5 * eye
        p = torch.linalg.solve(reg, jtz.unsqueeze(-1)).squeeze(-1)
        proj = torch.linalg.solve(reg, jtj)
        proj = 0.5 * (proj + proj.transpose(-1, -2))
        j_norm = j.norm(dim=-1).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
        rank = proj.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp(min=1e-4, max=float(d))
    dt = rows.dtype
    return p.to(dt), proj.to(dt), None, None, j_norm.to(dt), rank.to(dt)


class EdgeRelationalBlock(nn.Module):
    """Pre-LN multi-head self-attention with pairwise bias + sparse edge-value injection."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ev: int,
        n_edge_heads: int = 2,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ev = d_ev
        self.n_edge_heads = min(n_edge_heads, n_heads)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.edge_out = nn.Linear(self.n_edge_heads * d_ev, d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_src: torch.Tensor,
        ev_shared: torch.Tensor,
    ) -> torch.Tensor:
        n = x.shape[0]
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(n, 3, self.n_heads, self.d_head)
        q = qkv[:, 0].transpose(0, 1)  # [H, N, Dh]
        k = qkv[:, 1].transpose(0, 1)
        v = qkv[:, 2].transpose(0, 1)

        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5) + attn_bias
        attn = logits.softmax(dim=-1)
        msg = torch.matmul(attn, v).transpose(0, 1).reshape(n, self.d_model)

        if edge_dst.numel() > 0:
            w_e = attn[: self.n_edge_heads, edge_dst, edge_src]  # [He, E]
            ev_weighted = (
                w_e.transpose(0, 1).unsqueeze(-1) * ev_shared
            ).reshape(edge_dst.shape[0], self.n_edge_heads * self.d_ev)
            msg_e = torch.zeros(
                (n, self.n_edge_heads * self.d_ev), device=x.device, dtype=x.dtype
            )
            msg_e.index_add_(0, edge_dst, ev_weighted)
            msg = msg + self.edge_out(msg_e)

        x = x + self.out(msg)
        x = x + self.ffn(self.norm2(x))
        return x


class TraceSlotAssociatorV4(nn.Module):
    """Pure-ML 4D-edge relational encoder + density-peak seeded 12-slot associator."""

    def __init__(
        self,
        state_dim: int = 4,
        d_model: int = 80,
        n_heads: int = 4,
        n_layers: int = 5,
        num_slots: int = 12,
        slot_iters: int = 5,
        prop_heads: int = 6,
        window_s: float = 4.5,
        d_aff: int = 32,
        edge_hidden: int = 32,
        d_ev: int = 24,
        n_edge_heads: int = 2,
        time_basis: int = 3,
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
        self.d_ev = d_ev
        self.n_edge_heads = min(n_edge_heads, n_heads)
        self.time_basis = int(time_basis)

        tri = torch.triu_indices(state_dim, state_dim)
        self.register_buffer("tri_row", tri[0], persistent=False)
        self.register_buffer("tri_col", tri[1], persistent=False)
        n_tri = tri.shape[1]

        # Unary: p (4), asinh(25*p) (4), triu(P) (10), norms/rank/t (5), 3 Fourier pairs (6) = 29
        unary_dim = 2 * state_dim + n_tri + 11
        self.unary_enc = nn.Sequential(
            nn.Linear(unary_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Edge: 20 scalar geometric/time channels + 5 * state_dim (20) signed 4D vectors = 40
        edge_dim = 20 + 5 * state_dim
        total_h = n_layers * n_heads + prop_heads
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, total_h),
        )
        self.edge_val_mlp = nn.Sequential(
            nn.Linear(edge_dim, max(edge_hidden, self.n_edge_heads * d_ev)),
            nn.SiLU(),
            nn.Linear(max(edge_hidden, self.n_edge_heads * d_ev), self.n_edge_heads * d_ev),
        )

        # Lightweight global bias weights per head over [align, log1p(|dt|)/4, |dt|/50, bias]
        self.global_bias_w = nn.Parameter(torch.zeros(total_h, 4))
        with torch.no_grad():
            # Early layers: Heads 0..1 strongly local-curve biased, Heads 2..3 global
            for l_idx in range(n_layers):
                for h_idx in range(n_heads):
                    idx_h = l_idx * n_heads + h_idx
                    if l_idx < 2 and h_idx < self.n_edge_heads:
                        self.global_bias_w[idx_h, 1] = -2.4
                        self.global_bias_w[idx_h, 2] = -3.0
                    elif h_idx < self.n_edge_heads:
                        self.global_bias_w[idx_h, 1] = -1.1
                        self.global_bias_w[idx_h, 2] = -0.8
                    else:
                        self.global_bias_w[idx_h, 1] = -0.35
            # Propagation heads: half local-curve biased, half multi-scale global
            p_start = n_layers * n_heads
            for p_idx in range(prop_heads):
                if p_idx < prop_heads // 2:
                    self.global_bias_w[p_start + p_idx, 1] = -2.0
                    self.global_bias_w[p_start + p_idx, 2] = -2.5
                else:
                    self.global_bias_w[p_start + p_idx, 1] = -0.45

        self.blocks = nn.ModuleList(
            [
                EdgeRelationalBlock(d_model, n_heads, d_ev, self.n_edge_heads)
                for _ in range(n_layers)
            ]
        )
        self.enc_norm = nn.LayerNorm(d_model)

        # Learned multi-head propagation attention
        self.prop_d_head = max(8, d_model // prop_heads)
        prop_inner = self.prop_d_head * prop_heads
        self.prop_norm = nn.LayerNorm(d_model)
        self.prop_q = nn.Linear(d_model, prop_inner)
        self.prop_k = nn.Linear(d_model, prop_inner)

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

        # Auxiliary heads (drive detached density-peak slot seeding)
        self.real_aux = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.aff_proj = nn.Linear(d_model, d_aff)
        self.aff_log_scale = nn.Parameter(torch.tensor(math.log(6.0)))
        self.aff_bias = nn.Parameter(torch.tensor(-1.0))

        # Shared data-driven slot seed projector (ZERO dead per-slot params!)
        self.slot_ctx = nn.Linear(d_model, d_model)
        self.slot_seed_proj = nn.Sequential(
            nn.Linear(2 * d_model + 5, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        self.rep_k = nn.Linear(d_model, d_model)
        self.rep_v = nn.Linear(d_model, d_model)
        self.slot_q = nn.Linear(d_model, d_model)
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
        return dict(
            arch="TraceSlotAssociatorV4",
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
            d_ev=self.d_ev,
            n_edge_heads=self.n_edge_heads,
            time_basis=self.time_basis,
        )

    def _build_features(self, raw):
        t, rows, valid = raw
        n = t.shape[0]
        p, proj, j_hat, z_tilde, j_norm, rank = _canonical_geometry_safe(rows, valid)

        t_rel = t - t.amin()
        span = t_rel.amax().clamp_min(1.0)
        t_norm = t_rel / span
        u = 2.0 * t_norm - 1.0
        p_norm = p.norm(dim=-1)
        tri_p = proj[:, self.tri_row, self.tri_col]

        unary = torch.cat(
            (
                p,
                torch.asinh(25.0 * p),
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
                torch.sin(4.0 * math.pi * u)[:, None],
                torch.cos(4.0 * math.pi * u)[:, None],
            ),
            dim=-1,
        )

        adt_full = (t[None, :] - t[:, None]).abs()
        if j_hat is not None:
            align_full = (j_hat @ j_hat.T).square().clamp(0.0, 1.0)
        else:
            p_flat = proj.reshape(n, -1)
            denom = (rank[:, None] * rank[None, :]).sqrt().clamp_min(1e-6)
            align_full = ((p_flat @ p_flat.T) / denom).clamp(0.0, 1.0)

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
        offsets = torch.arange(total_e, device=t.device, dtype=torch.long) - torch.repeat_interleave(
            cum, counts
        )
        src_sorted = torch.repeat_interleave(lo, counts) + offsets

        edge_dst = order[dst_sorted]
        edge_src = order[src_sorted]

        dt = t[edge_src] - t[edge_dst]
        adt = dt.abs()
        dp_vec = p[edge_src] - p[edge_dst]
        dp = dp_vec.norm(dim=-1)
        align = align_full[edge_dst, edge_src]

        if j_hat is not None:
            signed_r_ij = (j_hat[edge_dst] * p[edge_src]).sum(dim=-1) - z_tilde[edge_dst]
            signed_r_ji = (j_hat[edge_src] * p[edge_dst]).sum(dim=-1) - z_tilde[edge_src]
            delta_ij = signed_r_ij[:, None] * j_hat[edge_dst]
            delta_ji = signed_r_ji[:, None] * j_hat[edge_src]
            r_ij = signed_r_ij.abs()
            r_ji = signed_r_ji.abs()
        else:
            delta_ij = torch.einsum("eab,eb->ea", proj[edge_dst], p[edge_src]) - p[edge_dst]
            delta_ji = torch.einsum("eab,eb->ea", proj[edge_src], p[edge_dst]) - p[edge_src]
            r_ij = delta_ij.norm(dim=-1)
            r_ji = delta_ji.norm(dim=-1)

        inv_dt = dt / (dt * dt + 0.25)
        vel_dp = dp_vec * inv_dt[:, None]
        vel_delta_ij = delta_ij * inv_dt[:, None]

        rate_ij = r_ij / (adt + 0.25)
        rate_ji = r_ji / (adt + 0.25)
        is_self = (edge_src == edge_dst).to(t.dtype)

        pn_dst = p_norm[edge_dst] + 0.02
        pn_src = p_norm[edge_src] + 0.02
        radial_dp = (dp_vec * p[edge_dst]).sum(dim=-1) / pn_dst
        cos_p = (p[edge_src] * p[edge_dst]).sum(dim=-1) / (pn_src * pn_dst)

        edge_scalars = torch.stack(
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
                torch.log1p(250.0 * r_ij),
                torch.log1p(25.0 * r_ji),
                torch.log1p(250.0 * r_ji),
                torch.log1p(10.0 * rate_ij),
                torch.log1p(100.0 * (0.5 * (rate_ij + rate_ji))),
                torch.asinh(25.0 * radial_dp),
                cos_p,
                is_self,
            ),
            dim=-1,
        )
        edge_feat = torch.cat(
            (
                edge_scalars,
                torch.asinh(25.0 * dp_vec),
                torch.asinh(25.0 * delta_ij),
                torch.asinh(25.0 * delta_ji),
                torch.asinh(10.0 * vel_dp),
                torch.asinh(10.0 * vel_delta_ij),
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
                    adt_full=torch.empty((0, 0), device=t.device, dtype=t.dtype),
                )
            return empty

        unary, edge_src, edge_dst, edge_feat, adt_full, align_full, t_norm, u_time = (
            self._build_features(raw)
        )
        x = self.unary_enc(unary)

        total_h = self.n_layers * self.n_heads + self.prop_heads
        log_adt = torch.log1p(adt_full) / 4.0
        adt_norm = adt_full / 50.0
        w_g = self.global_bias_w
        global_bias = (
            w_g[:, 0, None, None] * align_full[None]
            + w_g[:, 1, None, None] * log_adt[None]
            + w_g[:, 2, None, None] * adt_norm[None]
            + w_g[:, 3, None, None]
        )

        edge_out = self.edge_mlp(edge_feat)
        local_flat = torch.zeros((n * n, total_h), device=t.device, dtype=t.dtype)
        local_flat[edge_dst * n + edge_src] = edge_out
        all_biases = global_bias + local_flat.reshape(n, n, total_h).permute(2, 0, 1)

        enc_biases = all_biases[: self.n_layers * self.n_heads].reshape(
            self.n_layers, self.n_heads, n, n
        )
        prop_bias = all_biases[self.n_layers * self.n_heads :]

        ev_shared = self.edge_val_mlp(edge_feat).reshape(
            edge_feat.shape[0], self.n_edge_heads, self.d_ev
        )

        for layer_idx, block in enumerate(self.blocks):
            x = block(x, enc_biases[layer_idx], edge_dst, edge_src, ev_shared)
        h = self.enc_norm(x)

        hp_in = self.prop_norm(h)
        pq = self.prop_q(hp_in).reshape(n, self.prop_heads, self.prop_d_head).transpose(0, 1)
        pk = self.prop_k(hp_in).reshape(n, self.prop_heads, self.prop_d_head).transpose(0, 1)
        p_logits = (
            torch.matmul(pq, pk.transpose(-2, -1)) * (self.prop_d_head ** -0.5) + prop_bias
        )
        if n > 1:
            eye_mask = torch.eye(n, device=t.device, dtype=torch.bool)[None]
            p_logits = p_logits.masked_fill(eye_mask, -1e4)
        prop_attn = p_logits.softmax(dim=-1)

        real_logit = self.real_aux(h).squeeze(-1)
        aff_emb = F.normalize(self.aff_proj(h), dim=-1)
        aff_scale = self.aff_log_scale.exp().clamp(max=30.0)

        rep_k = self.rep_k(h)
        rep_v = self.rep_v(h)
        clutter_base = self.clutter_base(h)
        global_ctx = self.slot_ctx(h.mean(dim=0, keepdim=True))

        # Detached density-peak affinity slot seeding (zero gradient corruption to encoder)
        k_slots = self.num_slots
        with torch.no_grad():
            real_p_d = torch.sigmoid(real_logit)
            u_d = aff_emb
            aff_mat = torch.sigmoid(aff_scale * (u_d @ u_d.T) + self.aff_bias)
            w_real = aff_mat * real_p_d[None, :]
            density = real_p_d * torch.log1p(w_real.sum(dim=-1))

            cov = torch.zeros((n,), device=t.device, dtype=t.dtype)
            seed_weights = []
            seed_scalars = []
            for _ in range(k_slots):
                uncov = 1.0 - cov
                sc_k = density * uncov.square() + 0.05 * real_p_d * uncov
                sc_scale = sc_k.amax().clamp_min(0.1)
                a_k = (20.0 * sc_k / sc_scale).softmax(dim=0)
                u_k = F.normalize(a_k @ u_d, dim=-1, eps=1e-6)
                p_same_k = torch.sigmoid(aff_scale * (u_d @ u_k) + self.aff_bias)
                m_k = real_p_d * uncov * p_same_k
                m_sum = m_k.sum()
                denom_m = m_sum.clamp_min(1e-4)
                w_norm = m_k / denom_m
                s_real = (m_k * real_p_d).sum() / denom_m
                s_nov = (m_k * uncov).sum() / denom_m
                s_mass = torch.log1p(m_sum) / 5.0
                s_tm = (w_norm * t_norm).sum()
                s_ts = (w_norm * (t_norm - s_tm).square()).sum().clamp_min(0.0).sqrt()
                seed_weights.append(w_norm)
                seed_scalars.append(torch.stack((s_real, s_nov, s_mass, s_tm, s_ts)))
                cov = torch.maximum(cov, p_same_k)

            W_seed = torch.stack(seed_weights, dim=0)  # [K, N]
            S_seed = torch.stack(seed_scalars, dim=0)  # [K, 5]

        seed_h = W_seed @ h  # [K, D] (clean convex combination)
        seed_in = torch.cat(
            (seed_h, global_ctx.expand(k_slots, -1), S_seed), dim=-1
        )  # [K, 2D + 5]
        slots = self.slot_seed_proj(seed_in)

        if self.time_basis == 1:
            t_basis = None
        elif self.time_basis == 3:
            t_basis = torch.stack(
                (u_time, torch.sin(math.pi * u_time), torch.cos(math.pi * u_time)), dim=-1
            )
        else:
            raise ValueError(f"Unsupported time_basis={self.time_basis}")

        iter_logits = []
        prev_probs = None
        scale = self.d_model ** -0.5

        for _ in range(self.slot_iters):
            q = self.slot_q(slots)
            if self.time_basis == 1:
                qt = self.slot_q_time(slots)
                q_at_t = q[None, :, :] + u_time[:, None, None] * qt[None, :, :]
            else:
                qt = self.slot_q_time(slots).reshape(k_slots, self.time_basis, self.d_model)
                q_at_t = q[None, :, :] + torch.einsum("nb,kbd->nkd", t_basis, qt)
            hadamard = rep_k[:, None, :] * q_at_t
            dot = hadamard.sum(dim=-1) * scale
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
            var_t = (
                (w.T @ (t_norm * t_norm)) / denom.squeeze(-1) - mean_t * mean_t
            ).clamp_min(0.0)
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
            adt_full=adt_full,
        )

    @torch.inference_mode()
    def predict(self, raw) -> np.ndarray:
        logits = self.forward(raw, return_aux=False)
        if logits.shape[0] == 0:
            return np.empty(0, dtype=int)
        pred = logits.argmax(dim=-1).cpu().numpy()
        return np.where(pred == self.num_slots, -1, pred)


def cold_start_loss_v4(
    out: dict[str, Any],
    src: torch.Tensor,
    *,
    max_anchors: int = 256,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Deep-supervised V4 slot loss + local-crossing affinity + same-car propagation loss."""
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
    adt = out["adt_full"][idx].detach()

    off_diag = idx[:, None] != torch.arange(n, device=src.device)[None, :]
    src_a = src[idx]
    real_pair = (src_a[:, None] >= 0) & (src[None, :] >= 0) & off_diag
    same_car = ((src_a[:, None] >= 0) & (src_a[:, None] == src[None, :])).to(aff.dtype)
    same_view = align >= 0.90
    cross_view = ~same_view
    local_win = adt <= 10.0

    aff_within = _balanced_bce(aff, same_car, real_pair & same_view)
    aff_cross = _balanced_bce(aff, same_car, real_pair & cross_view)
    aff_local = _balanced_bce(aff, same_car, real_pair & local_win)
    clutter_pair = ((src_a[:, None] < 0) ^ (src[None, :] < 0)) & off_diag
    aff_clutter = _balanced_bce(aff, same_car, clutter_pair)
    aff_loss = 0.25 * aff_within + 0.35 * aff_cross + 0.25 * aff_local + 0.15 * aff_clutter

    # Direct same-car propagation graph supervision on real reports with >= 1 sibling
    prop_loss = aff_loss.new_zeros(())
    if n > 1 and (src >= 0).any():
        prop_a = out["prop_attn"]  # [H, N, N]
        prop_mean = prop_a.mean(dim=0)  # [N, N]
        real_all = (src >= 0)[:, None] & (src >= 0)[None, :]
        same_all = (src[:, None] == src[None, :]) & real_all
        same_all.fill_diagonal_(False)
        has_sib = same_all.any(dim=-1)
        if has_sib.any():
            same_f = same_all[has_sib].to(prop_mean.dtype)
            p_same = (prop_mean[has_sib] * same_f).sum(dim=-1)
            p_same_h = (prop_a[:, has_sib] * same_f[None]).sum(dim=-1)
            prop_loss = 0.5 * (-torch.log(p_same.clamp_min(1e-4))).mean() + 0.5 * (
                -torch.log(p_same_h.clamp_min(1e-4))
            ).mean()

    total = slot_total + 1.00 * real_loss + 1.10 * aff_loss + 0.50 * prop_loss
    metrics = dict(
        total=float(total.detach()),
        slot=float(slot_total.detach()),
        real=float(real_loss.detach()),
        aff_within=float(aff_within.detach()),
        aff_cross=float(aff_cross.detach()),
        aff_local=float(aff_local.detach()),
        prop=float(prop_loss.detach()),
    )
    return total, metrics
