"""Phase 1B pure-ML cold-start associator: TraceSlotAssociatorV2.

Upgrades over Phase 1 (model.py):
- Adds purely learned, slot-permutation-equivariant report-to-report soft-assignment
  propagation M_{i,k}^{(h)} = sum_{j!=i} alpha_{ij}^{(h)} P_{j,k}^{(s-1)} between
  slot attention iterations (Mask2Former / Graph Attention style).
- Zero heuristics, zero hardcoded thresholds, zero exclusion loss terms, zero
  explicit x(t), zero KF, zero R, zero MOTION, zero sensor IDs.
- Strictly invariant to row sign flips (z, J) -> (-z, -J) and strictly equivariant
  to report permutations.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from model import RelationalBlock, canonical_geometry, cold_start_loss


class TraceSlotAssociatorV2(nn.Module):
    """Relational report encoder + iterative slot attention with learned label propagation."""

    def __init__(
        self,
        state_dim: int = 4,
        d_model: int = 72,
        n_heads: int = 4,
        n_layers: int = 5,
        num_slots: int = 8,
        slot_iters: int = 5,
        prop_heads: int = 6,
        d_aff: int = 32,
        edge_hidden: int = 20,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.num_slots = num_slots
        self.slot_iters = slot_iters
        self.prop_heads = prop_heads
        self.d_aff = d_aff
        self.edge_hidden = edge_hidden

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

        # Shared pairwise edge MLP feeds both encoder layers and learned propagation heads.
        edge_dim = 15
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, n_layers * n_heads + prop_heads),
        )

        self.blocks = nn.ModuleList(
            [RelationalBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)

        # Learned report-to-report attention heads for slot-equivariant propagation.
        assert d_model % prop_heads == 0
        self.prop_d_head = d_model // prop_heads
        self.prop_norm = nn.LayerNorm(d_model)
        self.prop_q = nn.Linear(d_model, d_model)
        self.prop_k = nn.Linear(d_model, d_model)

        # Shared per-(report, track-slot) residual refinement MLP (slot-permutation equivariant).
        # Inputs per (i, k): [raw_logit, prev_prob, own_slot_msg(H), clutter_msg(H), other_max_msg(H)]
        self.track_prop_mlp = nn.Sequential(
            nn.Linear(2 + 3 * prop_heads, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.track_prop_mlp[-1].weight)
        nn.init.zeros_(self.track_prop_mlp[-1].bias)

        # Clutter channel residual refinement MLP.
        # Inputs per i: [raw_clutter, prev_clutter_prob, clutter_msg(H), max_track_msg(H)]
        self.clutter_prop_mlp = nn.Sequential(
            nn.Linear(2 + 2 * prop_heads, 36),
            nn.SiLU(),
            nn.Linear(36, 1),
        )
        nn.init.zeros_(self.clutter_prop_mlp[-1].weight)
        nn.init.zeros_(self.clutter_prop_mlp[-1].bias)

        # Auxiliary training heads on contextual report embeddings.
        self.real_aux = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.aff_proj = nn.Linear(d_model, d_aff)
        self.aff_log_scale = nn.Parameter(torch.tensor(math.log(4.0)))
        self.aff_bias = nn.Parameter(torch.tensor(0.0))

        # Iterative competitive slot attention (cold start from learned queries).
        self.slot_init = nn.Parameter(torch.randn(num_slots, d_model) * 0.15)
        self.slot_ctx = nn.Linear(d_model, d_model)

        self.rep_k = nn.Linear(d_model, d_model)
        self.rep_v = nn.Linear(d_model, d_model)
        self.slot_q = nn.Linear(d_model, d_model)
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

    def config(self) -> dict:
        return dict(
            state_dim=self.state_dim,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            num_slots=self.num_slots,
            slot_iters=self.slot_iters,
            prop_heads=self.prop_heads,
            d_aff=self.d_aff,
            edge_hidden=self.edge_hidden,
        )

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

        dt = t[None, :] - t[:, None]
        adt = dt.abs()
        if j_hat is not None:
            align = (j_hat @ j_hat.T).square().clamp(0.0, 1.0)
            r_ij = (j_hat @ p.T - z_tilde[:, None]).abs()
        else:
            p_flat = proj.reshape(n, -1)
            denom = (rank[:, None] * rank[None, :]).sqrt().clamp_min(1e-6)
            align = ((p_flat @ p_flat.T) / denom).clamp(0.0, 1.0)
            proj_pj = torch.einsum("nab,mb->nma", proj, p)
            r_ij = (proj_pj - p[:, None, :]).norm(dim=-1)
        r_ji = r_ij.T
        dp = torch.cdist(p, p)
        rate = r_ij / (adt + 0.25)
        eye = torch.eye(n, device=t.device, dtype=t.dtype)

        edge = torch.stack(
            (
                dt / 50.0,
                torch.asinh(dt),
                torch.asinh(dt / 5.0),
                adt / 50.0,
                torch.log1p(adt),
                torch.exp(-adt / 0.75),
                torch.exp(-adt / 3.0),
                torch.exp(-adt / 12.0),
                align,
                torch.log1p(25.0 * (1.0 - align)),
                torch.log1p(25.0 * dp),
                torch.log1p(25.0 * r_ij),
                torch.log1p(25.0 * r_ji),
                torch.log1p(10.0 * rate),
                eye,
            ),
            dim=-1,
        )
        return unary, edge, align, t_norm

    def forward(self, raw, *, return_aux: bool = False):
        t, rows, valid = raw
        n = t.shape[0]
        if n == 0:
            empty = torch.empty((0, self.num_slots + 1), device=t.device, dtype=t.dtype)
            if return_aux:
                return dict(
                    logits=empty,
                    iter_logits=[empty],
                    real_logit=torch.empty((0,), device=t.device, dtype=t.dtype),
                    aff_logits=torch.empty((0, 0), device=t.device, dtype=t.dtype),
                    align=torch.empty((0, 0), device=t.device, dtype=t.dtype),
                )
            return empty

        unary, edge, align, t_norm = self._build_features(raw)
        x = self.unary_enc(unary)
        all_biases = self.edge_mlp(edge).permute(2, 0, 1)  # [L*H + Hp, N, N]
        enc_biases = all_biases[: self.n_layers * self.n_heads].reshape(
            self.n_layers, self.n_heads, n, n
        )
        prop_bias = all_biases[self.n_layers * self.n_heads :]  # [Hp, N, N]

        for layer_idx, block in enumerate(self.blocks):
            x = block(x, enc_biases[layer_idx])
        h = self.enc_norm(x)

        # Learned multi-head propagation attention (zero self-loop when N > 1).
        hp_in = self.prop_norm(h)
        pq = self.prop_q(hp_in).reshape(n, self.prop_heads, self.prop_d_head).transpose(0, 1)
        pk = self.prop_k(hp_in).reshape(n, self.prop_heads, self.prop_d_head).transpose(0, 1)
        p_logits = torch.matmul(pq, pk.transpose(-2, -1)) * (self.prop_d_head ** -0.5) + prop_bias
        if n > 1:
            eye_mask = torch.eye(n, device=t.device, dtype=torch.bool)[None]
            p_logits = p_logits.masked_fill(eye_mask, -1e4)
        prop_attn = p_logits.softmax(dim=-1)  # [Hp, N, N]

        rep_k = self.rep_k(h)
        rep_v = self.rep_v(h)
        clutter_base = self.clutter_base(h)

        global_ctx = self.slot_ctx(h.mean(dim=0, keepdim=True))
        slots = self.slot_init + global_ctx

        iter_logits = []
        prev_probs = None
        scale = self.d_model ** -0.5

        for step_idx in range(self.slot_iters):
            q = self.slot_q(slots)
            dot = (rep_k @ q.T) * scale
            hadamard = rep_k[:, None, :] * q[None, :, :]
            compat = self.pair_compat(
                torch.cat((hadamard, dot.unsqueeze(-1)), dim=-1)
            ).squeeze(-1)
            track_logits = dot + compat

            top2 = track_logits.topk(min(2, self.num_slots), dim=-1).values
            best_track = top2[:, 0:1]
            margin = (top2[:, 0:1] - top2[:, 1:2]) if top2.shape[1] > 1 else best_track
            lse_track = track_logits.logsumexp(dim=-1, keepdim=True)
            clutter_feat = torch.cat(
                (clutter_base, best_track - clutter_base, lse_track - clutter_base, margin),
                dim=-1,
            )
            clutter_logit = clutter_base + self.clutter_refine(clutter_feat)

            # Pure-ML learned slot-equivariant propagation from previous iteration's soft partition.
            if prev_probs is not None:
                # msg: [N, K+1, Hp]
                msg = torch.einsum("hij,jk->ikh", prop_attn, prev_probs)
                track_msg = msg[:, :-1, :]  # [N, K, Hp]
                clutter_msg = msg[:, -1:, :]  # [N, 1, Hp]
                # For each slot k, summarize the strongest competing OTHER track slot's neighbor message.
                # Done cleanly without breaking slot permutation symmetry.
                top2_msg = track_msg.topk(2, dim=1)  # values/indices [N, 2, Hp]
                best_val = top2_msg.values[:, 0:1, :]
                second_val = top2_msg.values[:, 1:2, :]
                is_top = (
                    torch.arange(self.num_slots, device=t.device)[None, :, None]
                    == top2_msg.indices[:, 0:1, :]
                )
                other_max_msg = torch.where(is_top, second_val, best_val)  # [N, K, Hp]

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

        real_logit = self.real_aux(h).squeeze(-1)
        u = F.normalize(self.aff_proj(h), dim=-1)
        aff_logits = self.aff_log_scale.exp().clamp(max=30.0) * (u @ u.T) + self.aff_bias
        return dict(
            logits=final_logits,
            iter_logits=iter_logits,
            real_logit=real_logit,
            aff_logits=aff_logits,
            align=align,
        )

    @torch.inference_mode()
    def predict(self, raw) -> np.ndarray:
        logits = self.forward(raw, return_aux=False)
        if logits.shape[0] == 0:
            return np.empty(0, dtype=int)
        pred = logits.argmax(dim=-1).cpu().numpy()
        return np.where(pred == self.num_slots, -1, pred)
