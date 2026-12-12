"""Cold-start whole-batch vehicle measurement association without explicit x(t), KF, or R.

Takes only raw packed reports (t, z, J, valid) with zero initial memberships,
zero sensor IDs, zero measurement noise R, and zero motion/clutter priors.

Architecture:
1. Canonical sign- & row-order-invariant single-report hyperplane representation
   (minimum-norm point p = J^+ z and orthogonal subspace projector P = J^+ J).
2. Multi-layer pairwise-biased Relational Report Encoder so heads specialize in:
   - within-view / similar-J smooth traces, slopes, curvature ("corners"), and scatter;
   - cross-view temporal event ("corner") alignment and geometric consistency;
   - multi-second visibility gap bridging.
3. Iterative Competitive Slot Attention (K anonymous track slots + clutter) with
   slot-to-slot self-attention and deep supervision (Hungarian CE + Soft Dice).
4. Training-only dense auxiliary heads (real-vs-clutter + within-view & cross-view
   pairwise same-car affinity) to accelerate representation learning.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
import torch.nn.functional as F


def canonical_geometry(rows: torch.Tensor, valid: torch.Tensor):
    """Map ragged [N, M, 1+D] (z, J) rows to sign- and row-order-invariant (p, P, norms).

    For a linear constraint J x = z (D=4):
      - p = J^+ z  in R^D      (unique minimum-norm point on the affine subspace)
      - P = J^+ J  in R^{D,D}  (symmetric orthogonal projector onto row(J))
    Both p and P are strictly invariant to permuting rows and flipping (z, J) -> (-z, -J).
    """
    n, m, width = rows.shape
    d = width - 1
    z = rows[..., 0] * valid.to(rows.dtype)
    j = rows[..., 1:] * valid[..., None].to(rows.dtype)
    if m == 1:
        j0 = j[:, 0, :]  # [N, D]
        z0 = z[:, 0]  # [N]
        j_norm2 = (j0 * j0).sum(dim=-1).clamp_min(1e-8)
        j_norm = j_norm2.sqrt()
        j_hat = j0 / j_norm[:, None]
        z_tilde = z0 / j_norm
        p = z_tilde[:, None] * j_hat  # [N, D]
        proj = j_hat[:, :, None] * j_hat[:, None, :]  # [N, D, D]
        rank = valid[:, 0].to(rows.dtype)
        return p, proj, j_hat, z_tilde, j_norm, rank

    # General ragged multi-row path via damped normal equations in R^D.
    jtj = torch.einsum("nri,nrj->nij", j, j)
    jtz = torch.einsum("nri,nr->ni", j, z)
    eye = torch.eye(d, device=rows.device, dtype=rows.dtype)[None]
    reg = jtj + 1e-5 * eye
    p = torch.linalg.solve(reg, jtz.unsqueeze(-1)).squeeze(-1)
    proj = torch.linalg.solve(reg, jtj)
    proj = 0.5 * (proj + proj.transpose(-1, -2))
    j_norm = j.norm(dim=-1).sum(dim=-1) / valid.sum(dim=-1).clamp_min(1).to(rows.dtype)
    rank = proj.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp(min=1e-4, max=float(d))
    return p, proj, None, None, j_norm, rank


class RelationalBlock(nn.Module):
    """Pre-LN multi-head self-attention with continuous pairwise geometric/time bias."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        # x: [N, D], attn_bias: [H, N, N]
        n = x.shape[0]
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(n, 3, self.n_heads, self.d_head)
        q = qkv[:, 0].transpose(0, 1)  # [H, N, Dh]
        k = qkv[:, 1].transpose(0, 1)
        v = qkv[:, 2].transpose(0, 1)
        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5) + attn_bias
        attn = logits.softmax(dim=-1)
        if self.dropout > 0.0 and self.training:
            attn = F.dropout(attn, p=self.dropout)
        msg = torch.matmul(attn, v).transpose(0, 1).reshape(n, self.d_model)
        x = x + self.out(msg)
        x = x + self.ffn(self.norm2(x))
        return x


class TraceSlotAssociator(nn.Module):
    """Cold-start relational set encoder + iterative competitive slot attention."""

    def __init__(
        self,
        state_dim: int = 4,
        d_model: int = 80,
        n_heads: int = 4,
        n_layers: int = 4,
        num_slots: int = 8,
        slot_iters: int = 5,
        d_aff: int = 32,
        edge_hidden: int = 16,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.num_slots = num_slots
        self.slot_iters = slot_iters
        self.d_aff = d_aff

        # Upper-triangular indices for symmetric projector P (10 entries for D=4).
        tri = torch.triu_indices(state_dim, state_dim)
        self.register_buffer("tri_row", tri[0], persistent=False)
        self.register_buffer("tri_col", tri[1], persistent=False)
        n_tri = tri.shape[1]

        # Unary input: p (D), triu(P) (n_tri), ||p||, log1p(||p||), log1p(||J||),
        # rank, t_norm, sin/cos time features (4).
        unary_dim = state_dim + n_tri + 9
        self.unary_enc = nn.Sequential(
            nn.Linear(unary_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

        # Pairwise edge MLP (computed once per scene, projected to all layers*heads).
        edge_dim = 15
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, n_layers * n_heads),
        )

        self.blocks = nn.ModuleList(
            [RelationalBlock(d_model, n_heads) for _ in range(n_layers)]
        )
        self.enc_norm = nn.LayerNorm(d_model)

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
            d_aff=self.d_aff,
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

        # Pairwise features [N, N, 15]
        dt = t[None, :] - t[:, None]  # signed: t_j - t_i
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
        # Project pairwise edges once into [L, H, N, N].
        biases = self.edge_mlp(edge).permute(2, 0, 1).reshape(
            self.n_layers, self.n_heads, n, n
        )
        for layer_idx, block in enumerate(self.blocks):
            x = block(x, biases[layer_idx])
        h = self.enc_norm(x)

        # Precompute report keys, values, and base clutter score.
        rep_k = self.rep_k(h)  # [N, D]
        rep_v = self.rep_v(h)  # [N, D]
        clutter_base = self.clutter_base(h)  # [N, 1]

        # Initialize slots deterministically conditioned on scene global context.
        global_ctx = self.slot_ctx(h.mean(dim=0, keepdim=True))  # [1, D]
        slots = self.slot_init + global_ctx  # [K, D]

        iter_logits = []
        scale = self.d_model ** -0.5
        for _ in range(self.slot_iters):
            q = self.slot_q(slots)  # [K, D]
            dot = (rep_k @ q.T) * scale  # [N, K]
            hadamard = rep_k[:, None, :] * q[None, :, :]  # [N, K, D]
            compat = self.pair_compat(
                torch.cat((hadamard, dot.unsqueeze(-1)), dim=-1)
            ).squeeze(-1)
            track_logits = dot + compat  # [N, K]

            top2 = track_logits.topk(min(2, self.num_slots), dim=-1).values
            best_track = top2[:, 0:1]
            margin = (top2[:, 0:1] - top2[:, 1:2]) if top2.shape[1] > 1 else best_track
            lse_track = track_logits.logsumexp(dim=-1, keepdim=True)
            clutter_feat = torch.cat(
                (
                    clutter_base,
                    best_track - clutter_base,
                    lse_track - clutter_base,
                    margin,
                ),
                dim=-1,
            )
            clutter_logit = clutter_base + self.clutter_refine(clutter_feat)
            logits = torch.cat((track_logits, clutter_logit), dim=-1)  # [N, K+1]
            iter_logits.append(logits)

            # Competitive slot update (clutter competes in softmax so it doesn't pollute slots).
            probs = logits.softmax(dim=-1)
            w = probs[:, :-1]  # [N, K]
            mass = w.sum(dim=0)  # [K]
            denom = mass.clamp_min(1e-4)[:, None]
            pooled = (w.T @ rep_v) / denom  # [K, D]
            mean_t = (w.T @ t_norm) / denom.squeeze(-1)
            var_t = ((w.T @ (t_norm * t_norm)) / denom.squeeze(-1) - mean_t * mean_t).clamp_min(0.0)
            slot_stats = torch.stack(
                (torch.log1p(mass) / 5.0, mean_t, var_t.sqrt()), dim=-1
            )
            slots = self.slot_gru(torch.cat((pooled, slot_stats), dim=-1), slots)

            # Slot-to-slot self-attention for cross-slot repulsion/deduplication.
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
        """Pure inference entry point: returns int array with -1 for clutter, >=0 for tracks."""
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


def slot_set_loss(logits: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Permutation-invariant Hungarian matching NLL + Soft Dice loss.

    src: integer tensor [N] with -1 for clutter and 0..C-1 for true cars.
    """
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
        # Build matching cost using CE + soft Dice so small and large tracks match cleanly.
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
        ce = ce + 0.35 * per_item[clutter_mask].mean()
    if real_mask.any():
        ce = ce + 0.25 * per_item[real_mask].mean()

    # Encourage empty scenes to push clutter probability high cleanly.
    if len(cars) == 0:
        clutter_dice = 1.0 - (2.0 * probs[:, k].sum() + 1e-4) / (probs[:, k].sum() + n + 1e-4)
        dice_loss = clutter_dice

    return ce + 0.75 * dice_loss


def cold_start_loss(out: dict, src: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Combined deep-supervised slot loss + dense encoder auxiliary losses."""
    iter_logits = out["iter_logits"]
    t_steps = len(iter_logits)
    weights = [0.2 + 0.8 * (i / max(1, t_steps - 1)) for i in range(t_steps)]
    w_sum = sum(weights)
    slot_total = sum(
        (w / w_sum) * slot_set_loss(lg, src) for w, lg in zip(weights, iter_logits)
    )

    # Auxiliary real-vs-clutter loss.
    is_real = (src >= 0).to(out["real_logit"].dtype)
    real_loss = _balanced_bce(
        out["real_logit"], is_real, torch.ones_like(is_real, dtype=torch.bool)
    )

    # Auxiliary pairwise same-car affinity loss (split by same-view vs cross-view).
    n = src.shape[0]
    aff = out["aff_logits"]
    align = out["align"].detach()
    off_diag = ~torch.eye(n, device=src.device, dtype=torch.bool)
    real_pair = (src[:, None] >= 0) & (src[None, :] >= 0) & off_diag
    same_car = ((src[:, None] >= 0) & (src[:, None] == src[None, :])).to(aff.dtype)
    same_view = align >= 0.90
    cross_view = ~same_view

    aff_within = _balanced_bce(aff, same_car, real_pair & same_view)
    aff_cross = _balanced_bce(aff, same_car, real_pair & cross_view)
    clutter_pair = ((src[:, None] < 0) ^ (src[None, :] < 0)) & off_diag
    aff_clutter = _balanced_bce(aff, same_car, clutter_pair)
    aff_loss = 0.4 * aff_within + 0.45 * aff_cross + 0.15 * aff_clutter

    total = slot_total + 0.35 * real_loss + 0.60 * aff_loss
    metrics = dict(
        total=float(total.detach()),
        slot=float(slot_total.detach()),
        real=float(real_loss.detach()),
        aff_within=float(aff_within.detach()),
        aff_cross=float(aff_cross.detach()),
    )
    return total, metrics
