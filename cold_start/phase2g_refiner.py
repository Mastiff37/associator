"""Phase 2G: Warm-start compatible upgrade of ClosedLoopKFRefinerV2 with:
1. Localized clutter-anchored birth lifting (frees empty slots from dead -10.5/-2.3 priors),
2. Zero-initialized coherent directional & chimera-min residual head (from E_slot_dir + E_ss_self),
3. Full backwards compatibility with Phase 2E-v2 checkpoints (`runs/cold_start_phase2e_v2/best.pt`).

Strict Contract:
  - 100% cold-start, zero oracle seeds, zero clutter_shift, zero sensor IDs.
  - Strictly invariant to row sign flips and equivariant to report & 12-slot permutations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from phase2e_refiner import ClosedLoopKFRefinerV2
from robust_kf_evidence import compute_robust_kf_evidence


class ClosedLoopKFRefinerV2Plus(ClosedLoopKFRefinerV2):
    """Extends ClosedLoopKFRefinerV2 with localized birth anchoring & coherent-direction refinement."""

    def __init__(
        self,
        d_model: int = 64,
        prop_heads: int = 6,
        d_slot: int = 56,
        slot_heads: int = 4,
    ):
        super().__init__(
            d_model=d_model,
            prop_heads=prop_heads,
            d_slot=d_slot,
            slot_heads=slot_heads,
        )
        # Learnable localized birth anchor parameters
        self.birth_margin = nn.Parameter(torch.tensor(1.50))
        self.anchor_gate_w = nn.Parameter(torch.tensor(6.0))
        self.anchor_gate_b = nn.Parameter(torch.tensor(-2.4))  # sigmoid(6*(o_gate - 0.4)) -> crisp > 0.4 activation

        # Coherent forward/backward direction selector & zero-init chimera refinement residual
        self.dir_prior_w = nn.Parameter(torch.tensor([2.0, 0.6, -0.5]))
        self.dir_scorer = nn.Sequential(
            nn.Linear(10, 24),
            nn.SiLU(),
            nn.Linear(24, 2),
        )
        nn.init.zeros_(self.dir_scorer[-1].weight)
        nn.init.zeros_(self.dir_scorer[-1].bias)

        # Residual track correction for chimeric slots (zero-init preserves P2E-v2 step 0 bit-exact):
        # [E_slot_dir(6), E_ss_self(4), llr_diff_t(1), llr_min_t(1), llr_s_t(1), stitch_agree(1), pass_ctx(2)] = 16
        self.coh_head = nn.Sequential(
            nn.Linear(16, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        nn.init.zeros_(self.coh_head[-1].weight)
        nn.init.zeros_(self.coh_head[-1].bias)

        # Zero-init localized birth adjustment MLP on [o_comp, p_real_p1, o_gate, pass_ctx(2)] = 5
        self.birth_anchor_adj = nn.Sequential(
            nn.Linear(5, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.birth_anchor_adj[-1].weight)
        nn.init.zeros_(self.birth_anchor_adj[-1].bias)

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
        N = h.shape[0]
        if N == 0:
            return logits_prev

        device, dtype = h.device, h.dtype
        K = logits_p1.shape[1] - 1

        # Capture multi-orphan outputs computed inside base ClosedLoopKFRefinerV2
        captured: dict[str, torch.Tensor] = {}
        orig_multi = self._multi_orphan_targets

        def _capture_multi(*m_args, **m_kwargs):
            res = orig_multi(*m_args, **m_kwargs)
            captured["o_comp"] = res[1]
            captured["o_gate"] = res[3]
            captured["is_em"] = res[4]
            return res

        self._multi_orphan_targets = _capture_multi
        try:
            base_logp = super().step(
                h,
                logits_p1,
                prop_attn,
                logits_prev,
                kf_evidence,
                pass_ctx,
                aff_emb=aff_emb,
                aff_scale=aff_scale,
                aff_bias=aff_bias,
            )
        finally:
            self._multi_orphan_targets = orig_multi

        trk_logp = base_logp[:, :-1]
        clut_logp = base_logp[:, -1:]

        # 1. Zero-init coherent forward/backward refinement on active slots
        E_slot = torch.as_tensor(kf_evidence["E_slot"], device=device, dtype=dtype)
        E_slot_dir = torch.as_tensor(kf_evidence["E_slot_dir"], device=device, dtype=dtype)
        E_ss = torch.as_tensor(kf_evidence["E_ss"], device=device, dtype=dtype)
        llr_s = torch.as_tensor(kf_evidence["llr_s"], device=device, dtype=dtype)
        llr_f = torch.as_tensor(kf_evidence["llr_f"], device=device, dtype=dtype)
        llr_b = torch.as_tensor(kf_evidence["llr_b"], device=device, dtype=dtype)

        E_ss_self = E_ss.diagonal(dim1=0, dim2=1).T  # [K, 4]
        stitch_agree = 0.5 * (E_ss_self[:, 1] + E_ss_self[:, 2])  # [K]
        has_kf_soft = E_slot[:, 0].clamp(0.0, 1.0)

        w_pi, w_l, w_n = self.dir_prior_w[0], self.dir_prior_w[1], self.dir_prior_w[2]
        dir_prior = torch.stack(
            [
                w_pi * E_slot_dir[:, 2] + w_l * E_slot_dir[:, 4] + w_n * E_slot_dir[:, 0],
                w_pi * E_slot_dir[:, 3] + w_l * E_slot_dir[:, 5] + w_n * E_slot_dir[:, 1],
            ],
            dim=-1,
        )
        w_dir = F.softmax(dir_prior + self.dir_scorer(torch.cat([E_slot_dir, E_ss_self], dim=-1)), dim=-1)
        llr_coh = w_dir[:, 0][None, :] * llr_f + w_dir[:, 1][None, :] * llr_b
        llr_min = torch.minimum(llr_f, llr_b)

        pass_t = torch.tensor([float(pass_ctx[0]), float(pass_ctx[1])], device=device, dtype=dtype)
        coh_in = torch.cat(
            [
                E_slot_dir[None, :, :].expand(N, K, 6),
                E_ss_self[None, :, :].expand(N, K, 4),
                torch.tanh((llr_coh - llr_s) / 4.0)[:, :, None],
                torch.tanh(llr_min / 6.0)[:, :, None],
                torch.tanh(llr_s / 6.0)[:, :, None],
                stitch_agree[None, :, None].expand(N, K, 1),
                pass_t[None, None, :].expand(N, K, 2),
            ],
            dim=-1,
        )  # [N, K, 16]
        coh_delta = self.coh_head(coh_in).squeeze(-1) * has_kf_soft[None, :]
        trk_logp = trk_logp + coh_delta

        # 2. Localized clutter-anchored birth lift for genuine orphan clusters on empty slots
        o_comp = captured["o_comp"]
        o_gate = captured["o_gate"]
        is_em = captured["is_em"]
        if bool(is_em.any()):
            em_f = is_em.to(dtype)[None, :]
            gate_act = torch.sigmoid(self.anchor_gate_w * o_gate + self.anchor_gate_b)[None, :]
            b_strength = em_f * gate_act
            b_point = b_strength * (2.0 * o_comp).clamp(0.0, 1.0)

            p_real_p1 = (1.0 - F.softmax(logits_p1, dim=-1)[:, -1]).clamp(0.0, 1.0)
            adj_in = torch.cat(
                [
                    o_comp[:, :, None],
                    p_real_p1[:, None, None].expand(N, K, 1),
                    o_gate[None, :, None].expand(N, K, 1),
                    pass_t[None, None, :].expand(N, K, 2),
                ],
                dim=-1,
            )
            anchor_adj = self.birth_anchor_adj(adj_in).squeeze(-1)
            anchor = clut_logp.detach() - self.birth_margin + self.birth_scale * o_comp + anchor_adj
            trk_logp = (1.0 - b_point) * trk_logp + b_point * torch.maximum(trk_logp, anchor)

        return F.log_softmax(torch.cat([trk_logp, clut_logp], dim=-1), dim=-1)


def run_phase2g_pipeline(
    phase1_model: nn.Module,
    phase2_refiner: ClosedLoopKFRefinerV2Plus,
    reports,
    raw,
    sigmas,
    motion,
    *,
    n_passes: int = 8,
    kf_kwargs: dict[str, Any] | None = None,
    contam_schedule: list[float] | tuple[float, ...] | None = None,
    detach_phase1: bool = True,
) -> dict[str, Any]:
    """Run Phase 1 followed by `n_passes` closed-loop KF + ClosedLoopKFRefinerV2Plus refinement."""
    if len(reports) == 0:
        empty_lg = torch.zeros((0, 13), dtype=torch.float32)
        return dict(logits=empty_lg, pass_logits=[], pred=np.zeros(0, dtype=np.int64))

    if kf_kwargs is None:
        kf_kwargs = dict(weight_mode="conf_argmax", weight_gamma=1.5, w_min=0.05, clutter_scale=1.0, robust_df=0.0)
    if contam_schedule is None:
        sched = [0.30, 0.24, 0.18, 0.12, 0.08, 0.05, 0.04, 0.03]
    else:
        sched = list(contam_schedule)
    while len(sched) < n_passes:
        sched.append(sched[-1] if sched else 0.03)

    with torch.set_grad_enabled(not detach_phase1):
        p1_out = phase1_model(raw, return_aux=True)

    h = p1_out["h"].detach() if detach_phase1 else p1_out["h"]
    logits_p1 = p1_out["logits"].detach() if detach_phase1 else p1_out["logits"]
    prop_attn = p1_out.get("prop_attn", None)
    if prop_attn is not None and detach_phase1:
        prop_attn = prop_attn.detach()
    aff_emb = p1_out.get("aff_emb", None)
    if aff_emb is not None and detach_phase1:
        aff_emb = aff_emb.detach()
    aff_scale = float(p1_out.get("aff_scale", 2.25))
    aff_bias = float(p1_out.get("aff_bias", -1.0))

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
            aff_emb=aff_emb,
            aff_scale=aff_scale,
            aff_bias=aff_bias,
        )
        pass_logits.append(cur_logits)

    a = cur_logits.argmax(dim=-1).detach().cpu().numpy()
    K = cur_logits.shape[-1] - 1
    pred = np.where(a == K, -1, a)
    return dict(logits=cur_logits, pass_logits=pass_logits, pred=pred)


def load_phase2g_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[ClosedLoopKFRefinerV2Plus, dict[str, Any]]:
    ck = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = dict(ck["config"])
    cfg.pop("arch", None)
    model = ClosedLoopKFRefinerV2Plus(**cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck
