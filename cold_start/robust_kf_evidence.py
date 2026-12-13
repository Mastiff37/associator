"""Fast analytical vectorized robust bidirectional KF + two-filter LOO-RTS engine.

Phase 2A kinematic evidence engine operating strictly on raw reports (time, z, J),
per-report measurement standard deviations (sigmas), current soft association
probabilities probs [N, K+1], and a generic Singer/OU VehicleMotion prior.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def singer_fq_batch(
    dts: np.ndarray | float,
    tau: float,
    acc_sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized closed-form 6x6 Singer/OU (F, Q) in float64.

    State ordering is grouped by kinematic order: [px, py, vx, vy, ax, ay],
    matching VehicleMotion.transition(dt) to < 1e-10 across dt in [0, 50s].
    Uses a 5-term Taylor branch for dimensionless lag u = dt / tau < 1e-2
    to avoid catastrophic cancellation and guarantee exact F(0) = I_6, Q(0) = 0.
    """
    dts_arr = np.asarray(dts, dtype=np.float64)
    if not np.isfinite(dts_arr).all():
        raise ValueError("dts must be finite")
    if np.any(dts_arr < 0.0):
        raise ValueError("dts must be non-negative")

    tau_f = float(tau)
    acc_f = float(acc_sigma)
    if not np.isfinite(tau_f) or tau_f <= 0.0:
        raise ValueError("tau must be positive and finite")
    if not np.isfinite(acc_f) or acc_f < 0.0:
        raise ValueError("acc_sigma must be non-negative and finite")

    orig_shape = dts_arr.shape
    u = dts_arr / tau_f
    em1 = np.expm1(-u)
    e1 = 1.0 + em1
    e2m1 = np.expm1(-2.0 * u)
    e2 = 1.0 + e2m1

    small = u < 1e-2
    u2 = u * u
    u3 = u2 * u
    u4 = u2 * u2
    u5 = u3 * u2

    # 1D transition terms
    g0_taylor = u2 * (0.5 - u / 6.0 + u2 / 24.0 - u3 / 120.0 + u4 / 720.0)
    g0 = np.where(small, g0_taylor, u + em1)

    tau2 = tau_f * tau_f
    tau3 = tau2 * tau_f
    tau4 = tau2 * tau2
    sa2 = acc_f * acc_f

    f02 = tau2 * g0
    f12 = -tau_f * em1
    f22 = e1

    # 1D process covariance terms
    q00_taylor = u5 * (
        0.1
        - u / 18.0
        + (5.0 / 252.0) * u2
        - u3 / 180.0
        + (17.0 / 12960.0) * u4
    )
    q00_exact = -e2m1 + 2.0 * u + (2.0 / 3.0) * u3 - 2.0 * u2 - 4.0 * u * e1
    q00 = (sa2 * tau4) * np.where(small, q00_taylor, q00_exact)

    q01 = (sa2 * tau3) * (g0 * g0)

    q02_taylor = u3 * (
        1.0 / 3.0
        - u / 3.0
        + (11.0 / 60.0) * u2
        - (13.0 / 180.0) * u3
        + (19.0 / 840.0) * u4
    )
    q02_exact = -e2m1 - 2.0 * u * e1
    q02 = (sa2 * tau2) * np.where(small, q02_taylor, q02_exact)

    q11_taylor = u3 * (
        2.0 / 3.0
        - 0.5 * u
        + (7.0 / 30.0) * u2
        - u3 / 12.0
        + (31.0 / 1260.0) * u4
    )
    q11_exact = 2.0 * u - 3.0 + 4.0 * e1 - e2
    q11 = (sa2 * tau2) * np.where(small, q11_taylor, q11_exact)

    q12 = (sa2 * tau_f) * (em1 * em1)
    q22 = -sa2 * e2m1

    F = np.zeros(orig_shape + (6, 6), dtype=np.float64)
    Q = np.zeros(orig_shape + (6, 6), dtype=np.float64)

    for ax in (0, 1):
        F[..., ax, ax] = 1.0
        F[..., ax, 2 + ax] = dts_arr
        F[..., ax, 4 + ax] = f02
        F[..., 2 + ax, 2 + ax] = 1.0
        F[..., 2 + ax, 4 + ax] = f12
        F[..., 4 + ax, 4 + ax] = f22

        Q[..., ax, ax] = q00
        Q[..., ax, 2 + ax] = q01
        Q[..., 2 + ax, ax] = q01
        Q[..., ax, 4 + ax] = q02
        Q[..., 4 + ax, ax] = q02
        Q[..., 2 + ax, 2 + ax] = q11
        Q[..., 2 + ax, 4 + ax] = q12
        Q[..., 4 + ax, 2 + ax] = q12
        Q[..., 4 + ax, 4 + ax] = q22

    return F, Q


def _batch_cholesky_6x6_safe(
    mat: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Unrolled vectorized 6x6 lower Cholesky returning (L, pd_mask) without exceptions."""
    n = mat.shape[0]
    L = np.zeros((n, 6, 6), dtype=np.float64)
    pd = np.ones(n, dtype=bool)
    for j in range(6):
        diag = mat[:, j, j].copy()
        if j > 0:
            diag -= np.einsum("nk,nk->n", L[:, j, :j], L[:, j, :j])
        ok_j = np.isfinite(diag) & (diag > eps)
        pd &= ok_j
        safe_d = np.where(ok_j, diag, 1.0)
        Ljj = np.sqrt(safe_d)
        L[:, j, j] = Ljj
        inv_Ljj = 1.0 / Ljj
        for i in range(j + 1, 6):
            val = mat[:, i, j].copy()
            if j > 0:
                val -= np.einsum("nk,nk->n", L[:, i, :j], L[:, j, :j])
            L[:, i, j] = np.where(ok_j, val * inv_Ljj, 0.0)
    return L, pd


def _empty_result(n_reports: int, num_slots: int) -> dict[str, np.ndarray]:
    """Return correctly typed zero tensors for N == 0 or zero active slots."""
    return {
        "E_pair": np.zeros((n_reports, num_slots, 16), dtype=np.float32),
        "E_slot": np.zeros((num_slots, 6), dtype=np.float32),
        "E_slot_kin": np.zeros((num_slots, 2), dtype=np.float32),
        "E_slot_dir": np.zeros((num_slots, 6), dtype=np.float32),
        "E_ss": np.zeros((num_slots, num_slots, 4), dtype=np.float32),
        "llr_s": np.zeros((n_reports, num_slots), dtype=np.float64),
        "nis_s": np.zeros((n_reports, num_slots), dtype=np.float64),
        "unc_s": np.zeros((n_reports, num_slots), dtype=np.float64),
        "ok_s": np.zeros((n_reports, num_slots), dtype=bool),
        "llr_f": np.zeros((n_reports, num_slots), dtype=np.float64),
        "nis_f": np.zeros((n_reports, num_slots), dtype=np.float64),
        "unc_f": np.zeros((n_reports, num_slots), dtype=np.float64),
        "ok_f": np.zeros((n_reports, num_slots), dtype=bool),
        "llr_b": np.zeros((n_reports, num_slots), dtype=np.float64),
        "nis_b": np.zeros((n_reports, num_slots), dtype=np.float64),
        "unc_b": np.zeros((n_reports, num_slots), dtype=np.float64),
        "ok_b": np.zeros((n_reports, num_slots), dtype=bool),
        "d2_fb": np.zeros((n_reports, num_slots), dtype=np.float64),
    }


def _c_llr(x: np.ndarray) -> np.ndarray:
    return np.arcsinh(np.clip(x, -1e6, 1e6)) / 3.0


def _c_nis(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, 0.0, 1e6)) / 3.0


def _c_unc(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 50.0) / 5.0


def _c_d2(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, 0.0, 1e6)) / 4.0


def _update_bin_scalar(
    x: np.ndarray,
    P: np.ndarray,
    cnt: np.ndarray,
    pi_sum: np.ndarray,
    pi_wsum: np.ndarray,
    u_rep: np.ndarray,
    u_slot: np.ndarray,
    u_w: np.ndarray,
    H_all: np.ndarray,
    z_all: np.ndarray,
    z2_all: np.ndarray,
    r_all: np.ndarray,
    contamination: float,
    log_prior_odds: float | None,
    log_ref: float,
    inv_ref_var: float,
    eye6: np.ndarray,
    robust_df: float = 0.0,
) -> None:
    """Commutative pre-bin moment-matched update for scalar (m_i == 1) reports.

    Assumes u_slot is sorted ascending so each active slot occupies a contiguous slice.
    Uses the algebraically identical 36-flop rank-1 fast path whenever a slot has
    exactly one report in the bin, and inverse-free Joseph-form stacked Woodbury
    plus commutative post-bin spread otherwise.
    """
    n_upd = len(u_slot)
    if n_upd == 1:
        ri = int(u_rep[0])
        ak = int(u_slot[0])
        wi = float(u_w[0])
        row_h = H_all[ri]
        zi = float(z_all[ri])
        ri_var = float(r_all[ri])
        xk = x[ak]
        Pk = P[ak]
        ph = Pk @ row_h
        hph = float(row_h @ ph)
        s_phys = hph + ri_var
        if s_phys < 1e-18:
            s_phys = 1e-18
        v = zi - float(row_h @ xk)
        d2_m = (v * v) / s_phys
        if contamination > 0.0:
            llr_i = -0.5 * (
                np.log(s_phys) + d2_m - log_ref - z2_all[ri] * inv_ref_var
            )
            pi_i = float(np.exp(-np.logaddexp(0.0, log_prior_odds - llr_i)))
        else:
            pi_i = 1.0
        cnt[ak] += 1
        pi_wsum[ak] += wi
        pi_sum[ak] += wi * pi_i
        if pi_i > 0.0:
            wi_eff = wi * ((robust_df + 1.0) / (robust_df + max(1.0, d2_m))) if robust_df > 0.0 else wi
            s_eff = hph + ri_var / wi_eff
            if s_eff < 1e-18:
                s_eff = 1e-18
            inv_se = 1.0 / s_eff
            x[ak] = xk + (pi_i * v * inv_se) * ph
            if 1e-12 < pi_i < 1.0 - 1e-12:
                coeff = (pi_i * inv_se) * (((1.0 - pi_i) * (v * v) * inv_se) - 1.0)
            else:
                coeff = -pi_i * inv_se
            P_new = Pk + coeff * np.outer(ph, ph)
            P[ak] = 0.5 * (P_new + P_new.T)
        return

    pos_idx = 0
    while pos_idx < n_upd:
        ak = int(u_slot[pos_idx])
        end_idx = pos_idx + 1
        while end_idx < n_upd and int(u_slot[end_idx]) == ak:
            end_idx += 1

        if end_idx - pos_idx == 1:
            ri = int(u_rep[pos_idx])
            wi = float(u_w[pos_idx])
            row_h = H_all[ri]
            zi = float(z_all[ri])
            ri_var = float(r_all[ri])
            xk = x[ak]
            Pk = P[ak]
            ph = Pk @ row_h
            hph = float(row_h @ ph)
            s_phys = hph + ri_var
            if s_phys < 1e-18:
                s_phys = 1e-18
            v = zi - float(row_h @ xk)
            d2_m = (v * v) / s_phys
            if contamination > 0.0:
                llr_i = -0.5 * (
                    np.log(s_phys) + d2_m - log_ref - z2_all[ri] * inv_ref_var
                )
                pi_i = float(np.exp(-np.logaddexp(0.0, log_prior_odds - llr_i)))
            else:
                pi_i = 1.0
            cnt[ak] += 1
            pi_wsum[ak] += wi
            pi_sum[ak] += wi * pi_i
            if pi_i > 0.0:
                wi_eff = wi * ((robust_df + 1.0) / (robust_df + max(1.0, d2_m))) if robust_df > 0.0 else wi
                s_eff = hph + ri_var / wi_eff
                if s_eff < 1e-18:
                    s_eff = 1e-18
                inv_se = 1.0 / s_eff
                x[ak] = xk + (pi_i * v * inv_se) * ph
                if 1e-12 < pi_i < 1.0 - 1e-12:
                    coeff = (pi_i * inv_se) * (((1.0 - pi_i) * (v * v) * inv_se) - 1.0)
                else:
                    coeff = -pi_i * inv_se
                P_new = Pk + coeff * np.outer(ph, ph)
                P[ak] = 0.5 * (P_new + P_new.T)
        else:
            reps = u_rep[pos_idx:end_idx]
            ws = u_w[pos_idx:end_idx]
            m_cnt = len(reps)
            Hm = H_all[reps]
            zm = z_all[reps]
            z2m = z2_all[reps]
            rm = r_all[reps]
            xk = x[ak]
            Pk = P[ak]
            PHt = Pk @ Hm.T
            hph = np.einsum("ij,ji->i", Hm, PHt)
            s_phys = np.maximum(hph + rm, 1e-18)
            vm = zm - Hm @ xk
            d2_m = (vm * vm) / s_phys
            if contamination > 0.0:
                llrs = -0.5 * (
                    np.log(s_phys) + d2_m - log_ref - z2m * inv_ref_var
                )
                pis = np.exp(-np.logaddexp(0.0, log_prior_odds - llrs))
            else:
                pis = np.ones(m_cnt, dtype=np.float64)
            cnt[ak] += m_cnt
            pi_wsum[ak] += float(ws.sum())
            pi_sum[ak] += float(np.dot(ws, pis))

            ws_eff = ws * ((robust_df + 1.0) / (robust_df + np.maximum(1.0, d2_m))) if robust_df > 0.0 else ws
            g_diag = np.maximum(rm / ws_eff + (1.0 - pis) * hph, 1e-18)
            pos_mask = pis > 0.0
            if np.any(pos_mask):
                scale = np.sqrt(pis[pos_mask] / g_diag[pos_mask])
                A = scale[:, None] * Hm[pos_mask]
                b_vec = scale * vm[pos_mask]
                AP = A @ Pk
                mp = A.shape[0]
                S_batch = AP @ A.T
                S_batch[np.arange(mp), np.arange(mp)] += 1.0
                K_batch = np.linalg.solve(S_batch, AP).T
                x_post = xk + K_batch @ b_vec
                C = eye6 - K_batch @ A
                P_bar = C @ Pk @ C.T + K_batch @ K_batch.T
                P_bar = 0.5 * (P_bar + P_bar.T)

                sp_mask = (pis > 1e-12) & (pis < 1.0 - 1e-12)
                if np.any(sp_mask):
                    gv = vm[sp_mask] / g_diag[sp_mask]
                    d_tilde = (P_bar @ Hm[sp_mask].T) * gv[None, :]
                    sp_w = pis[sp_mask] * (1.0 - pis[sp_mask])
                    P_post = P_bar + (d_tilde * sp_w[None, :]) @ d_tilde.T
                    P_post = 0.5 * (P_post + P_post.T)
                else:
                    P_post = P_bar

                x[ak] = x_post
                P[ak] = P_post

        pos_idx = end_idx


def _update_bin_general(
    x: np.ndarray,
    P: np.ndarray,
    cnt: np.ndarray,
    pi_sum: np.ndarray,
    pi_wsum: np.ndarray,
    u_rep: np.ndarray,
    u_slot: np.ndarray,
    u_w: np.ndarray,
    H_list: list[np.ndarray],
    z_list: list[np.ndarray],
    z2_list: np.ndarray,
    r_diag_list: list[np.ndarray],
    contamination: float,
    log_prior_odds: float | None,
    log_ref: float,
    inv_ref_var: float,
    eye6: np.ndarray,
    robust_df: float = 0.0,
) -> None:
    """Commutative pre-bin moment-matched update for ragged multi-row reports."""
    n_upd = len(u_slot)
    pos_idx = 0
    while pos_idx < n_upd:
        ak = int(u_slot[pos_idx])
        end_idx = pos_idx + 1
        while end_idx < n_upd and int(u_slot[end_idx]) == ak:
            end_idx += 1

        xk = x[ak]
        Pk = P[ak]
        A_blocks: list[np.ndarray] = []
        b_blocks: list[np.ndarray] = []
        spread_items: list[tuple[np.ndarray, np.ndarray, float]] = []

        for idx_u in range(pos_idx, end_idx):
            ri = int(u_rep[idx_u])
            wi = float(u_w[idx_u])
            Hi = H_list[ri]
            zi = z_list[ri]
            rdi = r_diag_list[ri]
            m_i = len(zi)

            HP = Hi @ Pk
            HPH = HP @ Hi.T
            HPH = 0.5 * (HPH + HPH.T)
            S_phys = HPH.copy()
            diag_idx = np.arange(m_i)
            S_phys[diag_idx, diag_idx] += rdi
            vi = zi - Hi @ xk

            qf = 0.0
            if contamination > 0.0 or robust_df > 0.0:
                if m_i == 1:
                    s00 = float(S_phys[0, 0])
                    if s00 < 1e-18:
                        s00 = 1e-18
                    logdet = np.log(s00)
                    qf = float(vi[0] * vi[0]) / s00
                else:
                    _, logdet = np.linalg.slogdet(S_phys)
                    qf = float(vi @ np.linalg.solve(S_phys, vi))
                if contamination > 0.0:
                    llr_i = -0.5 * (
                        logdet + qf - m_i * log_ref - float(z2_list[ri]) * inv_ref_var
                    )
                    pi_i = float(np.exp(-np.logaddexp(0.0, log_prior_odds - llr_i)))
                else:
                    pi_i = 1.0
            else:
                pi_i = 1.0

            cnt[ak] += 1
            pi_wsum[ak] += wi
            pi_sum[ak] += wi * pi_i

            if pi_i > 0.0:
                wi_eff = wi * ((robust_df + m_i) / (robust_df + max(float(m_i), qf))) if robust_df > 0.0 else wi
                G_i = (1.0 - pi_i) * HPH
                G_i[diag_idx, diag_idx] += rdi / wi_eff
                G_i = 0.5 * (G_i + G_i.T)
                if m_i == 1:
                    g00 = float(G_i[0, 0])
                    if g00 < 1e-18:
                        g00 = 1e-18
                    scale_i = np.sqrt(pi_i / g00)
                    A_blocks.append(scale_i * Hi)
                    b_blocks.append(scale_i * vi)
                    if 1e-12 < pi_i < 1.0 - 1e-12:
                        spread_items.append((Hi, vi / g00, pi_i))
                else:
                    L_i = np.linalg.cholesky(G_i)
                    rt_pi = np.sqrt(pi_i)
                    A_blocks.append(rt_pi * np.linalg.solve(L_i, Hi))
                    b_blocks.append(rt_pi * np.linalg.solve(L_i, vi))
                    if 1e-12 < pi_i < 1.0 - 1e-12:
                        spread_items.append((Hi, np.linalg.solve(G_i, vi), pi_i))

        if A_blocks:
            A = np.vstack(A_blocks)
            b_vec = np.concatenate(b_blocks)
            AP = A @ Pk
            mp = A.shape[0]
            S_batch = AP @ A.T
            S_batch[np.arange(mp), np.arange(mp)] += 1.0
            K_batch = np.linalg.solve(S_batch, AP).T
            x_post = xk + K_batch @ b_vec
            C = eye6 - K_batch @ A
            P_bar = C @ Pk @ C.T + K_batch @ K_batch.T
            P_bar = 0.5 * (P_bar + P_bar.T)

            if spread_items:
                P_post = P_bar.copy()
                for Hi, ginv_v, pi_i in spread_items:
                    d_tilde = P_bar @ (Hi.T @ ginv_v)
                    P_post += (pi_i * (1.0 - pi_i)) * np.outer(d_tilde, d_tilde)
                P_post = 0.5 * (P_post + P_post.T)
            else:
                P_post = P_bar

            x[ak] = x_post
            P[ak] = P_post

        pos_idx = end_idx


def _score_scalar_direction(
    H_all: np.ndarray,
    z_all: np.ndarray,
    z2_all: np.ndarray,
    r_all: np.ndarray,
    x_store: np.ndarray,
    P_store: np.ndarray,
    ok_store: np.ndarray,
    bin_idx: np.ndarray,
    log_ref: float,
    inv_ref_var: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hoisted vectorized scoring across all N scalar reports and Ka active slots."""
    ok = ok_store[bin_idx]
    x_n = x_store[bin_idx]
    P_n = P_store[bin_idx]
    v = z_all[:, None] - np.einsum("ni,nki->nk", H_all, x_n)
    S = np.einsum("ni,nkij,nj->nk", H_all, P_n, H_all) + r_all[:, None]
    S = np.maximum(S, 1e-18)
    nis = np.maximum(0.0, (v * v) / S)
    llr = -0.5 * (np.log(S) + nis - log_ref - z2_all[:, None] * inv_ref_var)
    unc = np.maximum(0.0, np.log(S / r_all[:, None]))
    llr = np.where(ok, llr, 0.0)
    nis = np.where(ok, nis, 0.0)
    unc = np.where(ok, unc, 0.0)
    return llr, nis, unc, ok


def _score_general_direction(
    n_reports: int,
    n_active: int,
    grouped_rows: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    x_store: np.ndarray,
    P_store: np.ndarray,
    ok_store: np.ndarray,
    bin_idx: np.ndarray,
    log_ref: float,
    inv_ref_var: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hoisted vectorized scoring grouped by row count m for ragged multi-row reports."""
    llr = np.zeros((n_reports, n_active), dtype=np.float64)
    nis = np.zeros((n_reports, n_active), dtype=np.float64)
    unc = np.zeros((n_reports, n_active), dtype=np.float64)
    ok = ok_store[bin_idx]

    for m_val, idx_m, Hm, zm, rm, log_det_r, z2m in grouped_rows:
        bm = bin_idx[idx_m]
        ok_m = ok_store[bm]
        x_m = x_store[bm]
        P_m = P_store[bm]
        v = zm[:, None, :] - np.einsum("nmi,nki->nkm", Hm, x_m)
        S = np.einsum("nmi,nkij,nlj->nkml", Hm, P_m, Hm)
        S = 0.5 * (S + np.swapaxes(S, -1, -2))
        diag_idx = np.arange(m_val)
        S[:, :, diag_idx, diag_idx] += rm[:, None, :]
        if m_val == 1:
            s00 = np.maximum(S[:, :, 0, 0], 1e-18)
            v0 = v[:, :, 0]
            qf = (v0 * v0) / s00
            logdet = np.log(s00)
        else:
            _, logdet = np.linalg.slogdet(S)
            sol = np.linalg.solve(S, v[..., None])[..., 0]
            qf = np.einsum("nkm,nkm->nk", v, sol)
        nis_m = np.maximum(0.0, qf / float(m_val))
        llr_m = -0.5 * (logdet + qf - m_val * log_ref - z2m[:, None] * inv_ref_var)
        unc_m = np.maximum(0.0, (logdet - log_det_r[:, None]) / float(m_val))
        llr[idx_m] = np.where(ok_m, llr_m, 0.0)
        nis[idx_m] = np.where(ok_m, nis_m, 0.0)
        unc[idx_m] = np.where(ok_m, unc_m, 0.0)

    return llr, nis, unc, ok


def compute_robust_kf_evidence(
    reports: Sequence,
    sigmas: Sequence,
    probs: np.ndarray,
    motion,
    *,
    contamination: float = 0.15,
    weight_mode: str = "conf_argmax",
    weight_gamma: float = 1.0,
    w_min: float = 0.05,
    clutter_scale: float = 1.0,
    robust_df: float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute vectorized robust bidirectional KF + two-filter LOO-RTS evidence.

    Parameters
    ----------
    reports : Sequence[Report]
        Raw measurement reports with attributes (time, z, J).
    sigmas : Sequence[ArrayLike | float]
        Per-report measurement standard deviations matching len(reports[i].z).
    probs : ArrayLike[N, K + 1]
        Association probabilities over K track slots (cols 0..K-1) and clutter (col K).
    motion : VehicleMotion
        Generic kinematic motion prior providing .prior(), .tau, .acceleration_sigma.
    contamination : float, default 0.15
        Mixture outlier prior probability in [0, 1).
    weight_mode : {'conf_argmax', 'hard', 'soft'}, default 'conf_argmax'
        Conversion from probs to per-(report, slot) KF update weights.
    weight_gamma : float, default 1.0
        Exponent applied to assignment probabilities in 'conf_argmax' / 'soft'.
    w_min : float, default 0.05
        Minimum effective weight threshold for 'conf_argmax' / 'soft'.
    clutter_scale : float, default 1.0
        Reference zero-mean Gaussian clutter standard deviation in normalized z units.
    robust_df : float, default 0.0
        Optional Student-t IRLS degrees of freedom during KF sweeps (0.0 disables).

    Returns
    -------
    dict[str, np.ndarray]
        Compressed feature tensors E_pair [N, K, 16], E_slot [K, 6], E_slot_kin [K, 2],
        E_slot_dir [K, 6], E_ss [K, K, 4] in float32, plus raw float64/bool arrays.
    """
    n_reports = len(reports)
    if len(sigmas) != n_reports:
        raise ValueError("sigmas must have the same length as reports")

    probs_arr = np.asarray(probs, dtype=np.float64)
    if probs_arr.ndim != 2 or probs_arr.shape[0] != n_reports or probs_arr.shape[1] < 2:
        raise ValueError("probs must have shape (len(reports), K + 1) with K >= 1")
    if not np.isfinite(probs_arr).all():
        raise ValueError("probs must be finite")
    probs_arr = np.clip(probs_arr, 0.0, 1.0)
    num_slots = probs_arr.shape[1] - 1

    contamination = float(contamination)
    if not np.isfinite(contamination) or not (0.0 <= contamination < 1.0):
        raise ValueError("contamination must lie in [0, 1)")
    if weight_mode not in ("conf_argmax", "hard", "soft"):
        raise ValueError("weight_mode must be 'conf_argmax', 'hard', or 'soft'")
    weight_gamma = float(weight_gamma)
    if not np.isfinite(weight_gamma) or weight_gamma < 0.0:
        raise ValueError("weight_gamma must be finite and non-negative")
    w_min = float(w_min)
    if not np.isfinite(w_min) or w_min < 0.0:
        raise ValueError("w_min must be finite and non-negative")
    clutter_scale = float(clutter_scale)
    if not np.isfinite(clutter_scale) or clutter_scale <= 0.0:
        raise ValueError("clutter_scale must be finite and positive")
    robust_df = float(robust_df)
    if not np.isfinite(robust_df) or robust_df < 0.0:
        raise ValueError("robust_df must be finite and non-negative")

    if n_reports == 0:
        return _empty_result(0, num_slots)

    # Tie-safe unique-argmax extraction (strictly slot-permutation equivariant)
    max_p = probs_arr.max(axis=1)
    unique_winner = (probs_arr == max_p[:, None]).sum(axis=1) == 1
    k_own = np.where(unique_winner, np.argmax(probs_arr, axis=1), -1)

    W = np.zeros((n_reports, num_slots), dtype=np.float64)
    if weight_mode == "conf_argmax":
        is_track = (k_own >= 0) & (k_own < num_slots)
        if np.any(is_track):
            idx_r = np.flatnonzero(is_track)
            idx_k = k_own[idx_r]
            p_win = probs_arr[idx_r, idx_k]
            w_val = np.where(p_win > 0.0, np.power(p_win, weight_gamma), 0.0)
            keep = (w_val >= w_min) & (w_val > 0.0)
            W[idx_r[keep], idx_k[keep]] = w_val[keep]
    elif weight_mode == "hard":
        is_track = (k_own >= 0) & (k_own < num_slots)
        if np.any(is_track):
            idx_r = np.flatnonzero(is_track)
            idx_k = k_own[idx_r]
            keep = probs_arr[idx_r, idx_k] > 0.0
            W[idx_r[keep], idx_k[keep]] = 1.0
    else:  # "soft"
        track_p = probs_arr[:, :num_slots]
        w_val = np.where(track_p > 0.0, np.power(track_p, weight_gamma), 0.0)
        W = np.where((w_val >= w_min) & (w_val > 0.0), w_val, 0.0)

    active_slots = np.flatnonzero(W.any(axis=0))
    n_active = len(active_slots)
    if n_active == 0:
        return _empty_result(n_reports, num_slots)

    Wa = np.ascontiguousarray(W[:, active_slots])

    # Parse motion prior and validate/pack reports and sigmas
    P0 = np.asarray(motion.prior(), dtype=np.float64)
    dim = int(P0.shape[0])
    if P0.shape != (dim, dim) or dim != 6:
        raise ValueError("motion.prior() must be a 6x6 matrix")

    times = np.fromiter((float(r.time) for r in reports), dtype=np.float64, count=n_reports)
    if not np.isfinite(times).all():
        raise ValueError("Report times must be finite")

    all_scalar = True
    for r in reports:
        if np.asarray(r.z).size != 1:
            all_scalar = False
            break

    if all_scalar:
        H_all = np.zeros((n_reports, dim), dtype=np.float64)
        z_all = np.empty(n_reports, dtype=np.float64)
        r_all = np.empty(n_reports, dtype=np.float64)
        for i, (r, sig) in enumerate(zip(reports, sigmas)):
            zi = np.asarray(r.z, dtype=np.float64)
            Ji = np.asarray(r.J, dtype=np.float64)
            if zi.shape != (1,) or Ji.ndim != 2 or Ji.shape[0] != 1 or not (1 <= Ji.shape[1] <= dim):
                raise ValueError("Invalid scalar report shape")
            si = np.broadcast_to(np.atleast_1d(np.asarray(sig, dtype=np.float64)), (1,))
            if not (np.isfinite(zi).all() and np.isfinite(Ji).all() and np.isfinite(si).all()):
                raise ValueError("Report measurements, Jacobians, and sigmas must be finite")
            if float(si[0]) <= 0.0:
                raise ValueError("sigmas must be strictly positive")
            z_all[i] = float(zi[0])
            H_all[i, : Ji.shape[1]] = Ji[0]
            r_all[i] = float(si[0]) * float(si[0])
        z2_all = z_all * z_all
    else:
        H_list: list[np.ndarray] = []
        z_list: list[np.ndarray] = []
        r_diag_list: list[np.ndarray] = []
        z2_list = np.empty(n_reports, dtype=np.float64)
        by_m: dict[int, list[int]] = {}
        for i, (r, sig) in enumerate(zip(reports, sigmas)):
            zi = np.asarray(r.z, dtype=np.float64)
            Ji = np.asarray(r.J, dtype=np.float64)
            if zi.ndim != 1 or len(zi) < 1 or Ji.ndim != 2 or Ji.shape[0] != len(zi) or not (1 <= Ji.shape[1] <= dim):
                raise ValueError("Invalid multi-row report shape")
            m_i = len(zi)
            si = np.broadcast_to(np.atleast_1d(np.asarray(sig, dtype=np.float64)), (m_i,))
            if si.shape != (m_i,):
                raise ValueError("sigmas[i] must match len(reports[i].z)")
            if not (np.isfinite(zi).all() and np.isfinite(Ji).all() and np.isfinite(si).all()):
                raise ValueError("Report measurements, Jacobians, and sigmas must be finite")
            if not np.all(si > 0.0):
                raise ValueError("sigmas must be strictly positive")
            if Ji.shape[1] < dim:
                Hi = np.zeros((m_i, dim), dtype=np.float64)
                Hi[:, : Ji.shape[1]] = Ji
            else:
                Hi = Ji.copy()
            H_list.append(Hi)
            z_list.append(zi.copy())
            r_diag_list.append(si * si)
            z2_list[i] = float(np.dot(zi, zi))
            by_m.setdefault(m_i, []).append(i)

        grouped_rows: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for m_val, idxs in by_m.items():
            idx_m = np.asarray(idxs, dtype=np.int64)
            Hm = np.stack([H_list[i] for i in idxs], axis=0)
            zm = np.stack([z_list[i] for i in idxs], axis=0)
            rm = np.stack([r_diag_list[i] for i in idxs], axis=0)
            log_det_r = np.log(rm).sum(axis=1)
            z2m = z2_list[idx_m]
            grouped_rows.append((m_val, idx_m, Hm, zm, rm, log_det_r, z2m))

    # Order-independent equal-time binning and time anchor
    t_bins, bin_idx = np.unique(times, return_inverse=True)
    n_bins = len(t_bins)
    t_anchor = min(0.0, float(t_bins[0]))
    t_eff = t_bins - t_anchor

    # One-shot analytical Singer/OU marginals and forward/reverse kernels
    tau_f = float(motion.tau)
    acc_f = float(motion.acceleration_sigma)
    eye6 = np.eye(dim, dtype=np.float64)

    F_marg, Q_marg = singer_fq_batch(t_eff, tau_f, acc_f)
    F_marg_T = np.swapaxes(F_marg, -1, -2)
    p0_diag = np.diag(P0)
    if np.array_equal(P0, np.diag(p0_diag)):
        Sigma = (F_marg * p0_diag[None, None, :]) @ F_marg_T + Q_marg
    else:
        Sigma = F_marg @ P0 @ F_marg_T + Q_marg
    Sigma = 0.5 * (Sigma + np.swapaxes(Sigma, -1, -2))

    if n_bins > 1:
        dts_adj = np.diff(t_eff)
        F_adj, Q_adj = singer_fq_batch(dts_adj, tau_f, acc_f)
        F_adj_T = np.ascontiguousarray(np.swapaxes(F_adj, -1, -2))
        cross = Sigma[:-1] @ F_adj_T
        A_rev = np.swapaxes(
            np.linalg.solve(Sigma[1:], np.swapaxes(cross, -1, -2)),
            -1,
            -2,
        )
        A_rev_T = np.ascontiguousarray(np.swapaxes(A_rev, -1, -2))
        res = eye6[None, :, :] - A_rev @ F_adj
        W_rev = (
            res @ Sigma[:-1] @ np.swapaxes(res, -1, -2)
            + A_rev @ Q_adj @ A_rev_T
        )
        W_rev = 0.5 * (W_rev + np.swapaxes(W_rev, -1, -2))

    # Build CSR bin-update index sorted by (bin_idx, active_slot)
    nz_rep, nz_slot = np.nonzero(Wa)
    nz_bin = bin_idx[nz_rep]
    csr_order = np.lexsort((nz_slot, nz_bin))
    upd_rep = nz_rep[csr_order]
    upd_slot = nz_slot[csr_order]
    upd_w = Wa[upd_rep, upd_slot]
    upd_bin = nz_bin[csr_order]
    bin_counts = np.bincount(upd_bin, minlength=n_bins)
    upd_starts = np.empty(n_bins + 1, dtype=np.int64)
    upd_starts[0] = 0
    np.cumsum(bin_counts, out=upd_starts[1:])

    log_prior_odds = (
        np.log(contamination) - np.log1p(-contamination)
        if contamination > 0.0
        else None
    )
    log_ref = 2.0 * np.log(clutter_scale)
    inv_ref_var = 1.0 / (clutter_scale * clutter_scale)

    # Preallocate state stores and scratch buffers
    xf_store = np.empty((n_bins, n_active, dim), dtype=np.float64)
    Pf_store = np.empty((n_bins, n_active, dim, dim), dtype=np.float64)
    ok_f_store = np.empty((n_bins, n_active), dtype=bool)

    xb_store = np.empty((n_bins, n_active, dim), dtype=np.float64)
    Pb_store = np.empty((n_bins, n_active, dim, dim), dtype=np.float64)
    ok_b_store = np.empty((n_bins, n_active), dtype=bool)

    buf_x = np.empty((n_active, dim), dtype=np.float64)
    buf_P1 = np.empty((n_active, dim, dim), dtype=np.float64)
    buf_P2 = np.empty((n_active, dim, dim), dtype=np.float64)

    # Forward sweep (pre-bin save -> commutative update -> predict)
    x = np.zeros((n_active, dim), dtype=np.float64)
    P = np.broadcast_to(Sigma[0], (n_active, dim, dim)).copy()
    cnt = np.zeros(n_active, dtype=np.int64)
    pi_f_sum = np.zeros(n_active, dtype=np.float64)
    pi_f_wsum = np.zeros(n_active, dtype=np.float64)

    for b in range(n_bins):
        xf_store[b] = x
        Pf_store[b] = P
        ok_f_store[b] = cnt > 0

        s0 = int(upd_starts[b])
        s1 = int(upd_starts[b + 1])
        if s0 < s1:
            if all_scalar:
                _update_bin_scalar(
                    x, P, cnt, pi_f_sum, pi_f_wsum,
                    upd_rep[s0:s1], upd_slot[s0:s1], upd_w[s0:s1],
                    H_all, z_all, z2_all, r_all,
                    contamination, log_prior_odds, log_ref, inv_ref_var, eye6,
                    robust_df,
                )
            else:
                _update_bin_general(
                    x, P, cnt, pi_f_sum, pi_f_wsum,
                    upd_rep[s0:s1], upd_slot[s0:s1], upd_w[s0:s1],
                    H_list, z_list, z2_list, r_diag_list,
                    contamination, log_prior_odds, log_ref, inv_ref_var, eye6,
                    robust_df,
                )

        if b < n_bins - 1:
            np.matmul(x, F_adj_T[b], out=buf_x)
            x[:] = buf_x
            np.matmul(F_adj[b], P, out=buf_P1)
            np.matmul(buf_P1, F_adj_T[b], out=buf_P2)
            np.add(buf_P2, Q_adj[b], out=P)
            np.add(P, np.swapaxes(P, -1, -2), out=buf_P1)
            np.multiply(buf_P1, 0.5, out=P)

    # Backward sweep (pre-bin save -> commutative update -> reverse-predict)
    x[:] = 0.0
    P[:] = Sigma[n_bins - 1]
    cnt[:] = 0
    pi_b_sum = np.zeros(n_active, dtype=np.float64)
    pi_b_wsum = np.zeros(n_active, dtype=np.float64)

    for b in range(n_bins - 1, -1, -1):
        xb_store[b] = x
        Pb_store[b] = P
        ok_b_store[b] = cnt > 0

        s0 = int(upd_starts[b])
        s1 = int(upd_starts[b + 1])
        if s0 < s1:
            if all_scalar:
                _update_bin_scalar(
                    x, P, cnt, pi_b_sum, pi_b_wsum,
                    upd_rep[s0:s1], upd_slot[s0:s1], upd_w[s0:s1],
                    H_all, z_all, z2_all, r_all,
                    contamination, log_prior_odds, log_ref, inv_ref_var, eye6,
                    robust_df,
                )
            else:
                _update_bin_general(
                    x, P, cnt, pi_b_sum, pi_b_wsum,
                    upd_rep[s0:s1], upd_slot[s0:s1], upd_w[s0:s1],
                    H_list, z_list, z2_list, r_diag_list,
                    contamination, log_prior_odds, log_ref, inv_ref_var, eye6,
                    robust_df,
                )

        if b > 0:
            step = b - 1
            np.matmul(x, A_rev_T[step], out=buf_x)
            x[:] = buf_x
            np.matmul(A_rev[step], P, out=buf_P1)
            np.matmul(buf_P1, A_rev_T[step], out=buf_P2)
            np.add(buf_P2, W_rev[step], out=P)
            np.add(P, np.swapaxes(P, -1, -2), out=buf_P1)
            np.multiply(buf_P1, 0.5, out=P)

    # Vectorized Fraser-Potter Two-Filter LOO-RTS fusion + two-stage Cholesky PSD guard
    ok_s_store = ok_f_store | ok_b_store
    both_mask = ok_f_store & ok_b_store
    xs_store = np.where(ok_f_store[..., None], xf_store, xb_store)
    Ps_store = np.where(ok_f_store[..., None, None], Pf_store, Pb_store)
    d2_fb_bin = np.zeros((n_bins, n_active), dtype=np.float64)

    b_idx, a_idx = np.nonzero(both_mask)
    if len(b_idx) > 0:
        inv_Sig = np.linalg.inv(Sigma)
        xf_b = xf_store[b_idx, a_idx]
        Pf_b = Pf_store[b_idx, a_idx]
        xb_b = xb_store[b_idx, a_idx]
        Pb_b = Pb_store[b_idx, a_idx]

        iPf = np.linalg.inv(Pf_b)
        iPb = np.linalg.inv(Pb_b)
        Lam = iPf + iPb - inv_Sig[b_idx]
        Lam = 0.5 * (Lam + np.swapaxes(Lam, -1, -2))
        eta = np.einsum("nij,nj->ni", iPf, xf_b) + np.einsum("nij,nj->ni", iPb, xb_b)

        try:
            np.linalg.cholesky(Lam)
            pd = np.ones(len(b_idx), dtype=bool)
        except np.linalg.LinAlgError:
            _, pd = _batch_cholesky_6x6_safe(Lam, eps=1e-12)

        Ps_cand = np.zeros_like(Lam)
        xs_cand = np.zeros_like(eta)
        if np.any(pd):
            if pd.all():
                Ps_pd = np.linalg.inv(Lam)
                Ps_pd = 0.5 * (Ps_pd + np.swapaxes(Ps_pd, -1, -2))
                xs_pd = np.einsum("nij,nj->ni", Ps_pd, eta)
                Ps_cand = Ps_pd
                xs_cand = xs_pd
            else:
                Ps_pd = np.linalg.inv(Lam[pd])
                Ps_pd = 0.5 * (Ps_pd + np.swapaxes(Ps_pd, -1, -2))
                xs_pd = np.einsum("nij,nj->ni", Ps_pd, eta[pd])
                Ps_cand[pd] = Ps_pd
                xs_cand[pd] = xs_pd

        tr_f = np.einsum("nii->n", Pf_b)
        tr_b = np.einsum("nii->n", Pb_b)
        tr_s = np.einsum("nii->n", Ps_cand)
        diag_pos = (np.diagonal(Ps_cand, axis1=-2, axis2=-1) > 0.0).all(axis=-1)
        good = (
            pd
            & np.isfinite(Ps_cand).all(axis=(-1, -2))
            & np.isfinite(xs_cand).all(axis=-1)
            & diag_pos
            & (tr_s > 0.0)
            & (tr_s <= 1.05 * np.minimum(tr_f, tr_b))
        )

        if good.all():
            xs_store[b_idx, a_idx] = xs_cand
            Ps_store[b_idx, a_idx] = Ps_cand
        else:
            use_f = tr_f <= tr_b
            fb_x = np.where(use_f[:, None], xf_b, xb_b)
            fb_P = np.where(use_f[:, None, None], Pf_b, Pb_b)
            xs_store[b_idx, a_idx] = np.where(good[:, None], xs_cand, fb_x)
            Ps_store[b_idx, a_idx] = np.where(good[:, None, None], Ps_cand, fb_P)

        # Forward-backward seam divergence d^2_fb
        dx = xf_b - xb_b
        P_sum = Pf_b + Pb_b
        P_sum = 0.5 * (P_sum + np.swapaxes(P_sum, -1, -2))
        diag6 = np.arange(dim)
        P_sum[:, diag6, diag6] += 1e-12
        sol_dx = np.linalg.solve(P_sum, dx[..., None])[..., 0]
        d2_fb_bin[b_idx, a_idx] = np.maximum(0.0, np.einsum("ni,ni->n", dx, sol_dx))

    # Hoisted vectorized scoring for all 3 directions (fwd, bwd, LOO-smoothed)
    if all_scalar:
        llr_f_a, nis_f_a, unc_f_a, ok_f_a = _score_scalar_direction(
            H_all, z_all, z2_all, r_all, xf_store, Pf_store, ok_f_store, bin_idx, log_ref, inv_ref_var
        )
        llr_b_a, nis_b_a, unc_b_a, ok_b_a = _score_scalar_direction(
            H_all, z_all, z2_all, r_all, xb_store, Pb_store, ok_b_store, bin_idx, log_ref, inv_ref_var
        )
        llr_s_a, nis_s_a, unc_s_a, ok_s_a = _score_scalar_direction(
            H_all, z_all, z2_all, r_all, xs_store, Ps_store, ok_s_store, bin_idx, log_ref, inv_ref_var
        )
    else:
        llr_f_a, nis_f_a, unc_f_a, ok_f_a = _score_general_direction(
            n_reports, n_active, grouped_rows, xf_store, Pf_store, ok_f_store, bin_idx, log_ref, inv_ref_var
        )
        llr_b_a, nis_b_a, unc_b_a, ok_b_a = _score_general_direction(
            n_reports, n_active, grouped_rows, xb_store, Pb_store, ok_b_store, bin_idx, log_ref, inv_ref_var
        )
        llr_s_a, nis_s_a, unc_s_a, ok_s_a = _score_general_direction(
            n_reports, n_active, grouped_rows, xs_store, Ps_store, ok_s_store, bin_idx, log_ref, inv_ref_var
        )

    d2_fb_a = d2_fb_bin[bin_idx]

    # Scatter active slots back to full [N, K] raw diagnostic arrays
    res_out = _empty_result(n_reports, num_slots)
    llr_f = res_out["llr_f"]
    nis_f = res_out["nis_f"]
    unc_f = res_out["unc_f"]
    ok_f = res_out["ok_f"]
    llr_b = res_out["llr_b"]
    nis_b = res_out["nis_b"]
    unc_b = res_out["unc_b"]
    ok_b = res_out["ok_b"]
    llr_s = res_out["llr_s"]
    nis_s = res_out["nis_s"]
    unc_s = res_out["unc_s"]
    ok_s = res_out["ok_s"]
    d2_fb = res_out["d2_fb"]

    llr_f[:, active_slots] = llr_f_a
    nis_f[:, active_slots] = nis_f_a
    unc_f[:, active_slots] = unc_f_a
    ok_f[:, active_slots] = ok_f_a
    llr_b[:, active_slots] = llr_b_a
    nis_b[:, active_slots] = nis_b_a
    unc_b[:, active_slots] = unc_b_a
    ok_b[:, active_slots] = ok_b_a
    llr_s[:, active_slots] = llr_s_a
    nis_s[:, active_slots] = nis_s_a
    unc_s[:, active_slots] = unc_s_a
    ok_s[:, active_slots] = ok_s_a
    d2_fb[:, active_slots] = d2_fb_a

    # Assemble E_pair [N, K, 16] (float32)
    E_pair = res_out["E_pair"]
    both_rep = ok_f & ok_b
    E_pair[:, :, 0] = np.where(ok_f, _c_llr(llr_f), 0.0)
    E_pair[:, :, 1] = np.where(ok_f, _c_nis(nis_f), 0.0)
    E_pair[:, :, 2] = np.where(ok_f, _c_unc(unc_f), 0.0)
    E_pair[:, :, 3] = ok_f.astype(np.float32)

    E_pair[:, :, 4] = np.where(ok_b, _c_llr(llr_b), 0.0)
    E_pair[:, :, 5] = np.where(ok_b, _c_nis(nis_b), 0.0)
    E_pair[:, :, 6] = np.where(ok_b, _c_unc(unc_b), 0.0)
    E_pair[:, :, 7] = ok_b.astype(np.float32)

    E_pair[:, :, 8] = np.where(ok_s, _c_llr(llr_s), 0.0)
    E_pair[:, :, 9] = np.where(ok_s, _c_nis(nis_s), 0.0)
    E_pair[:, :, 10] = np.where(ok_s, _c_unc(unc_s), 0.0)
    E_pair[:, :, 11] = ok_s.astype(np.float32)

    E_pair[:, :, 12] = np.where(both_rep, _c_llr(llr_f - llr_b), 0.0)
    E_pair[:, :, 13] = np.where(both_rep, _c_d2(d2_fb), 0.0)

    # Channel 14: rival_margin (strictly slot-permutation equivariant even on exact ties)
    if num_slots >= 2:
        masked = np.where(ok_s, llr_s, -np.inf)
        rows = np.arange(n_reports)
        top1_idx = np.argmax(masked, axis=1)
        top1_val = masked[rows, top1_idx]
        masked_no_top1 = masked.copy()
        masked_no_top1[rows, top1_idx] = -np.inf
        top2_val = masked_no_top1.max(axis=1)
        is_top1 = np.arange(num_slots)[None, :] == top1_idx[:, None]
        best_other = np.where(is_top1, top2_val[:, None], top1_val[:, None])
        has_other = np.isfinite(best_other)
        valid_rival = ok_s & has_other
        diff_rival = np.where(valid_rival, llr_s - best_other, 0.0)
        E_pair[:, :, 14] = np.where(valid_rival, _c_llr(diff_rival), 0.0)

    # Channel 15: own_gain relative to unique-argmax incumbent
    own_ok = np.zeros(n_reports, dtype=bool)
    own_llr = np.zeros(n_reports, dtype=np.float64)
    is_track_own = (k_own >= 0) & (k_own < num_slots)
    if np.any(is_track_own):
        r_t = np.flatnonzero(is_track_own)
        k_t = k_own[r_t]
        ok_t = ok_s[r_t, k_t]
        own_ok[r_t] = ok_t
        own_llr[r_t] = np.where(ok_t, llr_s[r_t, k_t], 0.0)
    is_clut_own = k_own == num_slots
    if np.any(is_clut_own):
        own_ok[is_clut_own] = True
        own_llr[is_clut_own] = 0.0
    valid_gain = ok_s & own_ok[:, None]
    E_pair[:, :, 15] = np.where(valid_gain, _c_llr(llr_s - own_llr[:, None]), 0.0)

    # Assemble E_slot [K, 6], E_slot_kin [K, 2], and E_slot_dir [K, 6] (float32)
    E_slot = res_out["E_slot"]
    E_slot_kin = res_out["E_slot_kin"]
    E_slot_dir = res_out["E_slot_dir"]
    vel_ref = float(np.sqrt(max(float(Sigma[0, 2, 2]), 1e-8)))
    acc_ref = float(np.sqrt(max(float(Sigma[0, 4, 4]), 1e-8)))
    t_scene = float(t_bins[-1] - t_bins[0])
    t_first = np.empty(n_active, dtype=np.float64)
    t_last = np.empty(n_active, dtype=np.float64)

    for a in range(n_active):
        k = int(active_slots[a])
        w_col = Wa[:, a]
        pos_w = w_col > 0.0
        eff_cnt = float(w_col.sum())
        t_col = times[pos_w]
        t_first[a] = float(t_col.min())
        t_last[a] = float(t_col.max())

        E_slot[k, 0] = 1.0
        E_slot[k, 1] = np.float32(np.log1p(eff_cnt) / 5.0)
        pi_f_mean = pi_f_sum[a] / max(pi_f_wsum[a], 1e-9) if eff_cnt > 0.0 else 0.0
        pi_b_mean = pi_b_sum[a] / max(pi_b_wsum[a], 1e-9) if eff_cnt > 0.0 else 0.0
        mean_pi = 0.5 * (pi_f_mean + pi_b_mean)
        E_slot[k, 2] = np.float32(np.clip(mean_pi, 0.0, 1.0))
        E_slot_dir[k, 2] = np.float32(np.clip(pi_f_mean, 0.0, 1.0))
        E_slot_dir[k, 3] = np.float32(np.clip(pi_b_mean, 0.0, 1.0))

        m_own = pos_w & ok_s_a[:, a]
        if np.any(m_own):
            med_nis = float(np.median(nis_s_a[m_own, a]))
            E_slot[k, 3] = np.float32(np.log1p(np.clip(med_nis, 0.0, 1e6)) / 3.0)

        m_own_f = pos_w & ok_f_a[:, a]
        if np.any(m_own_f):
            E_slot_dir[k, 0] = np.float32(_c_nis(float(np.median(nis_f_a[m_own_f, a]))))
            E_slot_dir[k, 4] = np.float32(_c_llr(float(np.median(llr_f_a[m_own_f, a]))))

        m_own_b = pos_w & ok_b_a[:, a]
        if np.any(m_own_b):
            E_slot_dir[k, 1] = np.float32(_c_nis(float(np.median(nis_b_a[m_own_b, a]))))
            E_slot_dir[k, 5] = np.float32(_c_llr(float(np.median(llr_b_a[m_own_b, a]))))

        both_a = ok_f_store[:, a] & ok_b_store[:, a]
        if np.any(both_a):
            med_d2 = float(np.median(d2_fb_bin[both_a, a]))
            E_slot[k, 4] = np.float32(np.log1p(np.clip(med_d2, 0.0, 1e6)) / 4.0)

        if t_scene > 1e-9:
            E_slot[k, 5] = np.float32(np.clip((t_last[a] - t_first[a]) / t_scene, 0.0, 1.0))

        in_span = ok_s_store[:, a] & (t_bins >= t_first[a] - 1e-9) & (t_bins <= t_last[a] + 1e-9)
        if np.any(in_span):
            xs_a = xs_store[in_span, a]
            rms_v = float(np.sqrt(np.mean(xs_a[:, 2] ** 2 + xs_a[:, 3] ** 2)))
            rms_a = float(np.sqrt(np.mean(xs_a[:, 4] ** 2 + xs_a[:, 5] ** 2)))
            E_slot_kin[k, 0] = np.float32(np.log1p(min(rms_a / acc_ref, 1e6)) / 2.0)
            E_slot_kin[k, 1] = np.float32(np.log1p(min(rms_v / vel_ref, 1e6)) / 2.0)

    # Assemble E_ss [K, K, 4] (float32) on evenly spaced canonical bin grid (<= 64 bins)
    E_ss = res_out["E_ss"]
    ss_idx = np.unique(np.linspace(0, n_bins - 1, min(n_bins, 64), dtype=int))
    t_ss = t_bins[ss_idx]
    t_min_sc = float(t_bins[0])
    t_span_sc = max(1e-9, float(t_bins[-1] - t_min_sc))
    seam_ss = (t_ss - t_min_sc) >= 0.18 * t_span_sc

    env_s = (t_ss[:, None] >= (t_first[None, :] - tau_f)) & (t_ss[:, None] <= (t_last[None, :] + tau_f))
    env_f = t_ss[:, None] <= (t_last[None, :] + 2.0 * tau_f)
    env_b = t_ss[:, None] >= (t_first[None, :] - 2.0 * tau_f)

    # Channel 0: smooth_match (symmetric, diagonal = 1.0 for active slots)
    E_ss[active_slots, active_slots, 0] = 1.0
    if n_active >= 2:
        xs_ss = xs_store[ss_idx]
        Ps_ss = Ps_store[ss_idx]
        ok_s_ss = ok_s_store[ss_idx] & env_s
        p1, p2 = np.triu_indices(n_active, k=1)
        valid0 = ok_s_ss[:, p1] & ok_s_ss[:, p2]
        vb0, vp0 = np.nonzero(valid0)
        if len(vb0) > 0:
            a1 = p1[vp0]
            a2 = p2[vp0]
            dx0 = xs_ss[vb0, a1] - xs_ss[vb0, a2]
            Psum0 = Ps_ss[vb0, a1] + Ps_ss[vb0, a2]
            Psum0 = 0.5 * (Psum0 + np.swapaxes(Psum0, -1, -2))
            diag6 = np.arange(dim)
            Psum0[:, diag6, diag6] += 1e-12
            sol0 = np.linalg.solve(Psum0, dx0[..., None])[..., 0]
            d2_0 = np.maximum(0.0, np.einsum("ni,ni->n", dx0, sol0))

            order0 = np.argsort(vp0, kind="mergesort")
            vp_s = vp0[order0]
            d2_s = d2_0[order0]
            uniq_p, starts = np.unique(vp_s, return_index=True)
            ends = np.append(starts[1:], len(vp_s))
            for u_p, st, en in zip(uniq_p, starts, ends):
                med_d2 = float(np.median(d2_s[st:en]))
                sim_val = np.float32(1.0 / (1.0 + min(med_d2, 1e6) / 12.0))
                k1 = int(active_slots[p1[u_p]])
                k2 = int(active_slots[p2[u_p]])
                E_ss[k1, k2, 0] = sim_val
                E_ss[k2, k1, 0] = sim_val

    # Channel 1: fwd_to_bwd_stitch & Channel 2: exact transpose bwd_to_fwd_stitch
    # Evaluated with median over interior seam (t - t0 >= 0.18*span) to avoid t=0 spawn-knot saturation.
    both_ss = ok_f_store[ss_idx] & ok_b_store[ss_idx]
    d2_ss = d2_fb_bin[ss_idx]
    for a in range(n_active):
        both_seam = both_ss[:, a] & seam_ss
        use_mask = both_seam if np.any(both_seam) else both_ss[:, a]
        if np.any(use_mask):
            med_d2 = float(np.median(d2_ss[use_mask, a]))
            k = int(active_slots[a])
            E_ss[k, k, 1] = np.float32(1.0 / (1.0 + min(med_d2, 1e6) / 12.0))

    if n_active >= 2:
        xf_ss = xf_store[ss_idx]
        Pf_ss = Pf_store[ss_idx]
        xb_ss = xb_store[ss_idx]
        Pb_ss = Pb_store[ss_idx]
        ok_f_ss = ok_f_store[ss_idx] & env_f
        ok_b_ss = ok_b_store[ss_idx] & env_b
        g1, g2 = np.nonzero(~np.eye(n_active, dtype=bool))
        valid1 = ok_f_ss[:, g1] & ok_b_ss[:, g2]
        valid1_seam = valid1 & seam_ss[:, None]
        has_seam = np.any(valid1_seam, axis=0)
        valid1_use = np.where(has_seam[None, :], valid1_seam, valid1)
        vb1, vp1 = np.nonzero(valid1_use)
        if len(vb1) > 0:
            a1 = g1[vp1]
            a2 = g2[vp1]
            dx1 = xf_ss[vb1, a1] - xb_ss[vb1, a2]
            Psum1 = Pf_ss[vb1, a1] + Pb_ss[vb1, a2]
            Psum1 = 0.5 * (Psum1 + np.swapaxes(Psum1, -1, -2))
            diag6 = np.arange(dim)
            Psum1[:, diag6, diag6] += 1e-12
            sol1 = np.linalg.solve(Psum1, dx1[..., None])[..., 0]
            d2_1 = np.maximum(0.0, np.einsum("ni,ni->n", dx1, sol1))

            order1 = np.argsort(vp1, kind="mergesort")
            vp1_s = vp1[order1]
            d2_1_s = d2_1[order1]
            uniq_1, st1 = np.unique(vp1_s, return_index=True)
            en1 = np.append(st1[1:], len(vp1_s))
            for u_p, st, en in zip(uniq_1, st1, en1):
                med_d2 = float(np.median(d2_1_s[st:en]))
                E_ss[active_slots[g1[u_p]], active_slots[g2[u_p]], 1] = np.float32(
                    1.0 / (1.0 + min(med_d2, 1e6) / 12.0)
                )

    E_ss[:, :, 2] = E_ss[:, :, 1].T

    # Channel 3: exact continuous interval IoU
    inter = np.maximum(
        0.0,
        np.minimum(t_last[:, None], t_last[None, :]) - np.maximum(t_first[:, None], t_first[None, :]),
    )
    union = np.maximum(t_last[:, None], t_last[None, :]) - np.minimum(t_first[:, None], t_first[None, :])
    iou = np.where(union > 1e-9, inter / np.maximum(union, 1e-9), 1.0).astype(np.float32)
    E_ss[np.ix_(active_slots, active_slots, [3])] = iou[:, :, None]

    return res_out
