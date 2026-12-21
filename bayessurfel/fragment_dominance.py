"""Exact INT32 shared-nuisance geometric dominance solver (Innovation I).

Solves D(g, h) = min_{u in U} [L(h, u) - L(g, u)] in O(M^2 [C*R*B log B + C*Q^2]) exact integer arithmetic.
Strictly NumPy/SciPy/stdlib only (no torch, cv2, CUDA, disk I/O, or tracker imports).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from bayessurfel.fragment_nuisance import (
    DEFAULT_Q_BUDGET,
    DEFAULT_S_MAX_TICKS,
    DEFAULT_SIGMA_TICKS,
    DEFAULT_TAU_TICKS,
    LOCAL_MAX_Q,
    WEIGHT_DENOM,
    block_loss_ticks,
)


def exact_block_min_diff_ticks(
    z_h_tick: int,
    z_g_tick: int,
    z_obs_tick: int,
    *,
    tau_ticks: int = DEFAULT_TAU_TICKS,
    sigma_ticks: int = DEFAULT_SIGMA_TICKS,
    s_max_ticks: int = DEFAULT_S_MAX_TICKS,
    local_max_q: int = LOCAL_MAX_Q,
) -> int:
    """Exact minimum of [ell_h(0, T, s) - ell_g(0, T, s)] over s in [-s_max_ticks, +s_max_ticks]."""
    dh = int(z_h_tick) - int(z_obs_tick)
    dg = int(z_g_tick) - int(z_obs_tick)
    sm = int(s_max_ticks)
    ts = int(tau_ticks) + int(sigma_ticks)
    cands = (
        -sm, sm,
        dh - tau_ticks, dh + tau_ticks, dh - ts, dh + ts,
        dg - tau_ticks, dg + tau_ticks, dg - ts, dg + ts,
    )
    pts = sorted({min(sm, max(-sm, c)) for c in cands})
    arr = np.asarray(pts, dtype=np.int64)
    lh = block_loss_ticks(z_h_tick, z_obs_tick, arr, tau_ticks=tau_ticks, sigma_ticks=sigma_ticks, local_max_q=local_max_q)
    lg = block_loss_ticks(z_g_tick, z_obs_tick, arr, tau_ticks=tau_ticks, sigma_ticks=sigma_ticks, local_max_q=local_max_q)
    return int(np.min(lh - lg))


def rep_budget_curve_int32(
    base_diffs: np.ndarray,
    occl_savings: np.ndarray,
    Q: int,
) -> np.ndarray:
    """Exact F_cr(j) for j=0..Q using exchange argument (sort unit-cost savings descending)."""
    b_arr = np.asarray(base_diffs, dtype=np.int64)
    v_arr = np.asarray(occl_savings, dtype=np.int64)
    base_sum = int(b_arr.sum())
    if np.any(v_arr < 0):
        raise ValueError("Occlusion savings must be non-negative")
    v_sorted = np.sort(v_arr)[::-1]
    curve = np.empty(Q + 1, dtype=np.int64)
    curve[0] = base_sum
    acc = 0
    for j in range(1, Q + 1):
        if j - 1 < v_sorted.size:
            acc += int(v_sorted[j - 1])
        curve[j] = base_sum - acc
    return curve


def dual_budget_check(base_diffs: np.ndarray, occl_savings: np.ndarray, Q: int) -> int:
    """Exact Lagrangian dual check: sum(base) - min_{lambda>=0} [Q*lambda + sum max(v_b - lambda, 0)]."""
    b_arr = np.asarray(base_diffs, dtype=np.int64)
    v_arr = np.maximum(0, np.asarray(occl_savings, dtype=np.int64))
    lams = np.unique(np.concatenate(([0], v_arr)))
    vals = Q * lams + np.sum(np.maximum(0, v_arr[None, :] - lams[:, None]), axis=1)
    max_saving = int(np.min(vals))
    return int(b_arr.sum()) - max_saving


def cluster_budget_dp_int32(cluster_rep_curves: Sequence[Sequence[np.ndarray]], Q: int) -> int:
    """Exact global budget DP over clusters with consistent rep choice F_c(j) = min_{r in R_c} F_cr(j)."""
    if not cluster_rep_curves:
        return 0
    dp_prev = np.zeros(Q + 1, dtype=np.int64)
    for c_idx, rep_curves in enumerate(cluster_rep_curves):
        if not rep_curves:
            continue
        f_c = np.min(np.stack([np.asarray(rc, dtype=np.int64) for rc in rep_curves], axis=0), axis=0)
        if c_idx == 0:
            dp_prev = np.minimum.accumulate(f_c)
        else:
            dp_cur = np.empty(Q + 1, dtype=np.int64)
            for q in range(Q + 1):
                dp_cur[q] = int(np.min(dp_prev[:q + 1] + f_c[q::-1]))
            dp_prev = dp_cur
    val = int(dp_prev[Q])
    if val < -(2**31) or val >= 2**31:
        raise OverflowError(f"INT32 DP overflow: {val}")
    return int(np.int32(val))


def pairwise_dominance_from_blocks(
    z_cand_ticks: np.ndarray,
    z_obs_ticks: np.ndarray,
    weights: np.ndarray,
    allow_track: np.ndarray,
    allow_occ: np.ndarray,
    allow_abstain: np.ndarray | None = None,
    *,
    Q: int = DEFAULT_Q_BUDGET,
    tau_ticks: int = DEFAULT_TAU_TICKS,
    sigma_ticks: int = DEFAULT_SIGMA_TICKS,
    s_max_ticks: int = DEFAULT_S_MAX_TICKS,
    local_max_q: int = LOCAL_MAX_Q,
    denom: int = WEIGHT_DENOM,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact pairwise dominance matrix D[g, h] and worst-case margin m[h] (integer units)."""
    zc = np.asarray(z_cand_ticks, dtype=np.int64)
    zo = np.asarray(z_obs_ticks, dtype=np.int64)
    w = np.asarray(weights, dtype=np.int64)
    at = np.asarray(allow_track, dtype=bool)
    ao = np.asarray(allow_occ, dtype=bool)
    aa = np.zeros_like(at, dtype=bool) if allow_abstain is None else np.asarray(allow_abstain, dtype=bool)

    M, C, R, B = zc.shape
    D = np.zeros((M, M), dtype=np.int32)
    for g in range(M):
        for h in range(M):
            if g == h:
                D[g, h] = 0
                continue
            cluster_curves: list[list[np.ndarray]] = []
            for c in range(C):
                rep_curves: list[np.ndarray] = []
                for r in range(R):
                    if int(w[c, r].sum()) == 0:
                        continue
                    base = np.zeros(B, dtype=np.int64)
                    sav = np.zeros(B, dtype=np.int64)
                    for b in range(B):
                        wb = int(w[c, r, b])
                        if wb == 0:
                            continue
                        if at[c, r, b]:
                            dt = wb * exact_block_min_diff_ticks(
                                int(zc[h, c, r, b]), int(zc[g, c, r, b]), int(zo[c, r, b]),
                                tau_ticks=tau_ticks, sigma_ticks=sigma_ticks,
                                s_max_ticks=s_max_ticks, local_max_q=local_max_q,
                            )
                            b0 = min(dt, 0) if aa[c, r, b] else dt
                        elif aa[c, r, b]:
                            b0 = 0
                        else:
                            b0 = 0
                        base[b] = b0
                        if ao[c, r, b] and b0 > 0:
                            sav[b] = b0
                    rep_curves.append(rep_budget_curve_int32(base, sav, Q))
                if rep_curves:
                    cluster_curves.append(rep_curves)
            D[g, h] = np.int32(cluster_budget_dp_int32(cluster_curves, Q))

    m = np.max(D, axis=0)
    return D, m


def survivor_set(margins: np.ndarray, eta: float | int) -> np.ndarray:
    """Exact survivor set S_eta = {h : m_h <= eta} (boundary m_h == eta SURVIVES)."""
    return np.flatnonzero(np.asarray(margins) <= eta)


def check_dominance_invariants(D: np.ndarray, eta: float | int = 0) -> dict[str, bool]:
    """Check core invariants: D(h,h)=0, superadditivity, acyclic positive dominance, nonempty S_eta."""
    Dm = np.asarray(D, dtype=np.int64)
    M = Dm.shape[0]
    diag_ok = bool(np.all(np.diag(Dm) == 0))
    super_ok = True
    for i in range(M):
        for j in range(M):
            for k in range(M):
                if Dm[i, k] < Dm[i, j] + Dm[j, k]:
                    super_ok = False
                    break
    adj = [[j for j in range(M) if i != j and Dm[i, j] > 0] for i in range(M)]
    indeg = [sum(1 for i in range(M) if j in adj[i]) for j in range(M)]
    q = [i for i in range(M) if indeg[i] == 0]
    seen = 0
    while q:
        u = q.pop()
        seen += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    acyclic_ok = (seen == M)
    margins = np.max(Dm, axis=0)
    nonempty_ok = len(survivor_set(margins, max(0, eta))) >= 1
    return {
        "diag_zero": diag_ok,
        "superadditive": super_ok,
        "acyclic_positive_dominance": acyclic_ok,
        "nonempty_survivors": nonempty_ok,
        "all_passed": diag_ok and super_ok and acyclic_ok and nonempty_ok,
    }
