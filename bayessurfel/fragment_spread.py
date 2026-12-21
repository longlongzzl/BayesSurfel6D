"""Ambiguity-bounded patch-level spread & exact critical patch threshold (Innovation III).

Strictly NumPy/SciPy/stdlib only (no torch, cv2, CUDA, disk I/O, or tracker imports).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _inv_se3(T: np.ndarray) -> np.ndarray:
    Tm = np.asarray(T, dtype=np.float64)
    out = np.eye(4, dtype=np.float64)
    Rt = Tm[:3, :3].T
    out[:3, :3] = Rt
    out[:3, 3] = -Rt @ Tm[:3, 3]
    return out


def obb_corners(center: np.ndarray, axes: np.ndarray, half_extents: np.ndarray) -> np.ndarray:
    """Return the 8 world-space corners of an oriented bounding box (8, 3)."""
    c = np.asarray(center, dtype=np.float64).reshape(3)
    R = np.asarray(axes, dtype=np.float64).reshape(3, 3)
    h = np.asarray(half_extents, dtype=np.float64).reshape(3)
    signs = np.array([
        [-1, -1, -1], [-1, -1, +1], [-1, +1, -1], [-1, +1, +1],
        [+1, -1, -1], [+1, -1, +1], [+1, +1, -1], [+1, +1, +1],
    ], dtype=np.float64)
    return c[None, :] + (signs * h[None, :]) @ R.T


def patch_spread_obb(T_h: np.ndarray, T_g: np.ndarray, corners_8x3: np.ndarray) -> float:
    """Exact OBB patch spread s_B(h, g) = max_{y in B} ||T_h^{-1} y - T_g^{-1} y||_2 via 8 corners."""
    c = np.asarray(corners_8x3, dtype=np.float64)
    if c.shape != (8, 3):
        raise ValueError(f"Expected 8 OBB corners (8, 3), got {c.shape}")
    Th_inv = _inv_se3(T_h)
    Tg_inv = _inv_se3(T_g)
    ph = c @ Th_inv[:3, :3].T + Th_inv[:3, 3]
    pg = c @ Tg_inv[:3, :3].T + Tg_inv[:3, 3]
    return float(np.max(np.linalg.norm(ph - pg, axis=1)))


def patch_spread_sphere(T_h: np.ndarray, T_g: np.ndarray, center: np.ndarray, radius: float) -> float:
    """Exact closed-form sphere patch spread:
       s_B(h,g)^2 = (n^T q)^2 + (||q - n(n^T q)|| + 2 a |sin(theta/2)|)^2
    """
    a = float(radius)
    if a < 0.0:
        raise ValueError(f"Sphere radius must be >= 0, got {a}")
    c = np.asarray(center, dtype=np.float64).reshape(3)
    Th_inv = _inv_se3(T_h)
    Tg_inv = _inv_se3(T_g)
    ph = Th_inv[:3, :3] @ c + Th_inv[:3, 3]
    pg = Tg_inv[:3, :3] @ c + Tg_inv[:3, 3]
    q = ph - pg

    R_rel = Th_inv[:3, :3] @ Tg_inv[:3, :3].T
    tr = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-12 or a == 0.0:
        return float(np.linalg.norm(q))
    sin_half = abs(math.sin(0.5 * theta))

    skew_v = np.array([
        R_rel[2, 1] - R_rel[1, 2],
        R_rel[0, 2] - R_rel[2, 0],
        R_rel[1, 0] - R_rel[0, 1],
    ], dtype=np.float64)
    sn = float(np.linalg.norm(skew_v))
    if sn > 1e-9:
        n = skew_v / sn
    else:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (R_rel + R_rel.T))
        n = eigvecs[:, int(np.argmax(eigvals))]
        n = n / np.linalg.norm(n)

    q_par = float(np.dot(n, q))
    q_perp = float(np.linalg.norm(q - q_par * n))
    return float(math.sqrt(q_par * q_par + (q_perp + 2.0 * a * sin_half) ** 2))


def critical_patch_threshold(margins: np.ndarray, spread_matrix: np.ndarray, delta: float) -> float:
    """Exact critical patch threshold kappa_B(delta) = min_{s_B(h,g) > delta} max(m_h, m_g).

    Returns +inf if no pair has spread strictly > delta. Exact tie s_B(h,g) == delta is COMPATIBLE.
    """
    m = np.asarray(margins, dtype=np.float64)
    S = np.asarray(spread_matrix, dtype=np.float64)
    M = len(m)
    if S.shape != (M, M):
        raise ValueError(f"spread_matrix shape {S.shape} != ({M}, {M})")
    kappa = math.inf
    for h in range(M):
        for g in range(h + 1, M):
            if S[h, g] > delta:
                cand = max(float(m[h]), float(m[g]))
                if cand < kappa:
                    kappa = cand
    return kappa


def set_spread(survivor_indices: Sequence[int], spread_matrix: np.ndarray) -> float:
    """Patch spread over survivor set S: max_{h, g in S} s_B(h, g)."""
    idx = list(survivor_indices)
    if len(idx) <= 1:
        return 0.0
    S = np.asarray(spread_matrix, dtype=np.float64)
    best = 0.0
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            val = float(S[idx[i], idx[j]])
            if val > best:
                best = val
    return best


def robust_patch_write_allowed(eta: float, r: float, kappa: float) -> bool:
    """Necessary & sufficient robust write admissibility: eta + 2r < kappa_B(delta)."""
    return bool((float(eta) + 2.0 * float(r)) < float(kappa))


def coupled_separation_feasible(xi: float, rho: float, eta: float, kappa_star: float) -> dict[str, bool]:
    """Check xi + 2*rho <= eta < kappa*_B - 2*rho (feasible iff kappa*_B > xi + 4*rho)."""
    return {
        "feasible_interval": bool(float(kappa_star) > float(xi) + 4.0 * float(rho)),
        "retains_truth": bool(float(eta) >= float(xi) + 2.0 * float(rho)),
        "safe_patch_write": bool(float(eta) < float(kappa_star) - 2.0 * float(rho)),
        "both_satisfied": bool((float(xi) + 2.0 * float(rho) <= float(eta)) and (float(eta) < float(kappa_star) - 2.0 * float(rho))),
    }
