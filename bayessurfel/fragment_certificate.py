"""Simultaneous robust survivor expansion, quantization bound, and delta_post staging (Innovations II & III).

Strictly NumPy/SciPy/stdlib only (no torch, cv2, CUDA, disk I/O, or tracker imports).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from bayessurfel.fragment_nuisance import WEIGHT_DENOM


def margins_from_loss_table(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact pairwise dominance D(g, h) = min_u [L(h, u) - L(g, u)] and m_h = max_g D(g, h)."""
    arr = np.asarray(L, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D loss table (M, |U|), got {arr.shape}")
    diff = arr[None, :, :] - arr[:, None, :]
    D = np.min(diff, axis=2)
    m = np.max(D, axis=0)
    return D, m


def worst_case_expansion_witness(L: np.ndarray, r: float, *, clip_unit: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct simultaneous worst-case perturbed loss table L_prime achieving m_prime_h = max(0, m_h - 2r).

    Sets v_h = r - min(2r, m_h) and L_prime(h, u) = L(h, u) + v_h (clipped to [0, 1] when clip_unit=True).
    Guarantees S_prime_eta = S_{eta + 2r} simultaneously for ALL hypotheses h.
    """
    arr = np.asarray(L, dtype=np.float64)
    rv = float(r)
    if rv < 0.0:
        raise ValueError(f"Perturbation radius r must be >= 0, got {rv}")
    _, m = margins_from_loss_table(arr)
    v = rv - np.minimum(2.0 * rv, m)
    L_prime = arr + v[:, None]
    if clip_unit:
        L_prime = np.clip(L_prime, 0.0, 1.0)
    _, m_prime = margins_from_loss_table(L_prime)
    return L_prime, v, m_prime


def rho_quant_bound(n_active: int = 128, denom: int = WEIGHT_DENOM) -> float:
    """Worst-case quantization error bound rho_quant <= n_active / denom (128/8192 = 1/64 for full weight)."""
    if n_active < 0 or n_active > denom:
        raise ValueError(f"n_active must be in [0, {denom}], got {n_active}")
    return float(n_active) / float(denom)


def dominance_quant_uncertainty(n_active: int = 128, denom: int = WEIGHT_DENOM) -> float:
    """Worst-case dominance uncertainty 2 * rho_quant (<= 256/8192)."""
    return 2.0 * rho_quant_bound(n_active=n_active, denom=denom)


def post_update_staging_check(
    x_proposed_obj: np.ndarray,
    y_obs_cam: np.ndarray,
    survivor_poses: Sequence[np.ndarray],
    delta_post_m: float = 0.003,
) -> tuple[bool, float]:
    """Check closed-loop normal-only staging condition: max_{h in S} ||x_prop - T_h^{-1} y||_2 <= delta_post."""
    if not survivor_poses:
        return False, float("inf")
    xp = np.asarray(x_proposed_obj, dtype=np.float64).reshape(3)
    yo = np.asarray(y_obs_cam, dtype=np.float64).reshape(3)
    worst = 0.0
    for T in survivor_poses:
        Tm = np.asarray(T, dtype=np.float64)
        p_h = Tm[:3, :3].T @ (yo - Tm[:3, 3])
        dist = float(np.linalg.norm(xp - p_h))
        if dist > worst:
            worst = dist
    return bool(worst <= float(delta_post_m)), worst


def inductive_feedback_envelope(E_0: float, delta_post: float, eps: float, beta: float) -> float:
    """Closed-loop error envelope E_bar = max(E_0, (delta_post + eps) / (1 - beta)) for 0 <= beta < 1."""
    if not (0.0 <= beta < 1.0):
        raise ValueError(f"Contraction factor beta must be in [0, 1), got {beta}")
    return float(max(float(E_0), (float(delta_post) + float(eps)) / (1.0 - float(beta))))
