"""Pure-CPU unit tests for BayesSurfel-vNext Sprint 2 (V2):
  1. Analytical vs central finite-difference Jacobians (< 1e-6) for plane + full-weight Cauchy feature block.
  2. Cauchy IRLS robustness to 40% gross outliers in 6x6 joint se(3) GN solver.
  3. Undamped Schur complement & weak-mode rotational lock (2 deg / 5 deg).
  4. CompactXFeatKFBankV2 deterministic admission, eviction, and FP16 query.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from bayessurfel_v15.cuda_v15 import (
    vnext_apply_weak_mode_lock_fp64,
    vnext_feature_block_jac_fp64,
    vnext_plane_jac_fp64,
    vnext_schur_solve6_fp64,
    vnext_se3_retract_fp64,
    vnext_so3_exp_fp64,
    vnext_so3_log_fp64,
)
from bayessurfel_v15.kf_pgo import CompactXFeatKFBankV2


def _rand_so3(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def test_analytical_vs_fd_jacobians_lt_1e6():
    rng = np.random.default_rng(2026)
    K_params = (605.3, 607.1, 322.4, 241.8)
    eps = 1e-7
    max_err_plane = 0.0
    max_err_feat3 = 0.0
    max_err_feat2 = 0.0

    for k in range(100):
        R = _rand_so3(k + 1)
        t = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0.45, 1.4)])
        c_obj = rng.uniform(-0.04, 0.04, size=3)
        piv = R @ c_obj + t
        p_obj = rng.uniform(-0.09, 0.09, size=3)
        X = R @ p_obj + t
        n_cam = rng.normal(size=3); n_cam /= np.linalg.norm(n_cam)
        q_cam = X + rng.normal(scale=0.015, size=3)
        uv_obs = np.array([K_params[0] * X[0] / X[2] + K_params[2], K_params[1] * X[1] / X[2] + K_params[3]]) + rng.normal(scale=4.0, size=2)
        qz = X[2] + rng.normal(scale=0.01)
        su = float(rng.uniform(0.8, 2.2))
        sd = float(rng.uniform(0.003, 0.015))

        # Plane
        rn0, Jn = vnext_plane_jac_fp64(p_obj, n_cam, q_cam, R, t, piv)
        Jn_fd = np.zeros(6, dtype=np.float64)
        # Feature 3-row [r2/su, (Xz-qz)/sd]
        rf3, Jf3 = vnext_feature_block_jac_fp64(p_obj, uv_obs, qz, True, R, t, piv, K_params, su, sd)
        Jf3_fd = np.zeros((3, 6), dtype=np.float64)
        # Feature 2-row [r2/su]
        rf2, Jf2 = vnext_feature_block_jac_fp64(p_obj, uv_obs, qz, False, R, t, piv, K_params, su, sd)
        Jf2_fd = np.zeros((2, 6), dtype=np.float64)

        for j in range(6):
            dp = np.zeros(6); dp[j] = eps
            Rp, tp = vnext_se3_retract_fp64(R, t, piv, dp)
            Rm, tm = vnext_se3_retract_fp64(R, t, piv, -dp)
            rp_n, _ = vnext_plane_jac_fp64(p_obj, n_cam, q_cam, Rp, tp, piv)
            rm_n, _ = vnext_plane_jac_fp64(p_obj, n_cam, q_cam, Rm, tm, piv)
            Jn_fd[j] = (rp_n - rm_n) / (2.0 * eps)

            rp3, _ = vnext_feature_block_jac_fp64(p_obj, uv_obs, qz, True, Rp, tp, piv, K_params, su, sd)
            rm3, _ = vnext_feature_block_jac_fp64(p_obj, uv_obs, qz, True, Rm, tm, piv, K_params, su, sd)
            Jf3_fd[:, j] = (rp3 - rm3) / (2.0 * eps)

            rp2, _ = vnext_feature_block_jac_fp64(p_obj, uv_obs, qz, False, Rp, tp, piv, K_params, su, sd)
            rm2, _ = vnext_feature_block_jac_fp64(p_obj, uv_obs, qz, False, Rm, tm, piv, K_params, su, sd)
            Jf2_fd[:, j] = (rp2 - rm2) / (2.0 * eps)

        max_err_plane = max(max_err_plane, float(np.max(np.abs(Jn - Jn_fd))))
        max_err_feat3 = max(max_err_feat3, float(np.max(np.abs(Jf3 - Jf3_fd))))
        max_err_feat2 = max(max_err_feat2, float(np.max(np.abs(Jf2 - Jf2_fd))))

    assert max_err_plane < 1e-6, f"plane jac err {max_err_plane}"
    assert max_err_feat3 < 1e-6, f"feat3 jac err {max_err_feat3}"
    assert max_err_feat2 < 1e-6, f"feat2 jac err {max_err_feat2}"


def test_cauchy_irls_joint_se3_robust_to_40pct_outliers():
    rng = np.random.default_rng(7)
    K_params = (600.0, 600.0, 320.0, 240.0)
    R_gt = _rand_so3(101)
    t_gt = np.array([0.04, -0.02, 0.72])
    n_pts = 40
    p_obj = rng.uniform(-0.08, 0.08, size=(n_pts, 3))
    X_gt = p_obj @ R_gt.T + t_gt
    uv_obs = np.stack([K_params[0] * X_gt[:, 0] / X_gt[:, 2] + K_params[2], K_params[1] * X_gt[:, 1] / X_gt[:, 2] + K_params[3]], axis=-1)
    qz_obs = X_gt[:, 2].copy()
    # Corrupt 40% (16/40) with huge outliers!
    uv_obs[:16] += rng.uniform(25.0, 60.0, size=(16, 2)) * rng.choice([-1.0, 1.0], size=(16, 2))
    qz_obs[:16] += 0.12

    # Start perturbed by 8 deg & 15 mm
    R_est = vnext_so3_exp_fp64(np.array([0.08, -0.09, 0.06])) @ R_gt
    t_est = t_gt + np.array([0.012, -0.010, 0.010])
    su, sd, c_cauchy = 1.2, 0.008, 2.5
    wb = None
    for _ in range(12):
        piv = t_est.copy()
        H = np.zeros((6, 6)); g = np.zeros(6)
        for i in range(n_pts):
            r, J = vnext_feature_block_jac_fp64(p_obj[i], uv_obs[i], qz_obs[i], True, R_est, t_est, piv, K_params, su, sd)
            e2 = float(np.dot(r, r))
            w = 1.0 / (1.0 + e2 / (c_cauchy * c_cauchy))
            H += w * (J.T @ J)
            g += w * (J.T @ r)
        delta, _, wb, _ = vnext_schur_solve6_fp64(H, g, 0.08, mu_lm=0.005, weak_basis=wb)
        R_est, t_est = vnext_se3_retract_fp64(R_est, t_est, piv, delta)

    rot_err_deg = math.degrees(float(np.linalg.norm(vnext_so3_log_fp64(R_est @ R_gt.T))))
    tr_err_mm = float(np.linalg.norm(t_est - t_gt)) * 1000.0
    assert rot_err_deg < 0.25, f"rot_err_deg={rot_err_deg}"
    assert tr_err_mm < 0.5, f"tr_err_mm={tr_err_mm}"


def test_weak_mode_rotational_lock_clamps_2deg_and_5deg():
    # Construct Hessian with exact weak mode along z-axis (eigval ratio 0.001 < 0.01)
    H = np.diag([5000.0, 4800.0, 2.0, 1e5, 1e5, 1e5])
    g = np.array([0.0, 0.0, -50.0, 0.0, 0.0, 0.0])
    _, _, wb, ratios = vnext_schur_solve6_fp64(H, g, 0.08, mu_lm=0.015)
    assert wb.shape == (3, 1)
    assert ratios[0] < 0.01
    R_seed = np.eye(3)
    R_drift = vnext_so3_exp_fp64(np.array([math.radians(1.0), 0.0, math.radians(10.0)]))
    R_2, wn = vnext_apply_weak_mode_lock_fp64(R_drift, R_seed, wb, math.radians(2.0))
    w_out = vnext_so3_log_fp64(R_2 @ R_seed.T)
    assert abs(math.degrees(w_out[2]) - 2.0) < 1e-6
    assert abs(math.degrees(w_out[0]) - 1.0) < 1e-3  # strong axis preserved!
    R_5, _ = vnext_apply_weak_mode_lock_fp64(R_drift, R_seed, wb, math.radians(5.0))
    assert abs(math.degrees(vnext_so3_log_fp64(R_5 @ R_seed.T)[2]) - 5.0) < 1e-6


def test_compact_kf_bank_v2_deterministic_admit_evict_query():
    bank = CompactXFeatKFBankV2(obj_id=0, max_session_kfs=2, max_pts_per_kf=64, min_angle_deg=15.0, cooldown_frames=2)
    g = torch.Generator().manual_seed(42)
    p3 = torch.randn((32, 3), generator=g) * 0.05
    n3 = torch.nn.functional.normalize(torch.randn((32, 3), generator=g), dim=-1)
    uv = torch.rand((32, 2), generator=g) * 200.0 + 100.0
    des = torch.nn.functional.normalize(torch.randn((32, 64), generator=g), dim=-1)
    sigz = torch.full((32,), 0.005)
    cids = torch.arange(32) % 16
    R0 = torch.eye(3)
    t0 = torch.tensor([0.0, 0.0, 0.7])
    bank.init_kf0(0, R0, t0, p3, n3, uv, des, sigz, cids)
    assert len(bank.kfs) == 1 and bank.kfs[0].des_fp16.dtype == torch.float16

    # Reject unhealthy frame
    assert not bank.maybe_admit(2, "UNCERTAIN", 80, 0.9, 0.0, 3.0, R0, t0, p3, n3, uv, des, sigz, cids)
    # Require 2 consecutive healthy frames + >=15 deg novelty
    R20 = torch.from_numpy(vnext_so3_exp_fp64([0.0, math.radians(20.0), 0.0])).float()
    assert not bank.maybe_admit(3, "LOCKED", 80, 0.9, 0.0, 3.0, R20, t0, p3, n3, uv, des, sigz, cids)
    assert bank.maybe_admit(4, "LOCKED", 80, 0.9, 0.0, 3.0, R20, t0, p3, n3, uv, des, sigz, cids)
    # Admit 2nd session KF at 45 deg
    R45 = torch.from_numpy(vnext_so3_exp_fp64([0.0, math.radians(45.0), 0.0])).float()
    assert bank.maybe_admit(6, "LOCKED", 80, 0.9, 0.0, 3.0, R45, t0, p3, n3, uv, des, sigz, cids)
    # Admit 3rd session KF at 90 deg -> evicts 20 deg (closest neighbor), NEVER KF0!
    R90 = torch.from_numpy(vnext_so3_exp_fp64([0.0, math.radians(90.0), 0.0])).float()
    assert bank.maybe_admit(8, "LOCKED", 80, 0.9, 0.0, 3.0, R90, t0, p3, n3, uv, des, sigz, cids)
    assert len(bank.kfs) == 3 and bank.kfs[0].is_kf0

    # Query at R0 matches KF0 identically
    K_p = (600.0, 600.0, 320.0, 240.0)
    pc = p3 @ R0.T + t0[None, :]
    q_uv = torch.stack([K_p[0] * pc[:, 0] / pc[:, 2] + K_p[2], K_p[1] * pc[:, 1] / pc[:, 2] + K_p[3]], dim=-1)
    q_zok = torch.ones((32,), dtype=torch.bool)
    kp3, kuv, _, _, _, _, k_cells = bank.query_xfeat_matches_v2(R0, t0, q_uv, des, pc, q_zok, sigz, K_p)
    assert kp3.shape[0] >= 24 and k_cells >= 4
