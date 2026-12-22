"""Pure-CPU unit tests for BayesSurfel-vNext V5b (b0, b1, b2).

Covers all Lock §5 V5b assertions:
  - test_forward_count: R2 sampling phase math (s=8 vs s=16) + exact 64x60x80 contract.
  - test_camera_modes: tri-state STATIC/MOVING/UNKNOWN boundaries (.5499 vs .55, static arm,
    majority movers, pure rotation, degenerate line/info_ratio, rival within 15%, exact I_4).
  - test_pending_gauge: Rel(t) = A(t) inv(A(r)) D_r, loop + held-out stationarity proofs,
    broken chain reject, direct mover bridge.
"""
from __future__ import annotations

import math
import numpy as np

from bayessurfel_v15.v5_camera import (
    GlobalCameraChainV5,
    PendingT0GaugeBridgeV5,
    evaluate_camera_tristate_gates,
)


def _phases_ge6(b: int, s: int) -> float:
    """Exact phase enumeration over s x s integer phases (Lock §1)."""
    hits = 0
    for py in range(s):
        for px in range(s):
            nx = len([c for c in range(0, 640, s) if px <= c < px + b])
            ny = len([c for c in range(0, 480, s) if py <= c < py + b])
            if nx * ny >= 6:
                hits += 1
    return hits / float(s * s)


def test_forward_count():
    # R2 verified exact percentages: s=8 gives 100% @ 30x30 and 43.75% @ 18x18 (s=16 gives 0%!)
    assert abs(_phases_ge6(30, 8) - 1.0) < 1e-12
    assert abs(_phases_ge6(18, 8) - 0.4375) < 1e-12
    assert _phases_ge6(30, 16) == 0.0
    assert _phases_ge6(18, 16) == 0.0
    # FP32 descriptor field size: 64*60*80*4 bytes = 1.171875 MiB
    assert abs((64 * 60 * 80 * 4) / (1024.0 * 1024.0) - 1.171875) < 1e-9


def test_camera_modes():
    I4 = np.eye(4, dtype=np.float64)
    T_mv = np.eye(4, dtype=np.float64)
    T_mv[0, 3] = 0.025  # 25 mm move

    base = dict(
        n_pairs=30, n_inliers=20, inlier_frac=0.66, n_cells=6, n_quads=4,
        span_frac=0.60, info_ratio=0.05, d_trans_m=0.025, d_rot_deg=2.5,
        id_med_px=20.0, cand_med_px=1.5, rival_near=False, T_cand=T_mv,
    )

    # Exact .5499 vs .55 boundary!
    r_5499 = evaluate_camera_tristate_gates(**{**base, "inlier_frac": 0.5499})
    assert r_5499.status == "UNKNOWN" and np.array_equal(r_5499.T_cam, I4)
    r_5500 = evaluate_camera_tristate_gates(**{**base, "inlier_frac": 0.5500})
    assert r_5500.status == "MOVING" and np.allclose(r_5500.T_cam, T_mv)

    # Majority movers / static arm (low inlier_frac like YMT 0.38) -> UNKNOWN exact I_4!
    r_ymt = evaluate_camera_tristate_gates(**{**base, "inlier_frac": 0.38})
    assert r_ymt.status == "UNKNOWN" and np.array_equal(r_ymt.T_cam, I4)

    # Static camera (below motion floor: 2 mm / 0.1 deg) -> STATIC exact I_4!
    r_stat = evaluate_camera_tristate_gates(**{**base, "d_trans_m": 0.002, "d_rot_deg": 0.1, "id_med_px": 0.3, "cand_med_px": 0.2})
    assert r_stat.status == "STATIC" and np.array_equal(r_stat.T_cam, I4)

    # Pure optical-center rotation (t=0, R=1.5 deg >= 0.5 deg, drop >= 2 px) -> MOVING!
    ang = math.radians(1.5)
    T_rot = np.eye(4, dtype=np.float64)
    T_rot[0, 0] = math.cos(ang); T_rot[0, 2] = math.sin(ang)
    T_rot[2, 0] = -math.sin(ang); T_rot[2, 2] = math.cos(ang)
    r_rot = evaluate_camera_tristate_gates(**{**base, "d_trans_m": 0.0, "d_rot_deg": 1.5, "id_med_px": 14.0, "cand_med_px": 1.0, "T_cand": T_rot})
    assert r_rot.status == "MOVING"

    # Degenerate line / low info ratio / rival mode -> UNKNOWN exact I_4!
    assert evaluate_camera_tristate_gates(**{**base, "info_ratio": 1e-6}).status == "UNKNOWN"
    assert evaluate_camera_tristate_gates(**{**base, "span_frac": 0.20}).status == "UNKNOWN"
    assert evaluate_camera_tristate_gates(**{**base, "rival_near": True}).status == "UNKNOWN"
    assert evaluate_camera_tristate_gates(**{**base, "cand_med_px": 18.5}).status == "UNKNOWN"

    # Chain breaks segment on UNKNOWN and never corrupts world U_t!
    ch = GlobalCameraChainV5()
    p1 = ch.update(1, r_5500)
    assert p1["world_link_valid"] and p1["camera_segment"] == 0
    p2 = ch.update(2, r_5499)
    assert (not p2["world_link_valid"]) and p2["camera_segment"] == 1 and np.array_equal(p2["U_t"], I4)


def test_pending_gauge():
    # Rel(t) = A(t) inv(A(r)) D_r exact composition
    def _rand_t(seed):
        rng = np.random.RandomState(seed)
        w = rng.randn(3) * 0.3
        th = float(np.linalg.norm(w))
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        R = np.eye(3) + (math.sin(th) / th) * K + ((1 - math.cos(th)) / (th * th)) * (K @ K)
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = rng.randn(3) * 0.1
        return T

    D_r = _rand_t(1)
    A_r = _rand_t(2)
    A_t = _rand_t(3) @ A_r
    # At t == r, Rel(r) must equal D_r exactly!
    assert np.allclose(PendingT0GaugeBridgeV5.compose_t0_gauge(A_r, A_r, D_r), D_r, atol=1e-12)
    got = PendingT0GaugeBridgeV5.compose_t0_gauge(A_t, A_r, D_r)
    assert np.allclose(got, (A_t @ np.linalg.inv(A_r)) @ D_r, atol=1e-12)

    # Loop + held-out stationarity PASS
    pr = PendingT0GaugeBridgeV5.verify_stationary_bridge(
        U_r=D_r, chain_all_valid=True, loop_cycle_T=np.eye(4), loop_reproj_px=0.8,
        obj_tracks_fb_px=np.array([0.2, 0.3, 0.4, 0.5]),
        obj_tracks_err_px=np.array([0.5, 0.6, 0.8, 1.0]),
        obj_track_cells=np.array([0, 1, 2, 3]),
    )
    assert pr.ok and pr.mode == "static_obj_U_r"

    # Broken chain -> rejected
    pr_bc = PendingT0GaugeBridgeV5.verify_stationary_bridge(
        U_r=D_r, chain_all_valid=False, loop_cycle_T=np.eye(4), loop_reproj_px=0.5,
        obj_tracks_fb_px=np.array([0.2, 0.3, 0.4, 0.5]),
        obj_tracks_err_px=np.array([0.5, 0.6, 0.8, 1.0]),
        obj_track_cells=np.array([0, 1, 2, 3]),
    )
    assert not pr_bc.ok and pr_bc.reason == "broken_camera_chain"

    # Moving object (stationarity fail) -> rejected!
    pr_mv = PendingT0GaugeBridgeV5.verify_stationary_bridge(
        U_r=D_r, chain_all_valid=True, loop_cycle_T=np.eye(4), loop_reproj_px=0.5,
        obj_tracks_fb_px=np.array([0.2, 0.3, 0.4, 0.5]),
        obj_tracks_err_px=np.array([5.5, 6.2, 4.1, 8.0]),
        obj_track_cells=np.array([0, 1, 2, 3]),
    )
    assert not pr_mv.ok and pr_mv.reason == "obj_stationarity_fail"

    # Direct mover bridge requires >=8 fit + >=4 check, >=3 quads, no rival
    assert PendingT0GaugeBridgeV5.verify_direct_object_bridge(G_obj=D_r, fit_inliers=8, check_inliers=4, n_quads=3).ok
    assert not PendingT0GaugeBridgeV5.verify_direct_object_bridge(G_obj=D_r, fit_inliers=7, check_inliers=4, n_quads=3).ok
    assert not PendingT0GaugeBridgeV5.verify_direct_object_bridge(G_obj=D_r, fit_inliers=8, check_inliers=4, n_quads=3, rival_within_1_vote=True).ok


def test_planar_se3_information_ratio_and_lean_default():
    import torch
    from bayessurfel_v15.tracker_v15 import V15Config
    from bayessurfel_v15.v5_camera import se3_information_ratio_fp64

    # Planar tabletop square is FULL-RANK 6/6 in rigid SE(3) J^T J!
    planar = torch.tensor(
        [[0.0, 0.0, 1.0], [0.3, 0.0, 1.0], [0.0, 0.3, 1.0], [0.3, 0.3, 1.0]],
        dtype=torch.float64,
    )
    assert float(se3_information_ratio_fp64(planar).item()) > 0.1

    # Collinear line & single point are strictly singular (lambda_min == 0)!
    collin = torch.tensor(
        [[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0], [0.3, 0.0, 1.0]],
        dtype=torch.float64,
    )
    single = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    assert float(se3_information_ratio_fp64(collin).item()) < 1e-10
    assert float(se3_information_ratio_fp64(single).item()) < 1e-10

    # V5-Lean defaults strictly OFF
    cfg = V15Config()
    assert cfg.use_vnext_v5 is False
    assert cfg.v5_camera_shadow is False
    assert cfg.v5_lean is False


def test_jacobi_vs_eigh_parity():
    import torch
    from bayessurfel_v15.v5_camera import jacobi_eigh_4x4_fp64, jacobi_eigvalsh_3x3_fp64

    gen = torch.Generator().manual_seed(123)
    max_ev3, max_ev4, max_orth, max_res = 0.0, 0.0, 0.0, 0.0
    for _ in range(50):
        M3 = torch.randn((3, 3), generator=gen, dtype=torch.float64)
        A3 = 0.5 * (M3 + M3.T)
        e3_j = jacobi_eigvalsh_3x3_fp64(A3)
        e3_r = torch.linalg.eigvalsh(A3)
        max_ev3 = max(max_ev3, float((e3_j - e3_r).abs().max().item()))

        M4 = torch.randn((4, 4), generator=gen, dtype=torch.float64)
        A4 = 0.5 * (M4 + M4.T)
        e4_j, V4_j = jacobi_eigh_4x4_fp64(A4)
        e4_r, _ = torch.linalg.eigh(A4)
        max_ev4 = max(max_ev4, float((e4_j - e4_r).abs().max().item()))
        max_orth = max(max_orth, float((V4_j.T @ V4_j - torch.eye(4, dtype=torch.float64)).abs().max().item()))
        max_res = max(max_res, float((A4 @ V4_j - V4_j * e4_j.unsqueeze(0)).abs().max().item()))
    assert max_ev3 < 1e-12, max_ev3
    assert max_ev4 < 1e-12, max_ev4
    assert max_orth < 1e-12, max_orth
    assert max_res < 1e-12, max_res
