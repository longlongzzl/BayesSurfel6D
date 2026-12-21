"""WP-3 Gate: singleton-bias drift, 90-deg Z-rotation coverage dominance, delta_post staging."""
from __future__ import annotations

import math
import numpy as np

from bayessurfel.fragment_certificate import (
    inductive_feedback_envelope,
    post_update_staging_check,
)
from bayessurfel.fragment_spread import obb_corners, patch_spread_obb


def test_singleton_bias_drift_counterexample() -> None:
    """Singleton survivor has spread == 0 yet constant 0.2 mm/frame bias drifts 20 mm in 100 frames!"""
    x_true = np.array([0.0, 0.0, 0.0])
    x_est = x_true.copy()
    bias = np.array([0.0002, 0.0, 0.0])  # 0.2 mm/frame
    for _ in range(100):
        # Singleton hypothesis -> spread(S) == 0 -> passes spread gate vacuously!
        ok_stage, worst = post_update_staging_check(x_est + bias, x_est + bias, [np.eye(4)], delta_post_m=0.003)
        assert ok_stage and worst <= 0.003
        x_est = x_est + bias
    assert abs(float(np.linalg.norm(x_est - x_true)) - 0.020) < 1e-12


def test_90deg_z_rotation_patch_dominates_global() -> None:
    """Analytic 90-deg Z rotation: patch near rotation axis is safe while far corners/global OBB reject!"""
    T0 = np.eye(4)
    T90 = np.eye(4)
    T90[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    # Global object OBB (half-extent 5 cm) -> max corner shift = 5cm * sqrt(2) * sqrt(2) = 10 cm!
    global_c = obb_corners(np.zeros(3), np.eye(3), np.array([0.05, 0.05, 0.05]))
    s_global = patch_spread_obb(T0, T90, global_c)
    assert abs(s_global - 0.10) < 1e-12

    # Tiny patch centered on Z-axis (half-extent 1 mm) -> max shift = 2 mm <= delta=3 mm!
    axis_patch_c = obb_corners(np.array([0.0, 0.0, 0.04]), np.eye(3), np.array([0.001, 0.001, 0.001]))
    s_patch = patch_spread_obb(T0, T90, axis_patch_c)
    assert abs(s_patch - 0.002) < 1e-12

    # Dominance inclusion: accepted_global <= accepted_patch for every delta
    for delta in (0.001, 0.003, 0.01, 0.05, 0.15):
        acc_g = s_global <= delta
        acc_p = s_patch <= delta
        assert (not acc_g) or acc_p


def test_delta_post_normal_only_staging_and_envelope() -> None:
    T_a = np.eye(4)
    T_b = np.eye(4)
    T_b[0, 3] = 0.005  # 5 mm tangential disagreement
    y_obs = np.array([0.0, 0.0, 0.5])
    # Proposed update at midpoint (2.5 mm from both) -> passes delta_post = 3.0 mm
    ok_mid, w_mid = post_update_staging_check(np.array([-0.0025, 0.0, 0.5]), y_obs, [T_a, T_b], delta_post_m=0.003)
    assert ok_mid and abs(w_mid - 0.0025) < 1e-12
    # Proposed update snapped to T_a (5.0 mm from T_b) -> REJECTS delta_post = 3.0 mm!
    ok_snap, w_snap = post_update_staging_check(np.array([0.0, 0.0, 0.5]), y_obs, [T_a, T_b], delta_post_m=0.003)
    assert (not ok_snap) and abs(w_snap - 0.005) < 1e-12

    # Inductive envelope: E_bar = max(E_0, (delta_post + eps) / (1 - beta))
    eb = inductive_feedback_envelope(E_0=0.002, delta_post=0.003, eps=0.001, beta=0.5)
    assert abs(eb - 0.008) < 1e-12
