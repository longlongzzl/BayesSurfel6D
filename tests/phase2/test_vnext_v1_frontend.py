"""Pure-CPU unit tests for BayesSurfel-vNext Sprint 1 (V1) visual front-end primitives."""
from __future__ import annotations

import math
import numpy as np
import torch

from bayessurfel.xfeat_anchor import (
    V1_SPLIT_EXCLUDED,
    V1_SPLIT_FIT,
    V1_SPLIT_TEST_B,
    V1_SPLIT_TEST_C,
    clean_lift_depth_v1,
    fit_se3_triad_ransac_v1,
    horn_se3_fp64,
    match_mnn_lowe_lead_v1,
    quadrant_split_v1,
)


def _rand_unit_vecs(n: int, d: int = 64, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((n, d), generator=g, dtype=torch.float32)
    return torch.nn.functional.normalize(x, dim=-1)


def _random_so3(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(M)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def test_clean_lift_depth_v1_accepts_flat_rejects_jump_and_mad():
    H, W = 64, 64
    depth = torch.full((H, W), 0.80, dtype=torch.float32)
    # Flat clean pixel
    # Cardinal jump pixel (>14 mm)
    depth[20, 21] = 0.820
    # Noisy MAD pixel (>4 mm)
    depth[40 - 1 : 40 + 2, 40 - 1 : 40 + 2] = torch.tensor([
        [0.790, 0.800, 0.810],
        [0.792, 0.800, 0.809],
        [0.791, 0.800, 0.812],
    ])
    # Eroded mask excludes pixel (50, 50)
    mask_er = torch.ones((H, W), dtype=torch.bool)
    mask_er[50, 50] = False
    uv = torch.tensor([[10.0, 10.0], [20.0, 20.0], [40.0, 40.0], [50.0, 50.0]], dtype=torch.float32)
    K = (500.0, 500.0, 32.0, 32.0)
    p3, ok, sig = clean_lift_depth_v1(depth, uv, K, mask_eroded_t=mask_er, min_depth_m=0.1, max_depth_m=3.0)
    assert ok.tolist() == [True, False, False, False]
    assert abs(float(p3[0, 2].item()) - 0.80) < 1e-6
    assert abs(float(sig[0].item()) - (0.0045 * 0.80 * 0.80)) < 1e-6


def test_quadrant_split_v1_assigns_and_excludes_overlap():
    # Box [0, 0, 100, 100] -> cell (0,0) is [0,25) x [0,25)
    uv = torch.tensor([
        [2.0, 2.0],    # NW -> FIT
        [20.0, 20.0],  # SE -> FIT
        [20.0, 5.0],   # NE -> TEST_B (far from FIT)
        [5.0, 20.0],   # SW -> TEST_C (far from FIT)
        [3.5, 2.5],    # NW (near FIT -> still FIT)
        [13.0, 2.0],   # NE within 2px? No, 11px away -> TEST_B
        [2.0, 13.0],   # SW far in px, close in 3D -> EXCLUDED!
    ], dtype=torch.float32)
    p3 = torch.tensor([
        [0.00, 0.00, 0.50],
        [0.05, 0.05, 0.50],
        [0.05, 0.00, 0.50],
        [0.00, 0.05, 0.50],
        [0.01, 0.00, 0.50],
        [0.03, 0.00, 0.50],
        [0.001, 0.001, 0.50],  # 1.4 mm from point 0 -> MUST be excluded!
    ], dtype=torch.float32)
    cids, sp = quadrant_split_v1(uv, p3, (0.0, 0.0, 100.0, 100.0), fit_overlap_m=0.003, fit_overlap_px=2.0)
    assert (cids == 0).all()
    assert sp[0] == V1_SPLIT_FIT
    assert sp[1] == V1_SPLIT_FIT
    assert sp[2] == V1_SPLIT_TEST_B
    assert sp[3] == V1_SPLIT_TEST_C
    assert sp[5] == V1_SPLIT_TEST_B
    assert sp[6] == V1_SPLIT_EXCLUDED


def test_match_mnn_lowe_lead_v1_ambiguity_and_conflict_zero_wrong_accepts():
    # 1. Single-object repeated texture fixture: identical descriptor at two distinct locations (>5px)
    d_base = _rand_unit_vecs(1, 64, seed=1)
    d_dup = torch.cat([d_base, d_base], dim=0)
    xy_s = torch.tensor([[10.0, 10.0], [40.0, 40.0]])
    xy_q = torch.tensor([[10.0, 10.0], [40.0, 40.0]])
    matches, st = match_mnn_lowe_lead_v1([d_dup], [xy_s], [d_dup], [xy_q])
    assert matches[0][0].numel() == 0, "Repeated texture must yield 0 accepts!"

    # 2. Weak cosine lead (< 0.06) between distinct landmarks must be rejected
    d_orth = _rand_unit_vecs(2, 64, seed=7)
    d_s = _rand_unit_vecs(2, 64, seed=11)
    # Create a second query close enough in cosine (diff = 0.03 < 0.06)
    alpha = 0.90
    q0 = torch.nn.functional.normalize(alpha * d_s[0] + math.sqrt(1 - alpha ** 2) * d_orth[0], dim=0)
    q1 = torch.nn.functional.normalize(0.87 * d_s[0] + math.sqrt(1 - 0.87 ** 2) * d_orth[1], dim=0)
    d_q = torch.stack([q0, q1], dim=0)
    matches_l, st_l = match_mnn_lowe_lead_v1([d_s[:1]], [xy_s[:1]], [d_q], [xy_q])
    assert matches_l[0][0].numel() == 0, "cos lead 0.03 < 0.06 must be rejected!"

    # 3. Cross-object symmetric 2px conflict rejection: two objects claiming the exact same target pixel -> NEITHER gets it!
    d_o0 = _rand_unit_vecs(2, 64, seed=21)
    d_o1 = _rand_unit_vecs(2, 64, seed=22)
    xy_0 = torch.tensor([[20.0, 20.0], [80.0, 80.0]])
    xy_1 = torch.tensor([[21.0, 20.5], [140.0, 140.0]])  # point 0 conflicts within 2px of obj0 point 0!
    matches_c, st_c = match_mnn_lowe_lead_v1([d_o0, d_o1], [xy_0, xy_1], [d_o0, d_o1], [xy_0, xy_1])
    assert st_c["n_conflict_rej"] >= 2
    assert matches_c[0][0].tolist() == [1]
    assert matches_c[1][0].tolist() == [1]

    # 4. Cross-object identical descriptor fixture -> 0 accepts for BOTH objects!
    d_same = _rand_unit_vecs(4, 64, seed=33)
    xy_a = torch.tensor([[10.0, 10.0], [30.0, 10.0], [10.0, 30.0], [30.0, 30.0]])
    xy_b = xy_a + 200.0
    matches_id, _ = match_mnn_lowe_lead_v1([d_same, d_same], [xy_a, xy_b], [d_same, d_same], [xy_a, xy_b])
    assert matches_id[0][0].numel() == 0 and matches_id[1][0].numel() == 0


def test_fit_se3_triad_ransac_v1_exact_and_deterministic_and_rejects_collinear():
    rng = np.random.default_rng(123)
    p3_src = rng.uniform([-0.08, -0.08, -0.04], [0.08, 0.08, 0.04], size=(32, 3)).astype(np.float32)
    R_gt = _random_so3(seed=99)
    t_gt = np.array([0.05, -0.03, 0.85], dtype=np.float32)
    p3_dst = (p3_src @ R_gt.T + t_gt[None, :]).astype(np.float32)
    # Add 6 gross outliers
    p3_dst[-6:] += np.array([0.15, -0.10, 0.20], dtype=np.float32)
    K = (550.0, 550.0, 320.0, 240.0)
    u = K[0] * p3_dst[:, 0] / p3_dst[:, 2] + K[2]
    v = K[1] * p3_dst[:, 1] / p3_dst[:, 2] + K[3]
    uv = np.stack([u, v], axis=-1).astype(np.float32)
    cids = np.arange(32, dtype=np.int64) % 16

    R1, t1, inl1, st1 = fit_se3_triad_ransac_v1(
        torch.from_numpy(p3_src), torch.from_numpy(uv), torch.from_numpy(p3_dst), K, torch.from_numpy(cids), seed=42
    )
    R2, t2, inl2, _ = fit_se3_triad_ransac_v1(
        torch.from_numpy(p3_src), torch.from_numpy(uv), torch.from_numpy(p3_dst), K, torch.from_numpy(cids), seed=42
    )
    assert R1 is not None and st1["ok"]
    assert st1["n_inliers"] == 26
    assert torch.equal(R1, R2) and torch.equal(t1, t2) and torch.equal(inl1, inl2)
    assert float(np.linalg.norm(R1.numpy() - R_gt)) < 1e-4
    assert float(np.linalg.norm(t1.numpy() - t_gt)) < 1e-4

    # Collinear points must be rejected!
    line = np.stack([np.linspace(-0.08, 0.08, 20), np.zeros(20), np.zeros(20)], axis=-1).astype(np.float32)
    line_d = (line @ R_gt.T + t_gt[None, :]).astype(np.float32)
    uv_l = np.stack([K[0] * line_d[:, 0] / line_d[:, 2] + K[2], K[1] * line_d[:, 1] / line_d[:, 2] + K[3]], axis=-1).astype(np.float32)
    Rc, _, _, stc = fit_se3_triad_ransac_v1(
        torch.from_numpy(line), torch.from_numpy(uv_l), torch.from_numpy(line_d), K, torch.arange(20) % 16, seed=42
    )
    assert Rc is None and not stc["ok"]


def test_horn_se3_fp64_proper_rotation():
    rng = np.random.default_rng(7)
    a = rng.normal(scale=0.1, size=(12, 3))
    R_gt = _random_so3(seed=17)
    t_gt = np.array([-0.12, 0.08, 0.72])
    b = a @ R_gt.T + t_gt[None, :]
    R_est, t_est = horn_se3_fp64(a, b)
    assert abs(np.linalg.det(R_est) - 1.0) < 1e-10
    assert np.linalg.norm(R_est - R_gt) < 1e-10
    assert np.linalg.norm(t_est - t_gt) < 1e-10
