"""WP-3 Gate: 15,000 threshold cases, OBB 8-corner vs grid, sphere closed-form, exact == boundary."""
from __future__ import annotations

import math
import numpy as np

from bayessurfel.fragment_dominance import survivor_set
from bayessurfel.fragment_spread import (
    coupled_separation_feasible,
    critical_patch_threshold,
    obb_corners,
    patch_spread_obb,
    patch_spread_sphere,
    robust_patch_write_allowed,
    set_spread,
)


def _rand_se3(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    T[:3, 3] = rng.uniform(-0.2, 0.2, size=3)
    return T


def test_15000_critical_patch_threshold_iff() -> None:
    rng = np.random.default_rng(555)
    disagreements = 0
    for _ in range(15_000):
        M = int(rng.integers(2, 6))
        m = rng.uniform(0.0, 1.0, size=M)
        m[int(rng.integers(0, M))] = 0.0  # ensure nonempty S_0
        raw = rng.uniform(0.0, 0.05, size=(M, M))
        S = 0.5 * (raw + raw.T)
        np.fill_diagonal(S, 0.0)
        delta = float(rng.uniform(0.0, 0.05))
        eta = float(rng.uniform(0.0, 0.5))
        r = float(rng.uniform(0.0, 0.25))

        kappa = critical_patch_threshold(m, S, delta)
        lhs_spread = set_spread(survivor_set(m, eta + 2.0 * r), S)
        lhs = lhs_spread <= delta
        rhs = robust_patch_write_allowed(eta, r, kappa)
        if lhs != rhs:
            disagreements += 1
    assert disagreements == 0, f"Threshold iff disagreements: {disagreements}/15000"


def test_obb_8_corner_vs_dense_interior() -> None:
    rng = np.random.default_rng(11)
    T_id = np.eye(4)
    grid_1d = np.linspace(-1.0, 1.0, 5)
    gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    local_grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    for _ in range(100):
        Th = _rand_se3(rng)
        Tg = _rand_se3(rng)
        axes = _rand_se3(rng)[:3, :3]
        center = rng.uniform(-0.1, 0.1, size=3)
        half = rng.uniform(0.01, 0.08, size=3)
        corners = obb_corners(center, axes, half)
        s_obb = patch_spread_obb(Th, Tg, corners)

        pts = center[None, :] + (local_grid * half[None, :]) @ axes.T
        Th_i = np.linalg.inv(Th)
        Tg_i = np.linalg.inv(Tg)
        ph = pts @ Th_i[:3, :3].T + Th_i[:3, 3]
        pg = pts @ Tg_i[:3, :3].T + Tg_i[:3, 3]
        s_grid = float(np.max(np.linalg.norm(ph - pg, axis=1)))
        assert abs(s_obb - s_grid) < 1e-10


def test_sphere_closed_form_vs_dense_surface() -> None:
    rng = np.random.default_rng(22)
    # Fibonacci sphere with 2000 points
    n_pts = 2000
    i = np.arange(n_pts, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n_pts)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    unit_pts = np.stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)], axis=1)

    for _ in range(100):
        Th = _rand_se3(rng)
        Tg = _rand_se3(rng)
        center = rng.uniform(-0.1, 0.1, size=3)
        radius = float(rng.uniform(0.005, 0.08))
        s_cf = patch_spread_sphere(Th, Tg, center, radius)

        pts = center[None, :] + radius * unit_pts
        Th_i = np.linalg.inv(Th)
        Tg_i = np.linalg.inv(Tg)
        ph = pts @ Th_i[:3, :3].T + Th_i[:3, 3]
        pg = pts @ Tg_i[:3, :3].T + Tg_i[:3, 3]
        s_mc = float(np.max(np.linalg.norm(ph - pg, axis=1)))
        assert s_cf >= s_mc - 1e-12
        assert (s_cf - s_mc) < 0.05 * radius + 1e-6


def test_exact_boundary_tie_semantics_and_separation() -> None:
    m = np.array([0.0, 0.20, 0.50])
    S = np.array([
        [0.0, 0.010, 0.030],
        [0.010, 0.0, 0.025],
        [0.030, 0.025, 0.0],
    ])
    # spread == delta (0.010 == 0.010) -> COMPATIBLE -> kappa ignores pair (0,1), returns 0.50!
    kappa = critical_patch_threshold(m, S, delta=0.010)
    assert kappa == 0.50
    # eta + 2r == kappa -> REJECT WRITE!
    assert robust_patch_write_allowed(eta=0.30, r=0.10, kappa=0.50) is False
    assert robust_patch_write_allowed(eta=0.2999, r=0.10, kappa=0.50) is True
    # Coupled separation
    ok = coupled_separation_feasible(xi=0.05, rho=0.05, eta=0.16, kappa_star=0.50)
    assert ok["both_satisfied"] is True
    bad = coupled_separation_feasible(xi=0.10, rho=0.10, eta=0.30, kappa_star=0.45)
    assert bad["feasible_interval"] is False
