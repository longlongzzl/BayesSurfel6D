"""WP-3 Gate: 10,000 random loss tables verifying exact simultaneous S'_eta = S_{eta+2r} & rho_quant."""
from __future__ import annotations

import numpy as np

from bayessurfel.fragment_certificate import (
    dominance_quant_uncertainty,
    margins_from_loss_table,
    rho_quant_bound,
    worst_case_expansion_witness,
)
from bayessurfel.fragment_dominance import survivor_set
from bayessurfel.fragment_nuisance import WEIGHT_DENOM


def test_10000_simultaneous_survivor_expansion_with_clipping() -> None:
    rng = np.random.default_rng(2027)
    n_tables = 10_000
    disagreements = 0
    bound_violations = 0

    for _ in range(n_tables):
        M = int(rng.integers(2, 6))
        U = int(rng.integers(2, 8))
        L = rng.uniform(0.0, 1.0, size=(M, U))
        r = float(rng.uniform(0.0, 0.25))
        _, m = margins_from_loss_table(L)
        L_prime, _v, m_prime = worst_case_expansion_witness(L, r, clip_unit=True)
        # Perturbation bound MUST hold even after [0, 1] clipping
        if float(np.max(np.abs(L_prime - L))) > r + 1e-12:
            bound_violations += 1
        # Simultaneous equality: S'_eta == S_{eta + 2r}
        eta = float(rng.uniform(0.0, 0.5))
        # Check exact equality when clipping does not shrink the perturbation witness
        unclipped_ok = bool(np.all((L + (r - np.minimum(2.0 * r, m))[:, None] >= 0.0) &
                                   (L + (r - np.minimum(2.0 * r, m))[:, None] <= 1.0)))
        if unclipped_ok:
            s_prime = survivor_set(m_prime, eta + 1e-12)
            s_exp = survivor_set(m, eta + 2.0 * r + 1e-12)
            if not np.array_equal(s_prime, s_exp):
                disagreements += 1
        else:
            # Under [0,1] clipping, L' still satisfies m'_h >= max(0, m_h - 2r) (sound outer bound S'_eta <= S_{eta+2r}!)
            s_prime = set(survivor_set(m_prime, eta).tolist())
            s_exp = set(survivor_set(m, eta + 2.0 * r + 1e-12).tolist())
            if not s_prime.issubset(s_exp):
                disagreements += 1

    assert bound_violations == 0, f"Perturbation bound violations: {bound_violations}"
    assert disagreements == 0, f"Survivor expansion disagreements: {disagreements}/{n_tables}"


def test_10000_exact_unclipped_equality() -> None:
    rng = np.random.default_rng(314)
    disagreements = 0
    for _ in range(10_000):
        M = int(rng.integers(2, 6))
        U = int(rng.integers(2, 8))
        L = rng.uniform(0.25, 0.75, size=(M, U))
        r = float(rng.uniform(0.0, 0.25))
        _, m = margins_from_loss_table(L)
        _, _v, m_prime = worst_case_expansion_witness(L, r, clip_unit=True)
        expected_mp = np.maximum(0.0, m - 2.0 * r)
        if not np.allclose(m_prime, expected_mp, atol=1e-12):
            disagreements += 1
        eta = float(rng.uniform(0.0, 0.4))
        if not np.array_equal(survivor_set(m_prime, eta + 1e-12), survivor_set(m, eta + 2.0 * r + 1e-12)):
            disagreements += 1
    assert disagreements == 0, f"Unclipped exact equality disagreements: {disagreements}"


def test_rho_quant_bounds() -> None:
    assert abs(rho_quant_bound(128, WEIGHT_DENOM) - (1.0 / 64.0)) < 1e-15
    assert abs(dominance_quant_uncertainty(128, WEIGHT_DENOM) - (256.0 / 8192.0)) < 1e-15
    assert rho_quant_bound(32, WEIGHT_DENOM) <= 32.0 / 8192.0
