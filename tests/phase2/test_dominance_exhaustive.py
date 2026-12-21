"""WP-3 Gate: 10,000 randomized DP cases vs brute force, breakpoints, dual check, invariants."""
from __future__ import annotations

import itertools
import numpy as np

from bayessurfel.fragment_dominance import (
    check_dominance_invariants,
    cluster_budget_dp_int32,
    dual_budget_check,
    exact_block_min_diff_ticks,
    pairwise_dominance_from_blocks,
    rep_budget_curve_int32,
)
from bayessurfel.fragment_nuisance import (
    DEFAULT_S_MAX_TICKS,
    DEFAULT_SIGMA_TICKS,
    DEFAULT_TAU_TICKS,
    LOCAL_MAX_Q,
    TICK_M,
    block_loss_ticks,
    to_depth_ticks,
)


def _brute_force_dp(cluster_blocks: list[list[tuple[np.ndarray, np.ndarray]]], Q: int) -> int:
    """Exhaustive enumeration over all rep choices and occlusion bitmasks with sum o_b <= Q."""
    best = None
    # Each cluster picks 1 rep
    for rep_choice in itertools.product(*[range(len(c)) for c in cluster_blocks]):
        per_block_entries = []
        for c_idx, r_idx in enumerate(rep_choice):
            base, sav = cluster_blocks[c_idx][r_idx]
            for b in range(len(base)):
                per_block_entries.append((int(base[b]), int(sav[b])))
        n_b = len(per_block_entries)
        for mask in range(1 << n_b):
            if mask.bit_count() > Q:
                continue
            val = 0
            for b in range(n_b):
                base_b, sav_b = per_block_entries[b]
                val += (base_b - sav_b) if ((mask >> b) & 1) else base_b
            if best is None or val < best:
                best = val
    return int(0 if best is None else best)


def test_10000_exhaustive_dp_and_dual() -> None:
    rng = np.random.default_rng(20261221)
    n_cases = 10_000
    disagreements = 0
    dual_disagreements = 0

    for _ in range(n_cases):
        C = int(rng.integers(1, 4))
        Q = int(rng.integers(0, 6))
        cluster_blocks = []
        cluster_curves = []
        for _c in range(C):
            R = int(rng.integers(1, 3))
            B = int(rng.integers(1, 4))
            reps_b = []
            reps_c = []
            for _r in range(R):
                base = rng.integers(-64, 65, size=B, dtype=np.int64) * int(rng.integers(1, 5))
                allow_occ = rng.random(B) < 0.7
                sav = np.where(allow_occ & (base > 0), base, 0)
                reps_b.append((base, sav))
                reps_c.append(rep_budget_curve_int32(base, sav, Q))
                # Lagrangian dual check for single-rep cardinality constraint (exact since integral polymatroid)
                if int(rep_budget_curve_int32(base, sav, Q)[Q]) != dual_budget_check(base, sav, Q):
                    dual_disagreements += 1
            cluster_blocks.append(reps_b)
            cluster_curves.append(reps_c)

        got = cluster_budget_dp_int32(cluster_curves, Q)
        exp = _brute_force_dp(cluster_blocks, Q)
        if got != exp:
            disagreements += 1

    assert disagreements == 0, f"DP disagreements: {disagreements}/{n_cases}"
    assert dual_disagreements == 0, f"Dual disagreements: {dual_disagreements}"


def test_signed_depth_breakpoints_exact_5000_cases() -> None:
    rng = np.random.default_rng(7)
    s_grid = np.arange(-DEFAULT_S_MAX_TICKS, DEFAULT_S_MAX_TICKS + 1, dtype=np.int64)
    for _ in range(5_000):
        zh = int(rng.integers(-120, 121))
        zg = int(rng.integers(-120, 121))
        zo = int(rng.integers(-120, 121))
        got = exact_block_min_diff_ticks(zh, zg, zo)
        lh = block_loss_ticks(zh, zo, s_grid)
        lg = block_loss_ticks(zg, zo, s_grid)
        exp = int(np.min(lh - lg))
        assert got == exp, f"Mismatch for ({zh},{zg},{zo}): {got} != {exp}"


def test_tick_rounding_exactness() -> None:
    # Worst-case rounding error per depth value is 0.5 tick = 0.125 mm
    rng = np.random.default_rng(99)
    depths = rng.uniform(0.05, 3.0, size=50_000)
    ticks = to_depth_ticks(depths)
    err = np.abs(ticks * TICK_M - depths)
    assert float(np.max(err)) <= 0.5 * TICK_M + 1e-12


def test_dominance_invariants_multi_hypothesis() -> None:
    rng = np.random.default_rng(123)
    for _ in range(200):
        M, C, R, B = 4, 4, 2, 8
        zc = rng.integers(-80, 81, size=(M, C, R, B), dtype=np.int64)
        zo = rng.integers(-20, 21, size=(C, R, B), dtype=np.int64)
        w = rng.integers(0, 64, size=(C, R, B), dtype=np.int32)
        at = np.ones((C, R, B), dtype=bool)
        ao = rng.random((C, R, B)) < 0.5
        D, m = pairwise_dominance_from_blocks(zc, zo, w, at, ao, Q=6)
        inv = check_dominance_invariants(D, eta=0)
        assert inv["diag_zero"]
        assert inv["superadditive"]
        assert inv["acyclic_positive_dominance"]
        assert inv["nonempty_survivors"]
        assert np.all(np.max(D, axis=0) == m)
