"""Paired capture-group bootstrap (10,000 draws) for WP-7A statistical comparisons."""
from __future__ import annotations

import numpy as np


def paired_group_bootstrap(
    group_diffs: dict[str, float],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> dict:
    """Compute paired mean diff, percentile 95% CI, and sign-flip p-value across capture groups."""
    keys = sorted(group_diffs.keys())
    x = np.asarray([float(group_diffs[k]) for k in keys], dtype=np.float64)
    n = len(x)
    if n == 0:
        return {"n_groups": 0, "mean_diff": None, "ci_low": None, "ci_high": None, "p_two_sided": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = x[idx].mean(axis=1)
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    mean_d = float(x.mean())

    # Exact sign-flip p-value for n <= 14, else Monte Carlo (20k flips)
    if n <= 14:
        signs = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        flips = (signs * x[None, :]).mean(axis=1)
    else:
        signs = rng.choice([-1.0, 1.0], size=(20000, n))
        flips = (signs * x[None, :]).mean(axis=1)
    p_val = float((np.abs(flips) >= abs(mean_d) - 1e-12).mean())

    return {
        "n_groups": n,
        "groups": keys,
        "mean_diff": round(mean_d, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "p_two_sided": round(p_val, 6),
        "n_boot": n_boot,
        "seed": seed,
    }
