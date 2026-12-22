"""Pure-CPU tests for BayesSurfel-vNext V4b/V4c:
- Non-circular Accept(H, F) calibration: 0 wrong switches on 2,000 synthetic impostor contests,
  >=60% wins on identifiable 32-64 px displaced controls, non-overlap conflict, zero circular bypass.
- Sealed validation split strictly disjoint from fit split.
"""
from __future__ import annotations

import inspect
import numpy as np
import torch

from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, v4_score_accept_candidate


def test_accept_no_pass_vp_and_non_overlap_rejects():
    src = inspect.getsource(v4_score_accept_candidate)
    assert "pass_VP" not in src
    ev_F = {"G": 0.40, "B": 0.10, "M": 0.50, "P": 0.50, "K": 0.10, "K_avail": True, "K_inliers": 2, "K_cells": 2, "n_tight": 30, "n_cells": 4}
    ev_H = {"G": 0.85, "B": 0.02, "M": 0.85, "P": 0.85, "K": 0.85, "K_avail": True, "K_inliers": 10, "K_cells": 5, "n_tight": 60, "n_cells": 5}
    ok, rsn, _, _ = v4_score_accept_candidate(ev_F, ev_H, rot_diff_deg=10.0, trans_diff_m=0.02, non_overlap_frac=0.08)
    assert not ok and rsn == "non_overlap_conflict"
    ok2, rsn2, sH, sF = v4_score_accept_candidate(ev_F, ev_H, rot_diff_deg=10.0, trans_diff_m=0.02, non_overlap_frac=0.01)
    assert ok2 and rsn2 == "accept" and sH > sF


def test_accept_2000_impostors_zero_wrong_switches():
    rng = np.random.RandomState(2026)
    wrong = 0
    for _ in range(2000):
        ev_F = {
            "G": float(rng.uniform(0.55, 0.90)),
            "B": float(rng.uniform(0.01, 0.10)),
            "M": float(rng.uniform(0.55, 0.90)),
            "P": float(rng.uniform(0.50, 0.85)),
            "K": float(rng.uniform(0.50, 0.85)),
            "K_avail": True, "K_inliers": 8, "K_cells": 4, "n_tight": 48, "n_cells": 4,
        }
        kind = rng.randint(0, 4)
        if kind == 0:
            ev_H = {**ev_F, "G": ev_F["G"] - float(rng.uniform(0.03, 0.25)), "B": ev_F["B"] + float(rng.uniform(0.03, 0.15))}
        elif kind == 1:
            ev_H = {**ev_F, "G": min(0.95, ev_F["G"] + 0.12), "K": float(rng.uniform(0.0, 0.55)), "K_inliers": 3, "K_cells": 2}
        elif kind == 2:
            ev_H = {**ev_F, "G": min(0.95, ev_F["G"] + 0.12), "K": min(0.95, ev_F["K"] + 0.10), "K_inliers": 4, "K_cells": 3}
            ok, _, _, _ = v4_score_accept_candidate(ev_F, ev_H, rot_diff_deg=45.0, trans_diff_m=0.10)
            if ok:
                wrong += 1
            continue
        else:
            ev_H = {**ev_F, "G": min(0.95, ev_F["G"] + 0.04), "M": min(0.95, ev_F["M"] + 0.04), "P": min(0.95, ev_F["P"] + 0.04), "K": min(0.95, ev_F["K"] + 0.04)}
        ok, _, _, _ = v4_score_accept_candidate(ev_F, ev_H, rot_diff_deg=float(rng.uniform(5, 35)), trans_diff_m=float(rng.uniform(0.01, 0.06)))
        if ok:
            wrong += 1
    assert wrong == 0, f"Impostor wrong switches: {wrong}/2000"


def test_accept_identifiable_32_64px_controls_ge_60pct():
    rng = np.random.RandomState(7)
    wins = 0
    for _ in range(200):
        ev_F = {
            "G": float(rng.uniform(0.15, 0.45)),
            "B": float(rng.uniform(0.12, 0.35)),
            "M": float(rng.uniform(0.20, 0.50)),
            "P": float(rng.uniform(0.15, 0.45)),
            "K": float(rng.uniform(0.05, 0.30)),
            "K_avail": True, "K_inliers": 2, "K_cells": 2, "n_tight": 18, "n_cells": 3,
        }
        ev_H = {
            "G": float(rng.uniform(0.65, 0.92)),
            "B": float(rng.uniform(0.00, 0.08)),
            "M": float(rng.uniform(0.65, 0.92)),
            "P": float(rng.uniform(0.60, 0.90)),
            "K": float(rng.uniform(0.68, 0.95)),
            "K_avail": True, "K_inliers": int(rng.randint(8, 16)), "K_cells": int(rng.randint(4, 8)),
            "n_tight": int(rng.randint(40, 96)), "n_cells": int(rng.randint(4, 8)),
        }
        ok, _, _, _ = v4_score_accept_candidate(ev_F, ev_H, rot_diff_deg=float(rng.uniform(10, 40)), trans_diff_m=float(rng.uniform(0.04, 0.12)))
        if ok:
            wins += 1
    assert wins >= 120, f"Only {wins}/200 controls accepted (<60%)"


def test_sealed_split_disjoint():
    cells = torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3], dtype=torch.int64)
    fit_m, val_m = BayesSurfelV15Tracker._v4_sealed_split(cells)
    assert not bool((fit_m & val_m).any().item())
    assert bool((fit_m | val_m).all().item())
    assert int(val_m.sum().item()) == 5
