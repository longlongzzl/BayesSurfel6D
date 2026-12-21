"""WP-3 Gate: duplicate invariance, raw_depth_match_v2 5-class provenance, zero-padding, N_total, p1_edge_motion."""
from __future__ import annotations

import numpy as np

from bayessurfel.fragment_dominance import pairwise_dominance_from_blocks
from bayessurfel.fragment_nuisance import (
    STATE_ABSTAIN,
    STATE_OCCLUDED,
    STATE_TRACKED,
    WEIGHT_DENOM,
    SupportPartition,
    build_zero_padded_weights,
    classify_edge_motion_block,
    classify_exposure_provenance,
)


def test_raw_depth_match_v2_five_classes() -> None:
    d_base = np.full((32, 32), 0.75, dtype=np.float64)
    d_base[0, 0] = 0.0
    d_same = d_base.copy()
    d_diff = d_base + 0.05
    T0 = np.eye(4)
    T_shift = np.eye(4)
    T_shift[0, 3] = 0.10
    T_close = np.eye(4)
    T_close[0, 3] = 0.005

    assert classify_exposure_provenance(None, d_base) == "unavailable"
    assert classify_exposure_provenance(d_base, np.zeros_like(d_base)) == "unavailable"
    assert classify_exposure_provenance(d_base, d_same, T_a=T0, T_b=T0) == "same"
    assert classify_exposure_provenance(d_base, d_same, T_a=T0, T_b=T_shift) == "conflicting"
    assert classify_exposure_provenance(d_base, d_diff, T_a=T0, T_b=T0, src_frame_a=5, src_frame_b=5) == "potentially_dependent"
    assert classify_exposure_provenance(d_base, d_diff, T_a=T0, T_b=T_close, src_frame_a=5, src_frame_b=6) == "potentially_dependent"
    assert classify_exposure_provenance(d_base, d_diff, T_a=T0, T_b=T_shift, src_frame_a=5, src_frame_b=6) == "distinct"


def test_exact_duplicate_and_zero_padding_invariance() -> None:
    rng = np.random.default_rng(77)
    M, B = 4, 8
    zc1 = rng.integers(-60, 61, size=(M, 2, 1, B), dtype=np.int64)
    zo1 = rng.integers(-10, 11, size=(2, 1, B), dtype=np.int64)
    w_raw = [[[int(x) for x in rng.integers(1, 32, size=B)]], [[int(x) for x in rng.integers(1, 32, size=B)]]]
    w1 = build_zero_padded_weights(w_raw, max_clusters=2, max_reps=1, blocks_per_rep=B)
    at1 = np.ones((2, 1, B), dtype=bool)
    ao1 = np.ones((2, 1, B), dtype=bool)

    D1, m1 = pairwise_dominance_from_blocks(zc1, zo1, w1, at1, ao1, Q=4)

    # Zero-pad to full capacity (C=4, R=2, B=32) -> MUST be bit-identical (NO renormalization!)
    zc4 = np.zeros((M, 4, 2, 32), dtype=np.int64)
    zo4 = np.zeros((4, 2, 32), dtype=np.int64)
    at4 = np.zeros((4, 2, 32), dtype=bool)
    ao4 = np.zeros((4, 2, 32), dtype=bool)
    zc4[:, :2, :1, :B] = zc1
    zo4[:2, :1, :B] = zo1
    at4[:2, :1, :B] = at1
    ao4[:2, :1, :B] = ao1
    w4 = build_zero_padded_weights(w_raw, max_clusters=4, max_reps=2, blocks_per_rep=32)
    D4, m4 = pairwise_dominance_from_blocks(zc4, zo4, w4, at4, ao4, Q=4)
    assert np.array_equal(D1, D4)
    assert np.array_equal(m1, m4)

    # Adding an exact duplicate exposure as rep 1 inside the same cluster MUST leave D unchanged!
    zc4[:, :2, 1:2, :B] = zc1
    zo4[:2, 1:2, :B] = zo1
    at4[:2, 1:2, :B] = at1
    ao4[:2, 1:2, :B] = ao1
    w4[:2, 1:2, :B] = w4[:2, 0:1, :B]
    D_dup, m_dup = pairwise_dominance_from_blocks(zc4, zo4, w4, at4, ao4, Q=4)
    assert np.array_equal(D1, D_dup)
    assert np.array_equal(m1, m_dup)


def test_exclusive_support_partition_dealiasing() -> None:
    sp = SupportPartition(
        n_oob=10, n_invalid=5, n_filtered=3, n_occ=12, n_unknown=20,
        n_match=40, n_free=6, n_residual=4, identity_confidence=0.91,
    )
    assert sp.n_total == 100
    assert sp.n_observable == 50
    assert abs(sp.observable_fraction - 0.50) < 1e-12
    assert abs(sp.geometric_inlier_ratio - 0.80) < 1e-12
    assert sp.identity_confidence == 0.91

    sp_zero = SupportPartition(1, 2, 3, 4, 5, 0, 0, 0, identity_confidence=None)
    assert sp_zero.geometric_inlier_ratio is None


def test_p1_edge_motion_abstention_into_pb() -> None:
    # Well-conditioned orthogonal normals with consistent outward motion -> accepted
    n_good = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1]], dtype=np.float64)
    f_good = n_good * 2.0
    st, pb = classify_edge_motion_block(n_good, f_good)
    assert st == "accepted" and pb == (STATE_TRACKED, STATE_OCCLUDED)

    # Collinear normals -> underconstrained abstention
    n_col = np.array([[1, 0], [1, 0], [1, 0], [1, 0]], dtype=np.float64)
    st, pb = classify_edge_motion_block(n_col, n_col * 2.0)
    assert st == "underconstrained" and pb == (STATE_ABSTAIN,)

    # Purely tangential motion -> abstention
    f_tan = np.stack([-n_good[:, 1], n_good[:, 0]], axis=1) * 3.0
    st, pb = classify_edge_motion_block(n_good, f_tan)
    assert st == "tangential" and pb == (STATE_ABSTAIN,)

    # Conflicting normal motion signs (50/50) -> conflict abstention
    f_conf = n_good * np.array([[2], [-2], [2], [-2], [2], [-2]], dtype=np.float64)
    st, pb = classify_edge_motion_block(n_good, f_conf)
    assert st == "conflict" and pb == (STATE_ABSTAIN,)
