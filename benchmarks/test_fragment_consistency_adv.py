"""Adversarial regression tests for multi-reference fragment consistency.

Covers opposite-sign axial offsets that previously canceled under a signed median,
two-good-one-bad majority masking, duplicate exposures with renamed `view_id`,
duplicate of the current view, same-exposure conflicting transforms, overflow shifts
beyond `tip_search_margin_m`, stale `verify_result` cache reuse, and inferred
foreign-trajectory rejection when `trajectory_id=None`.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bayessurfel.fragment_consistency import ConsistencyConfig, audit_fragment_consistency
from bayessurfel.fragment_verify import CalibratedView, verify_fragments
from test_fragment_consistency import _bp_cyl, _look_at, _render_cylinders


def _tr(vec) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, 3] = np.asarray(vec, dtype=np.float64)
    return M


def _make_long_rod_scene(tid: str | None = "syn_long"):
    """320 mm long, 6 mm radius bilateral-free rod with central gap occlusion."""
    H, W = 120, 420
    K = np.array([[420.0, 0.0, 210.0], [0.0, 420.0, 60.0], [0.0, 0.0, 1.0]])
    ctr = np.array([0.0, 0.0, 0.0])
    ax = np.array([1.0, 0.0, 0.0])
    cyl = (ctr, ax, -0.160, 0.160, 0.006)
    occ_box = (np.array([-0.014, -0.025, 0.018]), np.array([0.018, 0.025, 0.032]))

    T_cur = _look_at(np.array([0.0, -0.02, 0.38]), ctr)
    d_cur = _render_cylinders(H, W, K, T_cur, [cyl], bg_depth=0.55, boxes=[occ_box])
    d_free_gap = _render_cylinders(H, W, K, T_cur, [
        (ctr, ax, -0.160, -0.015, 0.006),
        (ctr, ax, 0.019, 0.160, 0.006),
    ], bg_depth=0.55)
    f1 = _bp_cyl(d_cur, K, T_cur, ctr, ax, -0.160, -0.015, 0.006)
    f2 = _bp_cyl(d_cur, K, T_cur, ctr, ax, 0.019, 0.160, 0.006)

    def _ref(vid: str, cam_pos, shift_x: float = 0.0) -> CalibratedView:
        Twc = _look_at(np.asarray(cam_pos, dtype=np.float64), ctr)
        dr = _render_cylinders(H, W, K, Twc, [cyl], bg_depth=0.55)
        return CalibratedView(vid, dr, K, Twc, _tr([shift_x, 0.0, 0.0]), (0.05, 0.60), tid)

    c = CalibratedView("cur", d_cur, K, T_cur, None, (0.05, 0.60), tid)
    c_gap = CalibratedView("cur", d_free_gap, K, T_cur, None, (0.05, 0.60), tid)
    a = _ref("A", [-0.03, -0.04, 0.39], 0.0)
    b = _ref("B", [0.03, 0.04, 0.39], 0.0)
    return dict(f1=f1, f2=f2), c, c_gap, a, b, _ref


def _p12(res):
    return next(p for p in res.pairs if p.pair == ("f1", "f2"))


def test_long_rod_opposed_and_majority_masked_offsets():
    fr, c, _, a, b, mk_ref = _make_long_rod_scene()
    pos = _p12(audit_fragment_consistency(fr, [c], [a, b], trajectory_id="syn_long"))
    assert pos.allow_geometry_transfer and pos.evidence_tier == "geometry_transfer_supported"
    assert (pos.n_ref_unique, pos.n_ref_duplicates, pos.n_ref_consistent) == (2, 0, 2)

    one = _p12(audit_fragment_consistency(fr, [c], [a], trajectory_id="syn_long"))
    assert one.identity_credible and not one.allow_geometry_transfer
    assert one.evidence_tier == "credible_identity_needs_view"

    bad_m = mk_ref("BM", [-0.025, 0.035, 0.39], -0.010)
    bad_p = mk_ref("BP", [0.025, -0.035, 0.39], +0.010)
    for bv in (bad_m, bad_p):
        pb = _p12(audit_fragment_consistency(fr, [c], [bv], trajectory_id="syn_long"))
        assert not pb.allow_geometry_transfer and pb.evidence_tier == "contradictory_views"
        assert pb.n_ref_inconsistent == 1

    # Opposite -10/+10 mm: previously canceled under signed median
    opp = _p12(audit_fragment_consistency(fr, [c], [bad_m, bad_p], trajectory_id="syn_long"))
    assert not opp.allow_geometry_transfer and not opp.identity_credible
    assert opp.evidence_tier == "contradictory_views"
    assert opp.ref_consistency == "all_inconsistent" and opp.n_ref_inconsistent == 2
    assert opp.axial is not None and opp.axial.tip_shift_exceeded and opp.axial.tip_shift_spread_exceeded
    assert opp.axial.max_abs_tip_shift_m is not None and opp.axial.max_abs_tip_shift_m >= 0.008
    assert set(opp.axial.tip_inconsistent_views) == {"BM", "BP"}

    # Two good + one bad (-10 mm and +10 mm): previously masked by 3-view median
    for bv in (bad_m, bad_p):
        tgb = _p12(audit_fragment_consistency(fr, [c], [a, b, bv], trajectory_id="syn_long"))
        assert not tgb.allow_geometry_transfer and not tgb.identity_credible
        assert tgb.evidence_tier == "contradictory_views" and tgb.ref_consistency == "contradictory"
        assert tgb.n_ref_consistent == 2 and tgb.n_ref_inconsistent == 1
        vm = next(m for m in tgb.per_view if m.view_id == bv.view_id)
        assert vm.status == "inconsistent_axial_tip"

    # Opposite small -3/+3 mm (each <= 5 mm individually, spread ~6 mm > 5 mm)
    sm_m = mk_ref("SM", [-0.02, 0.03, 0.39], -0.003)
    sm_p = mk_ref("SP", [0.02, -0.03, 0.39], +0.003)
    opp_sm = _p12(audit_fragment_consistency(fr, [c], [sm_m, sm_p], trajectory_id="syn_long"))
    assert not opp_sm.allow_geometry_transfer and opp_sm.evidence_tier == "contradictory_views"
    assert "axial_free_end_tip_spread_exceeded" in opp_sm.block_reasons

    # Large overflow shift (+30 mm / -30 mm > tip_search_margin_m=20 mm)
    for sx in (-0.030, +0.030):
        ov = mk_ref("OV", [0.01, 0.02, 0.39], sx)
        po = _p12(audit_fragment_consistency(fr, [c], [ov], trajectory_id="syn_long"))
        assert not po.allow_geometry_transfer and po.evidence_tier == "contradictory_views"


def test_duplicate_exposures_do_not_inflate_evidence():
    fr, c, _, a, b, _ = _make_long_rod_scene()
    a_dup = CalibratedView("A_renamed", a.depth_m, a.K, a.T_world_cam, a.T_cur_from_view, a.depth_range, a.trajectory_id)
    dup = _p12(audit_fragment_consistency(fr, [c], [a, a_dup], trajectory_id="syn_long"))
    assert dup.identity_credible and not dup.allow_geometry_transfer
    assert dup.evidence_tier == "credible_identity_needs_view"
    assert dup.ref_consistency == "single_view_consistent"
    assert (dup.n_ref_total, dup.n_ref_unique, dup.n_ref_duplicates, dup.n_ref_consistent) == (2, 1, 1, 1)
    assert "duplicate_ref_exposures=1" in dup.info_flags

    # Duplicate of current view placed into reference_views must not count as independent ref
    c_dup = CalibratedView("cur_as_ref", c.depth_m, c.K, c.T_world_cam, None, c.depth_range, c.trajectory_id)
    dc = _p12(audit_fragment_consistency(fr, [c], [a, c_dup], trajectory_id="syn_long"))
    assert not dc.allow_geometry_transfer and dc.n_ref_consistent == 1 and dc.n_ref_duplicates == 1

    # Same raw exposure duplicated with a conflicting shifted transform must flag contradictory
    a_shift = CalibratedView("A_shifted", a.depth_m, a.K, a.T_world_cam, _tr([0.010, 0.0, 0.0]), a.depth_range, a.trajectory_id)
    ds = _p12(audit_fragment_consistency(fr, [c], [a, a_shift], trajectory_id="syn_long"))
    assert not ds.allow_geometry_transfer and ds.evidence_tier == "contradictory_views"
    assert ds.ref_consistency == "contradictory"

    # Two distinct views + duplicate of A still passes with n_ref_consistent=2
    ok = _p12(audit_fragment_consistency(fr, [c], [a, a_dup, b], trajectory_id="syn_long"))
    assert ok.allow_geometry_transfer and (ok.n_ref_unique, ok.n_ref_duplicates, ok.n_ref_consistent) == (2, 1, 2)

    # Permutation and SE(3) invariance on duplicate exposure
    base_d = audit_fragment_consistency(fr, [c], [a, a_dup], trajectory_id="syn_long").to_dict()
    assert audit_fragment_consistency(fr, [c], [a_dup, a], trajectory_id="syn_long").to_dict() == base_d
    rng = np.random.default_rng(7)
    R = Rotation.random(random_state=rng).as_matrix()
    t = rng.uniform(-2.0, 2.0, size=3)
    Tse = np.eye(4); Tse[:3, :3] = R; Tse[:3, 3] = t
    Tinv = np.linalg.inv(Tse)
    fr_t = {k: v @ R.T + t for k, v in fr.items()}
    tx = lambda v: CalibratedView(v.view_id, v.depth_m, v.K, Tse @ v.T_world_cam, Tse @ v.T_cur_from_view @ Tinv, v.depth_range, v.trajectory_id)
    dup_t = _p12(audit_fragment_consistency(fr_t, [tx(c)], [tx(a), tx(a_dup)], trajectory_id="syn_long"))
    assert (dup_t.n_ref_unique, dup_t.n_ref_duplicates, dup_t.n_ref_consistent, dup_t.allow_geometry_transfer) == (1, 1, 1, False)


def test_stale_verify_result_and_inferred_trajectory_binding():
    fr, c, c_gap, a, b, _ = _make_long_rod_scene(tid="syn_long")
    vr_old = verify_fragments(fr, [c], [a, b])
    res_same = audit_fragment_consistency(fr, [c], [a, b], verify_result=vr_old)
    res_fresh = audit_fragment_consistency(fr, [c], [a, b])
    assert not res_same.verify_result_recomputed and res_same.to_dict() == res_fresh.to_dict()

    # Stale cache when gap changes from occluded to free space -> recomputed and rejected
    res_stale = audit_fragment_consistency(fr, [c_gap], [a, b], verify_result=vr_old)
    assert res_stale.verify_result_recomputed
    assert "stale_verify_result_recomputed" in res_stale.caveats
    ps = _p12(res_stale)
    assert not ps.allow_geometry_transfer and ps.evidence_tier == "rejected_identity"
    assert ps.identity_status == "rejected_free_space"

    # Opt-in strict mode raises ValueError on stale cache
    with pytest.raises(ValueError, match="does not match fresh"):
        audit_fragment_consistency(fr, [c_gap], [a, b], verify_result=vr_old,
                                   consistency_config=ConsistencyConfig(reject_stale_verify_result=True))

    # Inferred foreign trajectory rejected even when explicit trajectory_id=None
    vr_foreign = replace(vr_old, trajectory_id="unrelated")
    with pytest.raises(ValueError, match="trajectory_id mismatch"):
        audit_fragment_consistency(fr, [c], [a, b], verify_result=vr_foreign)

    # None-trajectory inputs + tagged cache also rejected
    fr_n, c_n, _, a_n, b_n, _ = _make_long_rod_scene(tid=None)
    with pytest.raises(ValueError, match="trajectory_id mismatch"):
        audit_fragment_consistency(fr_n, [c_n], [a_n, b_n], verify_result=vr_foreign)

    # Untagged cache + tagged inputs: recomputed by default, raises ValueError in strict mode
    vr_untagged = verify_fragments(fr_n, [c_n], [a_n, b_n])
    res_ut = audit_fragment_consistency(fr, [c], [a, b], verify_result=vr_untagged)
    assert res_ut.verify_result_recomputed
    with pytest.raises(ValueError, match="does not match fresh"):
        audit_fragment_consistency(fr, [c], [a, b], verify_result=vr_untagged,
                                   consistency_config=ConsistencyConfig(reject_stale_verify_result=True))


def test_metadata_edited_duplicate_exposures_and_complementary_ends():
    fr, c, _, a, b, mk_ref = _make_long_rod_scene()
    K_exact = a.K.copy(); K_exact[0, 0] += 0.123456789
    K_f32 = K_exact.astype(np.float32).astype(np.float64)
    assert 0.0 < float(np.max(np.abs(K_f32 - K_exact))) < 1e-4
    a_k = CalibratedView("Ak0", a.depth_m, K_exact, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long")
    K_1e4 = a.K.copy(); K_1e4[0, 0] += 1e-4
    K_bad5 = a.K.copy(); K_bad5[0, 0] += 5.0
    d_f32 = a.depth_m.astype(np.float32).astype(np.float64)
    d_mask_bg = np.where(a.depth_m > 0.45, 0.0, a.depth_m)
    d_bg_rw = np.where(a.depth_m > 0.45, 0.59, a.depth_m)
    d_corner = a.depth_m.copy(); d_corner[0, 0] = 0.48
    a_corner = CalibratedView("Ac", d_corner, a.K, a.T_world_cam, a.T_cur_from_view, (0.05, 0.50), "syn_long")
    a_corner_rng = CalibratedView("Ac_r", d_corner, a.K, a.T_world_cam, a.T_cur_from_view, (0.05, 0.45), "syn_long")

    # All 10 metadata/post-processing copy variants must NOT inflate to allow_geometry_transfer
    copy_cases = [
        ("ref_range_no_bg", [a, CalibratedView("A2", a.depth_m, a.K, a.T_world_cam, a.T_cur_from_view, (0.05, 0.45), "syn_long")]),
        ("corner_range_twin", [a_corner, a_corner_rng]),
        ("ref_K_1e-4", [a, CalibratedView("A2", a.depth_m, K_1e4, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long")]),
        ("float32_K_twin", [a_k, CalibratedView("A2", a.depth_m, K_f32, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long")]),
        ("depth_f32_twin", [a, CalibratedView("A2", d_f32, a.K, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long")]),
        ("depth_masked_bg", [a, CalibratedView("A2", d_mask_bg, a.K, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long")]),
        ("depth_bg_rewritten", [a, CalibratedView("A2", d_bg_rw, a.K, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long")]),
        ("cur_range_no_bg", [a, CalibratedView("C2", c.depth_m, c.K, c.T_world_cam, None, (0.05, 0.45), "syn_long")]),
        ("cur_K_1e-4", [a, CalibratedView("C2", c.depth_m, K_1e4, c.T_world_cam, None, c.depth_range, "syn_long")]),
        ("cur_Tdelta_1mm", [a, CalibratedView("C2", c.depth_m, c.K, c.T_world_cam, _tr([0.001, 0, 0]), c.depth_range, "syn_long")]),
    ]
    for name, rv in copy_cases:
        p = _p12(audit_fragment_consistency(fr, [c], rv, trajectory_id="syn_long"))
        assert not p.allow_geometry_transfer, f"{name} unexpectedly allowed transfer!"
        assert p.n_ref_unique == 1 and p.n_ref_duplicates == 1, f"{name}: u={p.n_ref_unique} d={p.n_ref_duplicates}"

    # Split disjoint left/right mask of the exact same frame & pose must deduplicate
    dl, dr = a.depth_m.copy(), a.depth_m.copy()
    dl[:, 210:] = 0.0; dr[:, :210] = 0.0
    ps = _p12(audit_fragment_consistency(fr, [c], [
        CalibratedView("AL", dl, a.K, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long"),
        CalibratedView("AR", dr, a.K, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long"),
    ], trajectory_id="syn_long"))
    assert ps.n_ref_unique == 1 and not ps.allow_geometry_transfer

    # Genuine calibration conflict (5 px) and pose conflict (1 mm) on same raw exposure -> contradictory
    pk = _p12(audit_fragment_consistency(fr, [c], [
        a, CalibratedView("Ak", a.depth_m, K_bad5, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long"), b,
    ], trajectory_id="syn_long"))
    assert not pk.allow_geometry_transfer and pk.evidence_tier == "contradictory_views"
    assert "duplicate_exposure_calibration_conflict" in pk.block_reasons
    pt = _p12(audit_fragment_consistency(fr, [c], [
        a, CalibratedView("Ct", c.depth_m, c.K, c.T_world_cam, _tr([0.001, 0, 0]), c.depth_range, "syn_long"), b,
    ], trajectory_id="syn_long"))
    assert not pt.allow_geometry_transfer and pt.evidence_tier == "contradictory_views"
    assert "duplicate_exposure_pose_conflict" in pt.block_reasons

    # Harmless float32 K twin alongside 2nd real view B still passes
    pok = _p12(audit_fragment_consistency(fr, [c], [
        a_k, CalibratedView("Af", a.depth_m, K_f32, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long"), b,
    ], trajectory_id="syn_long"))
    assert pok.allow_geometry_transfer and pok.n_ref_unique == 2 and pok.n_ref_duplicates == 1

    # Distinct cameras seeing complementary ends (one masks left tip, one masks right tip) remain distinct
    da_r = a.depth_m.copy(); da_r[:, :90] = 0.0
    db_l = b.depth_m.copy(); db_l[:, 330:] = 0.0
    pcomp = _p12(audit_fragment_consistency(fr, [c], [
        CalibratedView("Ar", da_r, a.K, a.T_world_cam, a.T_cur_from_view, a.depth_range, "syn_long"),
        CalibratedView("Bl", db_l, b.K, b.T_world_cam, b.T_cur_from_view, b.depth_range, "syn_long"),
    ], trajectory_id="syn_long"))
    assert pcomp.allow_geometry_transfer and pcomp.n_ref_unique == 2 and pcomp.n_ref_duplicates == 0

    # SE(3) + order invariance on corner_range_twin, float32_K_twin, cur_Tdelta_1mm
    rng = np.random.default_rng(127)
    for name in ("corner_range_twin", "float32_K_twin", "cur_Tdelta_1mm"):
        rv = dict(copy_cases)[name]
        for _ in range(4):
            R = Rotation.random(random_state=rng).as_matrix()
            t = rng.uniform(-2.0, 2.0, size=3)
            Tse = np.eye(4); Tse[:3, :3] = R; Tse[:3, 3] = t; Tinv = np.linalg.inv(Tse)
            fr_t = {k: v @ R.T + t for k, v in fr.items()}
            tx = lambda v, nid: CalibratedView(nid, v.depth_m, v.K, Tse @ v.T_world_cam, Tse @ v.T_cur_from_view @ Tinv, v.depth_range, v.trajectory_id)
            pr = _p12(audit_fragment_consistency(fr_t, [tx(c, "cc")], [tx(rv[1], "z1"), tx(rv[0], "a0")], trajectory_id="syn_long"))
            assert not pr.allow_geometry_transfer and pr.n_ref_unique == 1 and pr.n_ref_duplicates == 1
