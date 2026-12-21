"""Unit & invariance tests for `bayessurfel.fragment_consistency` (pure CPU, no I/O)."""
from __future__ import annotations

import inspect
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from bayessurfel.fragment_consistency import (
    ConsistencyConfig,
    FragmentConsistencyResult,
    audit_fragment_consistency,
)
from bayessurfel.fragment_verify import (
    CalibratedView,
    VerifyConfig,
    audit_fragment_consistency as verify_reexport_audit,
    verify_fragments,
)


def _look_at(cam_pos: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    u_ref = np.array([0.0, 0.0, 1.0]) if up is None else np.asarray(up, dtype=np.float64)
    z = target - cam_pos
    z /= np.linalg.norm(z)
    if abs(float(z @ u_ref)) > 0.98:
        u_ref = np.array([0.0, 1.0, 0.0])
    x = np.cross(z, u_ref)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([x, y, z])
    T[:3, 3] = cam_pos
    return T


def _render_cylinders(
    H: int, W: int, K: np.ndarray, T_wc: np.ndarray,
    cyls: list[tuple[np.ndarray, np.ndarray, float, float, float]],
    bg_depth: float = 0.45, boxes: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Exact analytical ray-cast depth map for finite cylinders (and optional AABBs)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dirs_c = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx)], axis=-1)
    R = T_wc[:3, :3]
    ro = T_wc[:3, 3]
    rd = dirs_c @ R.T
    z_best = np.full((H, W), bg_depth, dtype=np.float64)
    for ctr, ax, u0, u1, rad in cyls:
        ax = ax / np.linalg.norm(ax)
        oc = ro - ctr
        rd_a = rd @ ax
        oc_a = float(oc @ ax)
        rd_p = rd - rd_a[..., None] * ax
        oc_p = oc - oc_a * ax
        A = np.sum(rd_p * rd_p, axis=-1)
        B = 2.0 * (rd_p @ oc_p)
        C = float(oc_p @ oc_p) - rad * rad
        disc = B * B - 4.0 * A * C
        ok = (disc >= 0.0) & (A > 1e-12)
        sd = np.sqrt(np.maximum(disc, 0.0))
        for sgn in (-1.0, 1.0):
            t = np.where(ok, (-B + sgn * sd) / (2.0 * np.maximum(A, 1e-12)), math.inf)
            u_hit = oc_a + t * rd_a
            hit = ok & (t > 0.02) & (u_hit >= u0) & (u_hit <= u1)
            z_best = np.where(hit & (t < z_best), t, z_best)
        for u_cap in (u0, u1):
            t = np.where(np.abs(rd_a) > 1e-9, (u_cap - oc_a) / np.where(np.abs(rd_a) > 1e-9, rd_a, 1.0), math.inf)
            ph = ro + t[..., None] * rd - (ctr + u_cap * ax)
            hit = (t > 0.02) & (np.sum(ph * ph, axis=-1) <= rad * rad)
            z_best = np.where(hit & (t < z_best), t, z_best)
    if boxes:
        for bmin, bmax in boxes:
            inv = 1.0 / np.where(np.abs(rd) > 1e-12, rd, 1e-12)
            t1 = (bmin - ro) * inv
            t2 = (bmax - ro) * inv
            tmin = np.max(np.minimum(t1, t2), axis=-1)
            tmax = np.min(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.02))
            z_best = np.where(hit & (tmin < z_best), tmin, z_best)
    return z_best


def _bp_cyl(d: np.ndarray, K: np.ndarray, T_wc: np.ndarray, ctr: np.ndarray,
            ax: np.ndarray, u0: float, u1: float, rad: float) -> np.ndarray:
    H, W = d.shape
    yy, xx = np.nonzero((d > 0.04) & (d < 0.40))
    dd = d[yy, xx]
    pw = np.stack([(xx - K[0, 2]) * dd / K[0, 0], (yy - K[1, 2]) * dd / K[1, 1], dd], axis=1) @ T_wc[:3, :3].T + T_wc[:3, 3]
    rel = pw - ctr
    u = rel @ ax
    rr = np.linalg.norm(rel - u[:, None] * ax, axis=1)
    return pw[(u >= u0 - 0.001) & (u <= u1 + 0.001) & (rr <= rad + 0.0015)]


def _make_scene(end_boxes: list[tuple[np.ndarray, np.ndarray]] | None = None, tid: str = "syn_01"):
    H, W = 120, 160
    K = np.array([[220.0, 0.0, 80.0], [0.0, 220.0, 60.0], [0.0, 0.0, 1.0]])
    ctr_l = np.array([0.0, 0.0, 0.0])
    ax_l = np.array([1.0, 0.0, 0.0])
    # Slightly asymmetric radii/lengths so PCA axis sign is permutation-invariant
    cyl_low = (ctr_l, ax_l, -0.055, 0.055, 0.007)
    cyl_top = (np.array([0.004, 0.0, 0.022]), np.array([0.0, 1.0, 0.0]), -0.050, 0.050, 0.0065)
    T_cur = _look_at(np.array([-0.06, -0.10, 0.16]), np.array([0.0, 0.0, 0.005]))
    d_cur = _render_cylinders(H, W, K, T_cur, [cyl_low, cyl_top], boxes=end_boxes)
    # Split lower rod into two fragments around the crossing occluder (u in [-0.006, +0.014])
    f_a = _bp_cyl(d_cur, K, T_cur, ctr_l, ax_l, -0.055, -0.012, 0.007)
    f_b = _bp_cyl(d_cur, K, T_cur, ctr_l, ax_l, 0.018, 0.055, 0.007)
    f_top = _bp_cyl(d_cur, K, T_cur, cyl_top[0], cyl_top[1], -0.050, 0.050, 0.0065)

    # Two consistent reference views seeing the full lower rod (oblique from +Y and -Y)
    T_r0 = _look_at(np.array([0.02, -0.11, 0.17]), np.array([0.0, 0.0, 0.0]))
    T_r1 = _look_at(np.array([-0.03, 0.11, 0.17]), np.array([0.0, 0.0, 0.0]))
    # Shift world frame of r0 by M0=[-0.008, 0, 0] and r1 by M1=[-0.002, 0, 0]
    def _tr(v):
        M = np.eye(4); M[:3, 3] = v; return M
    M0, M1 = _tr([-0.008, 0.0, 0.0]), _tr([-0.002, 0.0, 0.0])
    d_r0 = _render_cylinders(H, W, K, T_r0, [cyl_low], boxes=end_boxes)
    d_r1 = _render_cylinders(H, W, K, T_r1, [cyl_low], boxes=end_boxes)
    # Fully occluded reference view (opaque wall right in front of camera)
    T_occ = _look_at(np.array([0.0, 0.0, 0.18]), np.array([0.0, 0.0, 0.0]))
    d_occ = np.full((H, W), 0.10, dtype=np.float64)
    # OOB reference view (looking away)
    T_oob = _look_at(np.array([0.0, 0.0, 0.18]), np.array([0.0, 0.0, 0.50]))
    d_oob = np.full((H, W), 0.40, dtype=np.float64)

    cur = [CalibratedView("c0", d_cur, K, T_cur, None, (0.04, 0.48), tid)]
    r0 = CalibratedView("r0", d_r0, K, np.linalg.inv(M0) @ T_r0, M0, (0.04, 0.48), tid)
    r1 = CalibratedView("r1", d_r1, K, np.linalg.inv(M1) @ T_r1, M1, (0.04, 0.48), tid)
    rocc = CalibratedView("rocc", d_occ, K, T_occ, None, (0.04, 0.48), tid)
    roob = CalibratedView("roob", d_oob, K, T_oob, None, (0.04, 0.48), tid)
    return dict(f_a=f_a, f_b=f_b, f_top=f_top), cur, r0, r1, rocc, roob, M0, M1, tid


def _ang_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), float(a @ b))))


def test_zero_forbidden_imports_and_backward_compat():
    for mod in ("torch", "cv2", "sapien", "bayessurfel.xfeat_fast"):
        assert mod not in sys.modules
    assert verify_reexport_audit is audit_fragment_consistency
    # Both import orders must succeed cleanly in a fresh Python interpreter
    pkg_root = str(Path(__file__).resolve().parents[1])
    for stmt in (
        "from bayessurfel.fragment_consistency import audit_fragment_consistency as a; from bayessurfel.fragment_verify import audit_fragment_consistency as b; assert a is b",
        "from bayessurfel.fragment_verify import audit_fragment_consistency as a; from bayessurfel.fragment_consistency import audit_fragment_consistency as b; assert a is b",
    ):
        subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {pkg_root!r}); {stmt}"], check=True)
    sig = inspect.signature(verify_fragments)
    assert list(sig.parameters) == [
        "fragments", "current_views", "reference_views",
        "config", "occluder_clouds", "trajectory_id", "up_axis_w",
    ]
    assert sig.parameters["reference_views"].default == ()
    fr, cur, r0, r1, _, _, _, _, tid = _make_scene()
    vr1 = verify_fragments(fr, cur, [r0, r1], trajectory_id=tid)
    assert vr1.schema_version == "bayessurfel_fragment_verify_v1"
    res_fresh = audit_fragment_consistency(fr, cur, [r0, r1], trajectory_id=tid)
    res_reuse = audit_fragment_consistency(fr, cur, [r0, r1], verify_result=vr1, trajectory_id=tid)
    assert res_fresh.verify_result.to_dict() == vr1.to_dict()
    assert res_fresh.to_dict() == res_reuse.to_dict()
    json.dumps(res_fresh.to_dict(), allow_nan=False)


def test_bilateral_free_and_normal_occlusion():
    fr, cur, r0, r1, rocc, roob, _, _, tid = _make_scene()
    res = audit_fragment_consistency(fr, cur, [r0, r1], trajectory_id=tid)
    p = next(x for x in res.pairs if x.pair == ("f_a", "f_b"))
    assert p.identity_decision == "accepted" and p.identity_credible
    assert p.axial is not None and p.axial.axial_status == "bilateral_observable"
    assert not p.axial.roll_observable
    assert p.allow_geometry_transfer and p.evidence_tier == "geometry_transfer_supported"
    assert not p.needs_additional_view and p.ref_consistency == "consistent"

    # Valid + fully occluded ref must NOT reject normal occlusion or mark contradictory
    res_vo = audit_fragment_consistency(fr, cur, [r0, rocc], trajectory_id=tid)
    po = next(x for x in res_vo.pairs if x.pair == ("f_a", "f_b"))
    assert po.identity_credible and po.ref_consistency == "single_view_consistent"
    assert po.n_ref_occluded == 1 and po.n_ref_inconsistent == 0
    assert po.evidence_tier == "credible_identity_needs_view" and not res_vo.contradictory_pairs

    # Two valid + occluded + OOB still supports geometry transfer
    res_all = audit_fragment_consistency(fr, cur, [r0, r1, rocc, roob], trajectory_id=tid)
    pa = next(x for x in res_all.pairs if x.pair == ("f_a", "f_b"))
    assert pa.allow_geometry_transfer and pa.n_ref_consistent == 2 and pa.n_ref_occluded == 1 and pa.n_ref_oob == 1

    # Relaxed min_consistent_ref_views=1 allows single valid + occluded
    res_r1 = audit_fragment_consistency(fr, cur, [r0, rocc], trajectory_id=tid,
                                        consistency_config=ConsistencyConfig(min_consistent_ref_views=1))
    pr1 = next(x for x in res_r1.pairs if x.pair == ("f_a", "f_b"))
    assert pr1.allow_geometry_transfer and "single_informative_reference_view" in pr1.info_flags


def test_one_sided_and_unobservable_ends():
    b_pos = (np.array([0.056, -0.04, -0.04]), np.array([0.08, 0.04, 0.06]))
    b_neg = (np.array([-0.08, -0.04, -0.04]), np.array([-0.056, 0.04, 0.06]))
    fr1, cur1, r01, r11, _, _, _, _, tid = _make_scene(end_boxes=[b_pos])
    p1 = next(x for x in audit_fragment_consistency(fr1, cur1, [r01, r11], trajectory_id=tid).pairs if x.pair == ("f_a", "f_b"))
    assert p1.identity_credible and p1.axial is not None and p1.axial.axial_status == "one_sided_only"
    assert not p1.allow_geometry_transfer and p1.needs_additional_view and p1.evidence_tier == "credible_identity_needs_view"
    p1r = next(x for x in audit_fragment_consistency(
        fr1, cur1, [r01, r11], trajectory_id=tid,
        consistency_config=ConsistencyConfig(require_bilateral_axial_for_transfer=False),
    ).pairs if x.pair == ("f_a", "f_b"))
    assert p1r.allow_geometry_transfer

    fr2, cur2, r02, r12, _, _, _, _, tid = _make_scene(end_boxes=[b_pos, b_neg])
    p2 = next(x for x in audit_fragment_consistency(fr2, cur2, [r02, r12], trajectory_id=tid).pairs if x.pair == ("f_a", "f_b"))
    assert p2.identity_credible and p2.axial is not None and p2.axial.axial_status == "unobservable"
    assert not p2.allow_geometry_transfer and p2.needs_additional_view and len(p2.axial.unconstrained_axes_w) == 2


def test_bidirectional_injections_and_swapped_refs():
    b_pos = (np.array([0.056, -0.04, -0.04]), np.array([0.08, 0.04, 0.06]))
    fr, cur, r0, r1, _, _, M0, M1, tid = _make_scene(end_boxes=[b_pos])
    # Swapped reference transforms (M0 <-> M1, 6 mm shift)
    r0_sw = CalibratedView("r0", r0.depth_m, r0.K, r0.T_world_cam, M1, r0.depth_range, tid)
    r1_sw = CalibratedView("r1", r1.depth_m, r1.K, r1.T_world_cam, M0, r1.depth_range, tid)
    ps = next(x for x in audit_fragment_consistency(fr, cur, [r0_sw, r1_sw], trajectory_id=tid).pairs if x.pair == ("f_a", "f_b"))
    assert not ps.identity_credible and not ps.allow_geometry_transfer and ps.evidence_tier == "contradictory_views"

    # Mixed valid + bad
    pm = next(x for x in audit_fragment_consistency(fr, cur, [r0, r1_sw], trajectory_id=tid).pairs if x.pair == ("f_a", "f_b"))
    assert pm.ref_consistency == "contradictory" and not pm.allow_geometry_transfer and pm.evidence_tier == "contradictory_views"

    # Bidirectional axial +/-10 mm on point clouds (even when +10 mm slides into wall!)
    for du in (-0.010, 0.010):
        sh = np.array([du, 0.0, 0.0])
        frs = dict(f_a=fr["f_a"] + sh, f_b=fr["f_b"] + sh, f_top=fr["f_top"])
        pa = next(x for x in audit_fragment_consistency(frs, cur, [r0, r1], trajectory_id=tid).pairs if x.pair == ("f_a", "f_b"))
        assert not pa.allow_geometry_transfer and not pa.identity_credible and pa.evidence_tier == "contradictory_views"

    # Bidirectional lateral +/-4 mm on r0 transform
    for dy in (-0.004, 0.004):
        Mb = M0.copy(); Mb[1, 3] += dy
        rb = CalibratedView("r0", r0.depth_m, r0.K, r0.T_world_cam, Mb, r0.depth_range, tid)
        pl = next(x for x in audit_fragment_consistency(fr, cur, [rb], trajectory_id=tid).pairs if x.pair == ("f_a", "f_b"))
        assert not pl.allow_geometry_transfer and pl.evidence_tier == "contradictory_views"


def test_missing_views_and_validation_errors():
    fr, cur, r0, _, rocc, roob, _, _, tid = _make_scene()
    for rv, exp_rc in (([], "no_reference_views"), ([rocc], "insufficient_occluded"), ([roob], "insufficient_oob")):
        res = audit_fragment_consistency(fr, cur, rv, trajectory_id=tid)
        p = next(x for x in res.pairs if x.pair == ("f_a", "f_b"))
        assert p.ref_consistency == exp_rc and p.evidence_tier == "insufficient_views"
        assert p.needs_additional_view and not p.allow_geometry_transfer and not res.contradictory_pairs
    bad_v = CalibratedView("r_other", r0.depth_m, r0.K, r0.T_world_cam, r0.T_cur_from_view, r0.depth_range, "other_traj")
    with pytest.raises(ValueError, match="cross-trajectory"):
        audit_fragment_consistency(fr, cur, [bad_v], trajectory_id=tid)
    with pytest.raises(ValueError):
        ConsistencyConfig(min_consistent_ref_views=0)
    with pytest.raises(ValueError):
        ConsistencyConfig(end_probe_offsets_m=(0.010, 0.005))


def test_camera_order_and_se3_invariance():
    b_pos = (np.array([0.056, -0.04, -0.04]), np.array([0.08, 0.04, 0.06]))
    fr, cur, r0, r1, rocc, _, _, _, tid = _make_scene(end_boxes=[b_pos])
    c_extra = CalibratedView("c1", cur[0].depth_m, cur[0].K, cur[0].T_world_cam, None, cur[0].depth_range, tid)
    base = audit_fragment_consistency(fr, [cur[0], c_extra], [r0, r1, rocc], trajectory_id=tid).to_dict()
    for cp in itertools.permutations([cur[0], c_extra]):
        for rp in itertools.permutations([r0, r1, rocc]):
            cur_d = audit_fragment_consistency(fr, list(cp), list(rp), trajectory_id=tid).to_dict()
            assert cur_d == base
    # Rename view_ids -> aggregate statuses & counts invariant
    r0n = CalibratedView("z_ref", r0.depth_m, r0.K, r0.T_world_cam, r0.T_cur_from_view, r0.depth_range, tid)
    r1n = CalibratedView("a_ref", r1.depth_m, r1.K, r1.T_world_cam, r1.T_cur_from_view, r1.depth_range, tid)
    ren = audit_fragment_consistency(fr, [cur[0], c_extra], [r0n, r1n, rocc], trajectory_id=tid)
    bp = next(x for x in base["pairs"] if x["pair"] == ("f_a", "f_b"))
    rp_ = next(x for x in ren.pairs if x.pair == ("f_a", "f_b"))
    assert (rp_.evidence_tier, rp_.ref_consistency, rp_.n_ref_consistent, rp_.n_ref_occluded) == (
        bp["evidence_tier"], bp["ref_consistency"], bp["n_ref_consistent"], bp["n_ref_occluded"],
    )

    rng = np.random.default_rng(2026)
    for _ in range(12):
        R = Rotation.random(random_state=rng).as_matrix()
        t = rng.uniform(-3.0, 3.0, size=3)
        Tse = np.eye(4); Tse[:3, :3] = R; Tse[:3, 3] = t
        Tinv = np.linalg.inv(Tse)
        fr_t = {k: v @ R.T + t for k, v in fr.items()}
        cv_t = [CalibratedView(v.view_id, v.depth_m, v.K, Tse @ v.T_world_cam, Tse @ v.T_cur_from_view @ Tinv, v.depth_range, v.trajectory_id) for v in (cur[0], c_extra)]
        rv_t = [CalibratedView(v.view_id, v.depth_m, v.K, Tse @ v.T_world_cam, Tse @ v.T_cur_from_view @ Tinv, v.depth_range, v.trajectory_id) for v in (r0, r1, rocc)]
        rt = audit_fragment_consistency(fr_t, cv_t, rv_t, trajectory_id=tid).to_dict()
        tp = next(x for x in rt["pairs"] if x["pair"] == ("f_a", "f_b"))
        assert (tp["evidence_tier"], tp["ref_consistency"], tp["n_ref_consistent"], tp["n_ref_occluded"]) == (
            bp["evidence_tier"], bp["ref_consistency"], bp["n_ref_consistent"], bp["n_ref_occluded"],
        )
        assert tp["axial"]["axial_status"] == bp["axial"]["axial_status"]
        assert abs(tp["axial"]["cyl_arc_deg"] - bp["axial"]["cyl_arc_deg"]) < 0.05
        assert abs(tp["axial"]["max_abs_tip_shift_m"] - bp["axial"]["max_abs_tip_shift_m"]) < 2e-5
        ua_b = np.asarray(bp["axial"]["unconstrained_axes_w"], dtype=np.float64) @ R.T
        ua_t = np.asarray(tp["axial"]["unconstrained_axes_w"], dtype=np.float64)
        for vt in ua_t:
            assert min(_ang_deg(vt, vb) for vb in ua_b) < 0.01


def test_real_w123_if_present():
    import os
    env_fp = os.environ.get("BAYESSURFEL_EVAL_FRAGMENTS_NPZ", "")
    fp = Path(env_fp) if env_fp else None
    if fp is None or not fp.exists():
        pytest.skip("W123 fragments.npz not present")
    z = np.load(fp, allow_pickle=False)
    fr = dict(f0=z["cloud0"], f1=z["cloud1"], f2=z["cloud2"])
    tid = str(z["trial"])
    cw = CalibratedView("w486", z["depth2"], z["K2"], z["T2"], None, (0.07, 0.50), tid)
    cp = CalibratedView("p486", z["depth_primary2"], z["K_primary2"], z["T_primary2"], None, (0.10, 3.0), tid)
    r0 = CalibratedView("w279", z["depth0"], z["K0"], z["T0"], z["M0"], (0.07, 0.50), tid)
    r1 = CalibratedView("w356", z["depth1"], z["K1"], z["T1"], z["M1"], (0.07, 0.50), tid)
    r0s = CalibratedView("w279", z["depth0"], z["K0"], z["T0"], z["M1"], (0.07, 0.50), tid)
    r1s = CalibratedView("w356", z["depth1"], z["K1"], z["T1"], z["M0"], (0.07, 0.50), tid)
    pg = next(x for x in audit_fragment_consistency(fr, [cw, cp], [r0, r1], trajectory_id=tid).pairs if x.pair == ("f1", "f2"))
    ps = next(x for x in audit_fragment_consistency(fr, [cw, cp], [r0s, r1s], trajectory_id=tid).pairs if x.pair == ("f1", "f2"))
    assert pg.identity_credible and pg.ref_consistency == "consistent" and pg.evidence_tier == "credible_identity_needs_view"
    assert not ps.identity_credible and ps.evidence_tier == "contradictory_views" and not ps.allow_geometry_transfer
