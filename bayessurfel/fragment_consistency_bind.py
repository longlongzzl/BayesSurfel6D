"""SE(3)-invariant exposure deduplication and `verify_result` cache binding.

Pure NumPy/stdlib (no PyTorch, OpenCV, GPU, or disk I/O).
Ensures renaming/duplicating an identical exposure cannot inflate independent
reference-view counts, and stale or foreign-trajectory `verify_result` caches
cannot bypass fresh geometric verification.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Mapping, Sequence

import numpy as np

from bayessurfel.fragment_consistency_schema import (
    AxialObservability,
    ConsistencyConfig,
    ViewSupportMetrics,
    opt_rf,
)
from bayessurfel.fragment_schema import (
    CalibratedView,
    FragmentInput,
    FragmentVerifyResult,
    VerifyConfig,
)


def same_pose(Ta: np.ndarray, Tb: np.ndarray, pos_tol_m: float = 1e-4, ang_tol_deg: float = 0.05) -> bool:
    """Return True if two SE(3) transforms agree within rigid-invariant tolerances."""
    if float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])) > pos_tol_m:
        return False
    tr = float(np.trace(Ta[:3, :3].T @ Tb[:3, :3]))
    cos_a = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(cos_a)) <= ang_tol_deg


def _dominant_mode_m(vals: np.ndarray) -> float | None:
    """Return dominant 1 mm quantized depth mode when it covers >50% of pixels."""
    if len(vals) == 0:
        return None
    q = np.rint(vals * 1000.0).astype(np.int64)
    uniq, cnts = np.unique(q, return_counts=True)
    ti = int(np.argmax(cnts))
    return (float(uniq[ti]) / 1000.0) if int(cnts[ti]) > 0.5 * len(vals) else None


def raw_depth_match(da: np.ndarray, db: np.ndarray, depth_atol_m: float = 5e-5) -> tuple[bool, bool]:
    """Compare raw unclipped depth arrays BEFORE applying `depth_range`, `K`, or `T`.

    Returns `(same_nondegenerate, same_degenerate)` symmetrically in `(da, db)`.
    """
    if da.shape != db.shape:
        return False, False
    fa = np.isfinite(da) & (da > 0.0)
    fb = np.isfinite(db) & (db > 0.0)
    both = fa & fb
    na, nb, nc = int(fa.sum()), int(fb.sum()), int(both.sum())
    if nc == 0:
        return False, (na == 0 and nb == 0)
    if nc < max(16, int(0.15 * min(na, nb))):
        return False, False
    va, vb = da[both], db[both]
    non_deg = (float(va.max() - va.min()) > 1e-4) and (float(vb.max() - vb.min()) > 1e-4)
    diff = np.abs(va - vb)
    eq_all = float(np.mean(diff <= depth_atol_m))
    if not non_deg:
        same_const = (eq_all >= 0.995) and (abs(na - nb) <= max(4, int(0.01 * max(na, nb))))
        return False, same_const
    ma, mb = _dominant_mode_m(va), _dominant_mode_m(vb)
    if eq_all >= 0.99:
        for mode_m in (ma, mb):
            if mode_m is not None:
                fg = (np.abs(va - mode_m) > 2e-3) | (np.abs(vb - mode_m) > 2e-3)
                if int(fg.sum()) >= 16 and float(np.mean(diff[fg] <= depth_atol_m)) < 0.98:
                    return False, False
        return True, False
    # Also catch copies whose flat synthetic background constant was rewritten
    if ma is not None and mb is not None and abs(ma - mb) > 2e-3:
        fg_a = np.abs(va - ma) > 2e-3
        fg_b = np.abs(vb - mb) > 2e-3
        inter = fg_a & fg_b
        union = fg_a | fg_b
        if int(inter.sum()) >= 16 and int(inter.sum()) >= 0.98 * int(union.sum()):
            if float(np.mean(diff[inter] <= depth_atol_m)) >= 0.99:
                return True, False
    return False, False


def same_exposure(
    a: CalibratedView, b: CalibratedView,
    pos_tol_m: float = 1e-4, ang_tol_deg: float = 0.05, depth_atol_m: float = 5e-5,
) -> bool:
    """Return True if two views originate from the same raw depth capture.

    Non-degenerate raw depth maps are matched prior to `depth_range`, `K`, and
    extrinsic/motion compensation so metadata edits cannot fabricate a second view.
    Degenerate (constant/empty) depth maps additionally require matching SE(3) pose.
    """
    same_nd, same_deg = raw_depth_match(a.depth_m, b.depth_m, depth_atol_m=depth_atol_m)
    if same_nd:
        return True
    if same_deg:
        return same_pose(a.T_cur_cam, b.T_cur_cam, pos_tol_m, ang_tol_deg) or same_pose(a.T_world_cam, b.T_world_cam, pos_tol_m, ang_tol_deg)
    # Disjoint valid masks from the exact same camera pose (e.g. split left/right mask of one frame)
    if a.depth_m.shape == b.depth_m.shape:
        if same_pose(a.T_cur_cam, b.T_cur_cam, pos_tol_m, ang_tol_deg) and same_pose(a.T_world_cam, b.T_world_cam, pos_tol_m, ang_tol_deg):
            fa = np.isfinite(a.depth_m) & (a.depth_m > 0.0)
            fb = np.isfinite(b.depth_m) & (b.depth_m > 0.0)
            if fa.any() and fb.any() and not (fa & fb).any():
                return True
    return False


def _meta_diff_flags(
    a: CalibratedView, b: CalibratedView,
    pose_conflict_m: float = 5e-4, pose_conflict_deg: float = 0.05, k_conflict_px: float = 0.05,
) -> tuple[bool, bool, bool]:
    """Return `(any_meta_diff, has_k_conflict, has_pose_conflict)` for matched raw frames."""
    k_diff = float(np.max(np.abs(a.K - b.K)))
    r_diff = a.depth_range != b.depth_range
    p_exact = same_pose(a.T_cur_cam, b.T_cur_cam, 1e-4, 0.01)
    any_diff = bool(k_diff > 1e-7 or r_diff or not p_exact)
    k_bad = bool(k_diff > k_conflict_px)
    p_bad = bool(not same_pose(a.T_cur_cam, b.T_cur_cam, pose_conflict_m, pose_conflict_deg))
    return any_diff, k_bad, p_bad


def group_duplicate_exposures(
    c_views: Sequence[CalibratedView], r_views: Sequence[CalibratedView],
    pos_tol_m: float = 1e-4, ang_tol_deg: float = 0.05,
) -> tuple[dict[str, str], dict[str, int], set[str], dict[str, Any]]:
    """Partition sorted reference views into symmetric, SE(3)-invariant raw exposure groups."""
    n = len(r_views)
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    meta_diff_pairs = 0
    k_conflicts: set[str] = set()
    p_conflicts: set[str] = set()
    for i in range(n):
        for j in range(i + 1, n):
            if same_exposure(r_views[i], r_views[j], pos_tol_m, ang_tol_deg):
                ad, kb, pb = _meta_diff_flags(r_views[i], r_views[j])
                if ad:
                    meta_diff_pairs += 1
                if kb:
                    k_conflicts.update((r_views[i].view_id, r_views[j].view_id))
                if pb:
                    p_conflicts.update((r_views[i].view_id, r_views[j].view_id))
                ri, rj = _find(i), _find(j)
                if ri < rj:
                    parent[rj] = ri
                elif rj < ri:
                    parent[ri] = rj

    dup_of: dict[str, str] = {}
    grp_id: dict[str, int] = {}
    root_to_gid: dict[int, int] = {}
    for i, vw in enumerate(r_views):
        rt = _find(i)
        if rt not in root_to_gid:
            root_to_gid[rt] = len(root_to_gid)
        grp_id[vw.view_id] = root_to_gid[rt]
        if i != rt:
            dup_of[vw.view_id] = r_views[rt].view_id

    dup_of_cur: set[str] = set()
    cur_k_conflicts: set[str] = set()
    cur_p_conflicts: set[str] = set()
    for rv in r_views:
        for cv in c_views:
            if same_exposure(rv, cv, pos_tol_m, ang_tol_deg):
                dup_of_cur.add(rv.view_id)
                dup_of[rv.view_id] = cv.view_id
                ad, kb, pb = _meta_diff_flags(rv, cv)
                if ad:
                    meta_diff_pairs += 1
                if kb:
                    cur_k_conflicts.add(rv.view_id)
                if pb:
                    cur_p_conflicts.add(rv.view_id)
                break
    # Propagate current-frame duplication transitively across each reference exposure group
    cur_roots = {grp_id[vid] for vid in dup_of_cur}
    for rv in r_views:
        if grp_id[rv.view_id] in cur_roots and rv.view_id not in dup_of_cur:
            dup_of_cur.add(rv.view_id)
            dup_of.setdefault(rv.view_id, sorted(v for v in dup_of_cur if grp_id[v] == grp_id[rv.view_id])[0])
    meta_info = dict(
        meta_diff_pairs=meta_diff_pairs,
        k_conflict_vids=tuple(sorted(k_conflicts | cur_k_conflicts)),
        pose_conflict_vids=tuple(sorted(p_conflicts | cur_p_conflicts)),
    )
    return dup_of, grp_id, dup_of_cur, meta_info


def resolve_verified_result(
    frags: Sequence[FragmentInput], c_views: Sequence[CalibratedView],
    r_views: Sequence[CalibratedView], verify_result: FragmentVerifyResult | None,
    cfg: VerifyConfig, ccfg: ConsistencyConfig,
    occluder_clouds: Mapping[str, np.ndarray] | None,
    trajectory_id: str | None, up_axis_w: np.ndarray | None,
) -> tuple[FragmentVerifyResult, bool]:
    """Validate inferred trajectory binding and recompute stale `verify_result` caches."""
    from bayessurfel.fragment_verify import verify_fragments

    if verify_result is None:
        vr = verify_fragments(frags, c_views, r_views, config=cfg, occluder_clouds=occluder_clouds,
                              trajectory_id=trajectory_id, up_axis_w=up_axis_w)
        return vr, False

    if not isinstance(verify_result, FragmentVerifyResult):
        raise ValueError("verify_result must be a FragmentVerifyResult or None")

    # Infer trajectory_id across explicit argument and all calibrated views
    inferred_tid = trajectory_id
    for vw in (*c_views, *r_views):
        if vw.trajectory_id is not None:
            inferred_tid = vw.trajectory_id
            break
    vr_tids = {va.trajectory_id for va in verify_result.view_audits if va.trajectory_id is not None}
    if verify_result.trajectory_id is not None:
        vr_tids.add(verify_result.trajectory_id)
    if inferred_tid is None:
        if vr_tids:
            raise ValueError(f"verify_result trajectory_id mismatch: cache has {sorted(vr_tids)!r}, inputs have None")
    elif any(vt != inferred_tid for vt in vr_tids):
        raise ValueError(f"verify_result trajectory_id mismatch: cache has {sorted(vr_tids)!r}, expected {inferred_tid!r}")

    vr_fresh = verify_fragments(frags, c_views, r_views, config=cfg, occluder_clouds=occluder_clouds,
                                trajectory_id=trajectory_id, up_axis_w=up_axis_w)
    if verify_result.to_dict() == vr_fresh.to_dict():
        return verify_result, False
    if ccfg.reject_stale_verify_result:
        raise ValueError("verify_result does not match fresh verification of current inputs")
    return vr_fresh, True


def attach_view_deltas(metrics: list[ViewSupportMetrics]) -> tuple[ViewSupportMetrics, ...]:
    """Attach symmetric, deduplicated, view-order-invariant deltas vs ref median."""
    skip = ("unanchored_occluded", "unanchored_oob", "duplicate_of_current_view")
    refs_info = [m for m in metrics if m.role == "reference" and not m.is_duplicate_exposure and m.status not in skip]
    cur_val = [m.occ_frac for m in metrics if m.role == "current" and m.valid > 0]
    cur_min_occ = min(cur_val) if cur_val else None
    med_ff = float(np.median([m.free_frac for m in refs_info])) if refs_info else None
    med_occ = float(np.median([m.occ_frac for m in refs_info])) if refs_info else None
    med_socc = float(np.median([m.self_occ_frac for m in refs_info])) if refs_info else None
    hmeds = [m.hit_res_med_m for m in refs_info if m.hit_res_med_m is not None]
    med_hm = float(np.median(hmeds)) if hmeds else None
    out: list[ViewSupportMetrics] = []
    for m in metrics:
        d_cur = opt_rf(m.occ_frac - cur_min_occ, 4) if (cur_min_occ is not None and m.valid > 0) else None
        if m.role == "reference" and m.status not in skip:
            out.append(replace(
                m,
                delta_free_frac_vs_ref_med=opt_rf(m.free_frac - med_ff, 4) if med_ff is not None else None,
                delta_occ_frac_vs_ref_med=opt_rf(m.occ_frac - med_occ, 4) if med_occ is not None else None,
                delta_self_occ_frac_vs_ref_med=opt_rf(m.self_occ_frac - med_socc, 4) if med_socc is not None else None,
                delta_hit_res_med_m_vs_ref_med=opt_rf(m.hit_res_med_m - med_hm, 6) if (med_hm is not None and m.hit_res_med_m is not None) else None,
                delta_occ_frac_vs_cur_min=d_cur,
            ))
        else:
            out.append(replace(m, delta_occ_frac_vs_cur_min=d_cur))
    return tuple(out)


def promote_tip_inconsistency(
    metrics: tuple[ViewSupportMetrics, ...], ax: AxialObservability | None,
) -> tuple[ViewSupportMetrics, ...]:
    """Mark individual reference views whose free-end tip shift exceeds tolerance."""
    if ax is None or not ax.tip_inconsistent_views:
        return metrics
    bad = set(ax.tip_inconsistent_views)
    out = []
    for m in metrics:
        if m.role == "reference" and m.view_id in bad and m.status == "consistent":
            rs = tuple(dict.fromkeys((*m.reasons, "axial_free_end_tip_shift_exceeded")))
            out.append(replace(m, status="inconsistent_axial_tip", reasons=rs))
        else:
            out.append(m)
    return tuple(out)


def summarize_ref_groups(
    metrics: Sequence[ViewSupportMetrics], ccfg: ConsistencyConfig,
    grp_id: Mapping[str, int], dup_of_cur: set[str],
) -> tuple[str, int, int, int, int, int, int, int, tuple[str, ...]]:
    """Summarize reference-view consistency over deduplicated unique raw exposures."""
    refs = [m for m in metrics if m.role == "reference"]
    n_tot = len(refs)
    if n_tot == 0:
        return "no_reference_views", 0, 0, 0, 0, 0, 0, 0, ("no_reference_views_provided",)
    groups: dict[int, list[ViewSupportMetrics]] = {}
    n_dup_cur = 0
    for m in refs:
        if m.view_id in dup_of_cur:
            n_dup_cur += 1
            continue
        groups.setdefault(grp_id[m.view_id], []).append(m)
    n_uniq = len(groups)
    n_dup = n_tot - n_uniq
    cons_rep: list[ViewSupportMetrics] = []
    n_cons = n_inc = n_occ = n_oob = 0
    mixed_within = False
    for members in groups.values():
        sts = [m.status for m in members]
        has_inc = any(s.startswith("inconsistent_") for s in sts)
        has_cons = any(s == "consistent" for s in sts)
        if has_inc:
            n_inc += 1
            if has_cons:
                mixed_within = True
        elif has_cons:
            n_cons += 1
            cons_rep.append(next(m for m in members if m.status == "consistent"))
        elif any(s == "unanchored_occluded" for s in sts):
            n_occ += 1
        else:
            n_oob += 1
    if n_cons + n_inc == 0:
        if n_uniq == 0 and n_dup_cur > 0:
            return "no_reference_views", n_tot, 0, n_dup, 0, 0, 0, 0, ("reference_views_duplicate_current_only",)
        if n_occ > 0:
            return "insufficient_occluded", n_tot, n_uniq, n_dup, 0, 0, n_occ, n_oob, ("all_reference_views_occluded",)
        return "insufficient_oob", n_tot, n_uniq, n_dup, 0, 0, n_occ, n_oob, ("all_reference_views_oob_or_invalid",)
    if (n_inc > 0 and n_cons > 0) or mixed_within:
        return "contradictory", n_tot, n_uniq, n_dup, n_cons, n_inc, n_occ, n_oob, ("mixed_consistent_and_inconsistent_reference_views",)
    if n_inc > 0 and n_cons == 0:
        return "all_inconsistent", n_tot, n_uniq, n_dup, n_cons, n_inc, n_occ, n_oob, ("all_informative_reference_views_inconsistent",)
    reasons: list[str] = []
    if n_cons >= 2:
        hmeds = [m.hit_res_med_m for m in cons_rep if m.hit_res_med_m is not None]
        if len(hmeds) >= 2 and (max(hmeds) - min(hmeds)) > ccfg.max_ref_res_spread_m:
            reasons.append("reference_views_disagree_in_depth_residual")
        soccs = [m.self_occ_frac for m in cons_rep]
        if (max(soccs) - min(soccs)) > ccfg.max_ref_self_occ_spread:
            reasons.append("reference_views_disagree_in_self_occlusion")
        if reasons:
            return "contradictory", n_tot, n_uniq, n_dup, n_cons, n_inc, n_occ, n_oob, tuple(reasons)
        return "consistent", n_tot, n_uniq, n_dup, n_cons, n_inc, n_occ, n_oob, ()
    s_rsn = ("single_informative_reference_view",) if ccfg.min_consistent_ref_views > 1 else ()
    return "single_view_consistent", n_tot, n_uniq, n_dup, n_cons, n_inc, n_occ, n_oob, s_rsn
