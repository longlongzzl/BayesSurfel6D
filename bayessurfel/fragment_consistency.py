"""Optional multi-reference consistency & axial-observability audit alongside `verify_fragments`.

Backward-compatible, pure in-memory NumPy/SciPy (no PyTorch, OpenCV,
GPU, or disk I/O). Leaves `verify_fragments` signatures, defaults, and outputs
completely untouched, while separating credible identity pairing from stronger
geometry-transfer eligibility.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from bayessurfel.fragment_consistency_axial import (
    assess_axial_observability,
    ray_support_detail,
    reverse_tube_detail,
)
from bayessurfel.fragment_consistency_bind import (
    attach_view_deltas,
    group_duplicate_exposures,
    promote_tip_inconsistency,
    resolve_verified_result,
    summarize_ref_groups,
)
from bayessurfel.fragment_consistency_schema import (
    AxialObservability,
    ConsistencyConfig,
    FragmentConsistencyAudit,
    FragmentConsistencyResult,
    PairConsistencyAudit,
    ViewSupportMetrics,
    opt_rf,
)
from bayessurfel.fragment_gates import fit_fragment_geometry
from bayessurfel.fragment_schema import CalibratedView, FragmentInput, FragmentVerifyResult, VerifyConfig

_CAVEATS = (
    "multi_view_consistency_supports_observable_directions_only",
    "consistency_is_not_proof_of_full_rigid_comotion_or_kinematic_permission",
    "smooth_cylinder_roll_is_unobservable_in_pure_depth",
)


def _res_limit(base_m: float, pitch_m: float | None, factor: float) -> float:
    return base_m if pitch_m is None else max(base_m, factor * pitch_m)


def _classify_ref_view(
    st: dict[str, Any], rev: dict[str, Any], cfg: VerifyConfig, ccfg: ConsistencyConfig,
) -> tuple[str, tuple[str, ...]]:
    """Classify one reference view without rejecting normal full occlusion or OOB."""
    if st["valid"] < cfg.min_anchor_hits:
        return "unanchored_oob", ("insufficient_valid_in_bounds_points",)
    if st["unocc"] < cfg.min_anchor_hits and st["occ"] > 0:
        return "unanchored_occluded", ("fully_occluded_in_reference_view",)
    if st["unocc"] < cfg.min_anchor_hits:
        return "unanchored_oob", ("insufficient_unoccluded_points",)

    free_reasons: list[str] = []
    if st["free_frac"] > cfg.max_anchor_free_frac:
        free_reasons.append("anchor_free_frac_exceeded")
    if st["free_frac_1px"] > ccfg.max_free_frac_1px:
        free_reasons.append("anchor_free_frac_1px_exceeded")
    if rev["rev_free_frac_1px"] is not None and rev["rev_free_frac_1px"] > ccfg.max_rev_free_frac_1px:
        free_reasons.append("reverse_free_frac_1px_exceeded")

    if not free_reasons and st["hit"] < cfg.min_anchor_hits:
        return "unanchored_occluded", ("insufficient_anchor_hits",)

    depth_reasons: list[str] = []
    fwd_lim = _res_limit(ccfg.max_abs_hit_res_med_m, st["px_pitch_med_m"], ccfg.hit_res_pitch_factor)
    abs_lim = _res_limit(ccfg.max_hit_res_abs_med_m, st["px_pitch_med_m"], ccfg.hit_res_pitch_factor)
    if st["hit"] >= cfg.min_anchor_hits and st["hit_res_med_m"] is not None and abs(st["hit_res_med_m"]) > fwd_lim:
        depth_reasons.append("signed_depth_residual_exceeded")
    if (st["self_occ_frac"] > ccfg.max_self_occ_frac
            and st["hit_res_abs_med_m"] is not None and st["hit_res_abs_med_m"] > abs_lim):
        depth_reasons.append("elevated_self_occlusion_with_depth_residual")
    if rev["rev_hit_res_med_m"] is not None:
        rev_lim = _res_limit(ccfg.max_rev_abs_hit_res_med_m, rev["rev_px_pitch_med_m"], ccfg.hit_res_pitch_factor)
        if abs(rev["rev_hit_res_med_m"]) > rev_lim:
            depth_reasons.append("reverse_signed_depth_residual_exceeded")
    all_reasons = tuple(free_reasons + depth_reasons)
    if free_reasons:
        return "inconsistent_free_space", all_reasons
    if depth_reasons:
        return "inconsistent_depth_or_self_occ", all_reasons
    return "consistent", ()


def _eval_views_for_cloud(
    pts: np.ndarray, geom: dict[str, Any], self_tree: cKDTree, other_trees: Sequence[cKDTree],
    c_views: Sequence[CalibratedView], r_views: Sequence[CalibratedView],
    cfg: VerifyConfig, ccfg: ConsistencyConfig, dup_of: Mapping[str, str], dup_of_cur: set[str],
) -> tuple[tuple[ViewSupportMetrics, ...], list[CalibratedView]]:
    raw: list[ViewSupportMetrics] = []
    cons_views: list[CalibratedView] = []
    for vw in c_views:
        st = ray_support_detail(pts, vw, cfg, self_tree, other_trees)
        vst = "active_occluded" if (st["unocc"] < cfg.min_anchor_hits and st["occ"] > 0) else ("active_oob" if st["valid"] < cfg.min_anchor_hits else "active")
        raw.append(ViewSupportMetrics(view_id=vw.view_id, role="current", status=vst, **st))
    for vw in r_views:
        st = ray_support_detail(pts, vw, cfg, self_tree, other_trees)
        rev = reverse_tube_detail(geom, vw, c_views, cfg, ccfg, other_trees)
        vst, vrs = _classify_ref_view(st, rev, cfg, ccfg)
        is_dup = vw.view_id in dup_of
        if vw.view_id in dup_of_cur and vst == "consistent":
            vst = "duplicate_of_current_view"
            vrs = ("duplicate_of_current_exposure",)
        elif vst == "consistent":
            cons_views.append(vw)
        raw.append(ViewSupportMetrics(
            view_id=vw.view_id, role="reference", status=vst, reasons=vrs,
            is_duplicate_exposure=is_dup, duplicate_of_view_id=dup_of.get(vw.view_id), **st, **rev,
        ))
    return attach_view_deltas(raw), cons_views


def audit_fragment_consistency(
    fragments: Mapping[str, np.ndarray] | Sequence[FragmentInput],
    current_views: Sequence[CalibratedView],
    reference_views: Sequence[CalibratedView] = (),
    *,
    verify_result: FragmentVerifyResult | None = None,
    config: VerifyConfig | None = None,
    consistency_config: ConsistencyConfig | None = None,
    occluder_clouds: Mapping[str, np.ndarray] | None = None,
    trajectory_id: str | None = None,
    up_axis_w: np.ndarray | None = None,
) -> FragmentConsistencyResult:
    """Audit multi-reference consistency and axial observability for verified fragments."""
    from bayessurfel.fragment_verify import _normalize_inputs

    cfg = VerifyConfig() if config is None else config
    ccfg = ConsistencyConfig() if consistency_config is None else consistency_config
    frags, c_views, r_views = _normalize_inputs(fragments, current_views, reference_views, trajectory_id)
    vr, recomputed = resolve_verified_result(frags, c_views, r_views, verify_result, cfg, ccfg,
                                             occluder_clouds, trajectory_id, up_axis_w)
    dup_of, grp_id, dup_of_cur, meta_info = group_duplicate_exposures(c_views, r_views)
    dup_ids = set(dup_of)
    k_conf = bool(meta_info["k_conflict_vids"])
    p_conf = bool(meta_info["pose_conflict_vids"])
    meta_diff_n = int(meta_info["meta_diff_pairs"])

    pts_map = {f.fragment_id: f.points_w for f in frags}
    gmap = {f.fragment_id: fit_fragment_geometry(f.points_w, cfg) for f in frags}
    tmap = {f.fragment_id: cKDTree(f.points_w) for f in frags}
    ext_occ: list[cKDTree] = []
    if occluder_clouds:
        for ok, op in sorted(occluder_clouds.items()):
            arr = np.asarray(op, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
                raise ValueError(f"occluder_clouds[{ok!r}] must be finite (N, 3)")
            if len(arr):
                ext_occ.append(cKDTree(arr))

    frag_audits: dict[str, FragmentConsistencyAudit] = {}
    for f in frags:
        fid = f.fragment_id
        others = [tmap[k] for k in sorted(tmap) if k != fid] + ext_occ
        pvm, c_refs = _eval_views_for_cloud(pts_map[fid], gmap[fid], tmap[fid], others, c_views, r_views, cfg, ccfg, dup_of, dup_of_cur)
        ax = assess_axial_observability(pts_map[fid], gmap[fid], c_views, c_refs, cfg, ccfg, others, dup_ids)
        pvm = promote_tip_inconsistency(pvm, ax)
        rc, nt, nu, nd, nc, ni, no, nb, rsn = summarize_ref_groups(pvm, ccfg, grp_id, dup_of_cur)
        frsn = list(rsn)
        if ax is not None and ax.tip_shift_exceeded:
            frsn.append("axial_free_end_tip_shift_exceeded")
        if ax is not None and ax.tip_shift_spread_exceeded:
            if rc in ("consistent", "single_view_consistent"):
                rc = "contradictory"
            frsn.append("axial_free_end_tip_spread_exceeded")
        if k_conf:
            if rc in ("consistent", "single_view_consistent"):
                rc = "contradictory"
            frsn.append("duplicate_exposure_calibration_conflict")
        if p_conf:
            if rc in ("consistent", "single_view_consistent"):
                rc = "contradictory"
            frsn.append("duplicate_exposure_pose_conflict")
        needs_v = bool(nc < ccfg.min_consistent_ref_views or rc in ("no_reference_views", "insufficient_occluded", "insufficient_oob", "contradictory", "all_inconsistent")
                       or (ax is not None and ax.axial_status != "bilateral_observable"))
        frag_audits[fid] = FragmentConsistencyAudit(fid, rc, nt, nc, ni, no, nb, needs_v, pvm, ax,
                                                    tuple(dict.fromkeys(frsn)), nu, nd)

    pair_audits: list[PairConsistencyAudit] = []
    for pe in vr.pairs:
        fa, fb = pe.pair
        pj = np.vstack([pts_map[fa], pts_map[fb]])
        gj = fit_fragment_geometry(pj, cfg)
        tj = cKDTree(pj)
        others = [tmap[k] for k in sorted(tmap) if k not in (fa, fb)] + ext_occ
        pvm, c_refs = _eval_views_for_cloud(pj, gj, tj, others, c_views, r_views, cfg, ccfg, dup_of, dup_of_cur)
        # Check constituent fragments for per-fragment inconsistency masked by pooling
        fa_m = {m.view_id: m for m in frag_audits[fa].per_view if m.role == "reference"}
        fb_m = {m.view_id: m for m in frag_audits[fb].per_view if m.role == "reference"}
        sub_bad = {vid for vid in fa_m if fa_m[vid].status.startswith("inconsistent_") or fb_m[vid].status.startswith("inconsistent_")}
        sub_ray_bad = {
            vid for vid in sub_bad
            if (fa_m[vid].status.startswith("inconsistent_") and fa_m[vid].status != "inconsistent_axial_tip")
            or (fb_m[vid].status.startswith("inconsistent_") and fb_m[vid].status != "inconsistent_axial_tip")
        }
        c_refs_clean = [vw for vw in c_refs if vw.view_id not in sub_ray_bad]
        ax = assess_axial_observability(pj, gj, c_views, c_refs_clean, cfg, ccfg, others, dup_ids)
        pvm = promote_tip_inconsistency(pvm, ax)
        rc, nt, nu, nd, nc, ni, no, nb, rsn = summarize_ref_groups(pvm, ccfg, grp_id, dup_of_cur)
        n_partial = sum(1 for vw in c_refs if vw.view_id not in dup_ids
                        and (fa_m[vw.view_id].status.startswith("unanchored_") or fb_m[vw.view_id].status.startswith("unanchored_")))
        blocks = list(rsn)
        info: list[str] = []
        if sub_bad and rc in ("consistent", "single_view_consistent"):
            bad_grps = {grp_id[v] for v in sub_bad if v not in dup_of_cur}
            rc = "contradictory" if nc > len(bad_grps) else "all_inconsistent"
            blocks.append("constituent_fragment_inconsistent")
        if ax is not None and ax.tip_shift_exceeded:
            blocks.append("axial_free_end_tip_shift_exceeded")
        if ax is not None and ax.tip_shift_spread_exceeded:
            if rc in ("consistent", "single_view_consistent"):
                rc = "contradictory"
            blocks.append("axial_free_end_tip_spread_exceeded")
        if rc == "single_view_consistent":
            info.append("single_informative_reference_view")
        if nd > 0:
            info.append(f"duplicate_ref_exposures={nd}")
        if meta_diff_n > 0:
            info.append(f"duplicate_metadata_variants={meta_diff_n}")
        if k_conf:
            if rc in ("consistent", "single_view_consistent"):
                rc = "contradictory"
            blocks.append("duplicate_exposure_calibration_conflict")
        if p_conf:
            if rc in ("consistent", "single_view_consistent"):
                rc = "contradictory"
            blocks.append("duplicate_exposure_pose_conflict")
        if n_partial > 0:
            info.append(f"partial_pair_ref_views={n_partial}")
        if no > 0:
            info.append(f"occluded_ref_views={no}")
        if nb > 0:
            info.append(f"oob_ref_views={nb}")
        if ax is not None:
            info.append(f"axial_status={ax.axial_status}")
            info.append("roll_unobservable_in_pure_depth")

        is_contra = rc in ("contradictory", "all_inconsistent")
        is_insuff = rc in ("no_reference_views", "insufficient_occluded", "insufficient_oob")
        id_cred = bool(pe.decision == "accepted" and not is_contra)

        allow = False
        needs_v = False
        if pe.decision != "accepted":
            blocks.append(pe.reason)
            if pe.status in ("rejected_geometry", "rejected_non_adjacent", "rejected_free_space", "rejected_ambiguous", "rejected_cycle"):
                tier = "rejected_identity"
            elif is_contra or pe.status == "rejected_wrong_views":
                tier, needs_v = "contradictory_views", True
            elif pe.status in ("rejected_no_bridge", "rejected_unobserved"):
                tier, needs_v = "insufficient_views", True
            else:
                tier = "rejected_identity"
        elif is_contra:
            tier, needs_v = "contradictory_views", True
        elif is_insuff:
            tier, needs_v = "insufficient_views", True
        else:
            if pe.status != "matched_bridged":
                blocks.append("not_cross_frame_bridged")
            if nc < ccfg.min_consistent_ref_views:
                blocks.append("below_min_consistent_ref_views")
            if ax is not None:
                if ax.axial_status == "unobservable":
                    blocks.append("axial_unobservable")
                elif ccfg.require_bilateral_axial_for_transfer and ax.axial_status != "bilateral_observable":
                    blocks.append("axial_one_sided_observability_only")
            if not blocks:
                tier, allow, needs_v = "geometry_transfer_supported", True, False
            else:
                tier, allow, needs_v = "credible_identity_needs_view", False, True

        pair_audits.append(PairConsistencyAudit(
            pair=pe.pair, identity_decision=pe.decision, identity_status=pe.status,
            identity_reason=pe.reason, identity_credible=id_cred,
            allow_geometry_transfer=allow, evidence_tier=tier, needs_additional_view=needs_v,
            ref_consistency=rc, n_ref_total=nt, n_ref_consistent=nc, n_ref_inconsistent=ni,
            n_ref_occluded=no, n_ref_oob=nb, per_view=pvm, axial=ax,
            block_reasons=tuple(dict.fromkeys(blocks)), info_flags=tuple(info),
            n_ref_unique=nu, n_ref_duplicates=nd,
        ))

    caveats = _CAVEATS + (("stale_verify_result_recomputed",) if recomputed else ())
    return FragmentConsistencyResult(
        schema_version="bayessurfel_fragment_consistency_v1", trajectory_id=vr.trajectory_id,
        verify_result=vr,
        credible_matches=tuple(p.pair for p in pair_audits if p.identity_credible),
        geometry_transfer_matches=tuple(p.pair for p in pair_audits if p.allow_geometry_transfer),
        needs_view_matches=tuple(p.pair for p in pair_audits if p.identity_credible and p.needs_additional_view),
        contradictory_pairs=tuple(p.pair for p in pair_audits if p.evidence_tier == "contradictory_views"),
        fragments=tuple(frag_audits[f.fragment_id] for f in frags),
        pairs=tuple(pair_audits), caveats=caveats, verify_result_recomputed=recomputed,
    )


__all__ = [
    "AxialObservability", "ConsistencyConfig", "FragmentConsistencyAudit",
    "FragmentConsistencyResult", "PairConsistencyAudit", "ViewSupportMetrics",
    "audit_fragment_consistency",
]
