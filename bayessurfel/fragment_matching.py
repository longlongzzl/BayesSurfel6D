"""Pairwise 5-gate evaluation and unique-endpoint ambiguity resolution."""
from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from bayessurfel.fragment_gates import (
    backproject_tube_points,
    closest_points_3d,
    connected_components_3d,
    fit_fragment_geometry,
    ray_classify_points,
)
from bayessurfel.fragment_schema import (
    CalibratedView,
    FragmentInput,
    PairEvidence,
    VerifyConfig,
    r3,
    rf,
)


def _eval_bridge_view(
    vw: CalibratedView, anc: dict[str, Any], fa: FragmentInput, fb: FragmentInput,
    ta: cKDTree, tb: cKDTree, ua: np.ndarray, ub: np.ndarray,
    cj: np.ndarray, dj: np.ndarray, gap_u0: float, gap_u1: float,
    samples: np.ndarray, tube_r: float, other_trees: Sequence[cKDTree],
    geom_ok: bool, cfg: VerifyConfig,
) -> tuple[str, bool, bool, dict[str, Any]]:
    aa, ab = anc["per_frag"][fa.fragment_id], anc["per_frag"][fb.fragment_id]
    p_hits = aa["hit"] + ab["hit"]
    p_unocc = aa["unocc"] + ab["unocc"]
    p_ff = ((aa["free"] + ab["free"]) / p_unocc) if p_unocc > 0 else 0.0
    bad_a = aa["unocc"] >= cfg.min_anchor_hits and aa["free_frac"] > cfg.max_anchor_free_frac
    bad_b = ab["unocc"] >= cfg.min_anchor_hits and ab["free_frac"] > cfg.max_anchor_free_frac
    if p_unocc >= cfg.min_anchor_hits and (p_ff > cfg.max_anchor_free_frac or bad_a or bad_b):
        return "rejected", False, False, dict(
            view_status="rejected_inconsistent_transform",
            anchor_hits=p_hits, anchor_free_frac=round(p_ff, 4), bridged=False,
        )
    if p_hits < cfg.min_anchor_hits:
        return "unanchored", False, False, dict(
            view_status="unanchored_or_occluded",
            anchor_hits=p_hits, anchor_free_frac=round(p_ff, 4), bridged=False,
        )
    rc = ray_classify_points(samples, (vw,), cfg, None)
    free_veto = bool(rc["free_frac"] > cfg.max_gap_free_frac)
    b_ok = False
    d3_a = d3_b = ov_a = ov_b = None
    single_cc = False
    n_bp = 0
    if geom_ok and rc["hit_frac"] >= cfg.min_bridge_hit_frac and not free_veto:
        bp = backproject_tube_points(vw, cj, dj, min(gap_u0, gap_u1) - 0.008,
                                     max(gap_u0, gap_u1) + 0.008, tube_r, other_trees)
        n_bp = int(len(bp))
        if n_bp >= 10:
            da_all = ta.query(bp, k=1)[0]
            db_all = tb.query(bp, k=1)[0]
            d3_a, d3_b = rf(float(da_all.min())), rf(float(db_all.min()))
            ubp = (bp - cj[None, :]) @ dj
            ov_a = rf(float(min(ubp.max(), ua.max()) - max(ubp.min(), ua.min())))
            ov_b = rf(float(min(ubp.max(), ub.max()) - max(ubp.min(), ub.min())))
            if d3_a <= cfg.bridge_touch_m and d3_b <= cfg.bridge_touch_m:
                lbl, _ = connected_components_3d(bp, cfg.bridge_cc_eps_m, min_pts=5, max_points=cfg.max_cc_points)
                ca = set(lbl[da_all <= cfg.bridge_touch_m].tolist()) - {-1}
                cb = set(lbl[db_all <= cfg.bridge_touch_m].tolist()) - {-1}
                single_cc = bool(ca & cb)
                b_ok = single_cc
    info = dict(
        view_status="consistent", anchor_hits=p_hits, anchor_free_frac=round(p_ff, 4),
        gap_hit_frac=rc["hit_frac"], gap_occ_frac=rc["occ_frac"],
        gap_free_frac=rc["free_frac"], gap_inv_frac=rc["inv_frac"],
        n_tube_pts=n_bp, d3_to_a_m=d3_a, d3_to_b_m=d3_b,
        u_ov_a_m=ov_a, u_ov_b_m=ov_b, single_cc_bridge=single_cc, bridged=b_ok,
    )
    return "consistent", free_veto, b_ok, info


def evaluate_pair_evidence(
    fa: FragmentInput, ga: dict[str, Any], ta: cKDTree,
    fb: FragmentInput, gb: dict[str, Any], tb: cKDTree,
    cur_views: Sequence[CalibratedView], ref_views: Sequence[CalibratedView],
    ref_trees: Mapping[str, cKDTree], other_trees: Sequence[cKDTree],
    anchor_cache: Mapping[str, dict[str, Any]], cfg: VerifyConfig,
) -> PairEvidence:
    """Evaluate 5-gate SE(3)-invariant identity evidence for an unordered fragment pair."""
    pa, pb = fa.points_w, fb.points_w
    min_d = float(ta.query(pb, k=1)[0].min())
    da, db = ga["axis"], gb["axis"]
    ang = math.degrees(math.acos(min(1.0, abs(float(da @ db)))))
    long_g, short_g = (ga, gb) if ga["span_m"] >= gb["span_m"] else (gb, ga)
    dv = short_g["center"] - long_g["center"]
    ld = long_g["axis"]
    lat_3d = float(np.linalg.norm(dv - float(dv @ ld) * ld))
    _, _, skew_d, _, _ = closest_points_3d(ga["center"], da, gb["center"], db)
    gj = fit_fragment_geometry(np.vstack([pa, pb]), cfg)
    ang_ok = (ang <= cfg.max_axis_angle_deg) if short_g["span_m"] >= cfg.min_axis_span_m else True
    skew_ok = (skew_d <= cfg.max_skew_dist_m) if short_g["span_m"] >= cfg.min_axis_span_m else True
    g1 = bool(ang_ok and skew_ok and lat_3d <= cfg.max_lat_offset_m and gj["rad_p95_m"] <= cfg.max_joint_rad_p95_m)
    dr_med = abs(ga["rad_med_m"] - gb["rad_med_m"])
    g2 = bool(dr_med <= cfg.max_radius_diff_m and ga["shape_class"] != "blob_or_planar" and gb["shape_class"] != "blob_or_planar")

    ia, ib, ep_dist = min(
        ((i, j, float(np.linalg.norm(ga["ep_p"][i] - gb["ep_p"][j]))) for i in (0, 1) for j in (0, 1)),
        key=lambda t: (t[2], t[0], t[1]),
    )
    ea, eb = ga["ep_p"][ia], gb["ep_p"][ib]
    alphas = np.linspace(0.12, 0.88, cfg.n_gap_samples)[:, None]
    samples = ea[None, :] * (1.0 - alphas) + eb[None, :] * alphas
    gap_cur = ray_classify_points(samples, cur_views, cfg, ref_trees)
    g3 = bool(len(cur_views) > 0 and gap_cur["free_frac"] <= cfg.max_gap_free_frac
              and (gap_cur["occ_frac"] + gap_cur["hit_frac"]) >= cfg.min_gap_occ_or_hit_frac)

    cj, dj = gj["center"], gj["axis"]
    ua, ub = (pa - cj[None, :]) @ dj, (pb - cj[None, :]) @ dj
    ov = max(0.0, min(float(ua.max()), float(ub.max())) - max(float(ua.min()), float(ub.min())))
    gap_u0, gap_u1 = (float(ua.max()), float(ub.min())) if float(ua.max()) <= float(ub.min()) + cfg.max_axial_overlap_m else (float(ub.max()), float(ua.min()))
    tube_r = min(max(ga["rad_p95_m"], gb["rad_p95_m"]) + 0.003, cfg.max_tube_radius_m)
    has_intervening = False
    if g1 and g2 and (gap_u1 - gap_u0) > 0.004:
        for ot in other_trees:
            rel_o = ot.data - cj[None, :]
            uo = rel_o @ dj
            ro = np.linalg.norm(rel_o - uo[:, None] * dj[None, :], axis=1)
            if int(((uo > gap_u0 + 0.002) & (uo < gap_u1 - 0.002) & (ro <= tube_r)).sum()) >= max(3, int(0.15 * len(ot.data))):
                has_intervening = True
                break

    b_views: dict[str, Any] = {}
    any_free_veto = any_bridged = False
    n_cons = n_rej = 0
    for vw in ref_views:
        kind, fv, bok, info = _eval_bridge_view(
            vw, anchor_cache[vw.view_id], fa, fb, ta, tb, ua, ub, cj, dj,
            gap_u0, gap_u1, samples, tube_r, other_trees, g1 and g2, cfg,
        )
        b_views[vw.view_id] = info
        n_cons += int(kind == "consistent")
        n_rej += int(kind == "rejected")
        any_free_veto |= fv
        any_bridged |= bok

    free_refuted = bool(gap_cur["free_frac"] > cfg.max_gap_free_frac or any_free_veto)
    g4 = bool(ov <= cfg.max_axial_overlap_m and not any_free_veto)
    g5 = bool(any_bridged)
    occ_cons = bool(g1 and g2 and g3 and g4)
    gates = dict(G1_collinear=g1, G2_radius_coaxial=g2, G3_gap_occlusion=g3,
                 G4_disjoint_and_consistent=g4, G5_cross_frame_bridge=g5)
    if not (g1 and g2 and ov <= cfg.max_axial_overlap_m):
        dec, st, rsn = "rejected", "rejected_geometry", "failed_collinearity_radius_or_overlap"
    elif has_intervening:
        dec, st, rsn = "rejected", "rejected_non_adjacent", "intervening_fragment_inside_gap"
    elif free_refuted:
        dec, st, rsn = "rejected", "rejected_free_space", "observed_free_space_in_gap"
    elif not g3:
        dec, st, rsn = "rejected", "rejected_unobserved", "insufficient_current_view_ray_coverage"
    elif cfg.require_bridge and not g5:
        if n_rej > 0 and n_cons == 0:
            dec, st, rsn = "rejected", "rejected_wrong_views", "all_reference_views_failed_anchor_check"
        else:
            dec, st, rsn = "rejected", "rejected_no_bridge", "no_consistent_cross_frame_bridge"
    else:
        dec = "accepted"
        st = "matched_bridged" if g5 else "matched_occlusion_only"
        rsn = "verified_unique_candidate"
    return PairEvidence(
        pair=(fa.fragment_id, fb.fragment_id), decision=dec, status=st, reason=rsn,
        endpoints_used=(ia, ib), gap_endpoints_w=(r3(ea), r3(eb)),
        min_dist_m=rf(min_d), ep_dist_m=rf(ep_dist), angle_deg=rf(ang, 3),
        lat_offset_m=rf(lat_3d), skew_dist_m=rf(skew_d), dr_med_m=rf(dr_med),
        joint_rad_med_m=rf(gj["rad_med_m"]), joint_rad_p95_m=rf(gj["rad_p95_m"]),
        joint_span_m=rf(gj["span_m"]), axial_overlap_m=rf(ov), gates=gates,
        occlusion_consistent=occ_cons, free_space_refuted=free_refuted,
        free_space_evidence=gap_cur,
        bridge_evidence=dict(any_bridged=any_bridged, consistent_views=n_cons,
                             rejected_views=n_rej, per_view=dict(sorted(b_views.items()))),
    )


def resolve_unique_matches(pairs: Sequence[PairEvidence]) -> list[PairEvidence]:
    """Reject competing matches sharing the same fragment endpoint, and any cycles."""
    ep_edges: dict[tuple[str, int], list[int]] = {}
    for idx, pe in enumerate(pairs):
        if pe.decision != "accepted":
            continue
        ep_edges.setdefault((pe.pair[0], pe.endpoints_used[0]), []).append(idx)
        ep_edges.setdefault((pe.pair[1], pe.endpoints_used[1]), []).append(idx)
    out = list(pairs)
    ambig: dict[int, set[tuple[str, str]]] = {}
    for idxs in ep_edges.values():
        if len(idxs) >= 2:
            for i in idxs:
                ambig.setdefault(i, set()).update(out[j].pair for j in idxs if j != i)
    for i, comp in ambig.items():
        d = asdict(out[i])
        d.update(decision="rejected", status="rejected_ambiguous",
                 reason="multiple_candidates_competing_for_same_endpoint",
                 competing_pairs=tuple(sorted(comp)))
        out[i] = PairEvidence(**d)

    adj: dict[str, list[tuple[str, int]]] = {}
    for i, pe in enumerate(out):
        if pe.decision == "accepted":
            adj.setdefault(pe.pair[0], []).append((pe.pair[1], i))
            adj.setdefault(pe.pair[1], []).append((pe.pair[0], i))
    seen: set[str] = set()
    for node in sorted(adj):
        if node in seen:
            continue
        stk, nodes, edges = [node], set(), set()
        while stk:
            cur = stk.pop()
            if cur in nodes:
                continue
            nodes.add(cur)
            for nb, ei in adj.get(cur, ()):
                edges.add(ei)
                if nb not in nodes:
                    stk.append(nb)
        seen |= nodes
        if len(edges) >= len(nodes):
            for ei in edges:
                d = asdict(out[ei])
                d.update(decision="rejected", status="rejected_cycle",
                         reason="cycle_in_accepted_match_graph")
                out[ei] = PairEvidence(**d)
    return out
