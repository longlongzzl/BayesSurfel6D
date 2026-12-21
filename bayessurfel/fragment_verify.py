"""Pure in-memory cross-frame fragment verification with uncertainty rejection.

Example (pure CPU, no no GPU, no disk I/O):
    >>> from bayessurfel.fragment_verify import CalibratedView, VerifyConfig, verify_fragments
    >>> cur = [CalibratedView("w_now", depth_now, K_w, T_wc_now, depth_range=(0.07, 0.50))]
    >>> ref = [CalibratedView("w_prev", depth_prev, K_w, T_wc_prev,
    ...                       T_cur_from_view=T_delta_vis, depth_range=(0.07, 0.50))]
    >>> res = verify_fragments({"a": pts_a, "b": pts_b, "top": pts_top},
    ...                        cur, ref, trajectory_id="traj_01")
    >>> res.accepted_matches  # unique verified pairs; () when rejected or ambiguous
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from bayessurfel.fragment_gates import (
    check_view_anchor,
    closest_points_3d,
    fit_fragment_geometry,
    ray_classify_points,
)
from bayessurfel.fragment_matching import evaluate_pair_evidence, resolve_unique_matches
from bayessurfel.fragment_schema import (
    CalibratedView,
    CrossingZone,
    FragmentInput,
    FragmentVerifyResult,
    MatchGroup,
    PairEvidence,
    VerifyConfig,
    ViewAudit,
    r3,
    rf,
)


def _normalize_inputs(
    fragments: Mapping[str, np.ndarray] | Sequence[FragmentInput],
    current_views: Sequence[CalibratedView],
    reference_views: Sequence[CalibratedView],
    trajectory_id: str | None,
) -> tuple[list[FragmentInput], list[CalibratedView], list[CalibratedView]]:
    frags = [FragmentInput(str(k), v) for k, v in fragments.items()] if isinstance(fragments, Mapping) else list(fragments)
    fids = [f.fragment_id for f in frags]
    if len(set(fids)) != len(fids):
        raise ValueError("duplicate fragment_id in fragments")
    frags.sort(key=lambda f: f.fragment_id)

    all_views = list(current_views) + list(reference_views)
    vids = [v.view_id for v in all_views]
    if len(set(vids)) != len(vids):
        raise ValueError("duplicate view_id across current_views and reference_views")
    if trajectory_id is not None and (not isinstance(trajectory_id, str) or not trajectory_id.strip()):
        raise ValueError("trajectory_id must be None or a non-empty string")
    ref_tid = trajectory_id
    for vw in all_views:
        if vw.trajectory_id is not None:
            if ref_tid is None:
                ref_tid = vw.trajectory_id
            elif vw.trajectory_id != ref_tid:
                raise ValueError(f"cross-trajectory view rejected: {vw.view_id!r} ({vw.trajectory_id!r} != {ref_tid!r})")
    return frags, sorted(current_views, key=lambda v: v.view_id), sorted(reference_views, key=lambda v: v.view_id)


def _subtract_iv(base: Sequence[tuple[float, float]], cuts: Sequence[tuple[float, float]],
                 min_len: float) -> tuple[tuple[float, float], ...]:
    cur = list(base)
    for c0, c1 in cuts:
        nxt: list[tuple[float, float]] = []
        for a, b in cur:
            if c1 <= a or c0 >= b:
                nxt.append((a, b))
            else:
                if a < c0:
                    nxt.append((a, c0))
                if c1 < b:
                    nxt.append((c1, b))
        cur = nxt
    return tuple((rf(a), rf(b)) for a, b in sorted(cur) if (b - a) >= min_len)


def _audit_views(pts_map: Mapping[str, np.ndarray], c_views: Sequence[CalibratedView],
                 r_views: Sequence[CalibratedView], cfg: VerifyConfig) -> tuple[dict[str, dict[str, Any]], list[ViewAudit]]:
    anchor_cache = {vw.view_id: check_view_anchor(pts_map, vw, cfg) for vw in r_views}
    empty = dict(inb=0, hit=0, occ=0, free=0, unocc=0, free_frac=0.0)
    audits: list[ViewAudit] = []
    for vw in c_views:
        anc = check_view_anchor(pts_map, vw, cfg) if pts_map else empty
        audits.append(ViewAudit(vw.view_id, "current", "active", anc["inb"], anc["hit"],
                                anc["occ"], anc["free"], anc["free_frac"], vw.trajectory_id))
    for vw in r_views:
        anc = anchor_cache[vw.view_id] if pts_map else empty
        if not pts_map or anc.get("unocc", 0) < cfg.min_anchor_hits:
            vst = "unanchored_or_oob"
        elif anc["free_frac"] > cfg.max_anchor_free_frac:
            vst = "global_anchor_mismatch"
        else:
            vst = "consistent"
        audits.append(ViewAudit(vw.view_id, "reference", vst, anc["inb"], anc["hit"],
                                anc["occ"], anc["free"], anc["free_frac"], vw.trajectory_id))
    return anchor_cache, audits


def _build_crossings(
    raw_groups: Sequence[tuple[tuple[str, ...], dict[str, Any], np.ndarray]],
    c_views: Sequence[CalibratedView], cfg: VerifyConfig, up_u: np.ndarray | None,
) -> tuple[list[CrossingZone], dict[str, list[tuple[float, float, str, str]]]]:
    crossings: list[CrossingZone] = []
    cuts_map: dict[str, list[tuple[float, float, str, str]]] = {"+".join(m): [] for m, _, _ in raw_groups}
    for i in range(len(raw_groups)):
        for j in range(i + 1, len(raw_groups)):
            mi, gi, _ = raw_groups[i]
            mj, gj, _ = raw_groups[j]
            if gi["shape_class"] == "blob_or_planar" or gj["shape_class"] == "blob_or_planar":
                continue
            gid_i, gid_j = "+".join(mi), "+".join(mj)
            si, sj, sep, qi, qj = closest_points_3d(gi["center"], gi["axis"], gj["center"], gj["axis"])
            if sep > cfg.crossing_max_sep_m:
                continue
            if not (gi["u_min"] - cfg.crossing_seg_pad_m <= si <= gi["u_max"] + cfg.crossing_seg_pad_m):
                continue
            if not (gj["u_min"] - cfg.crossing_seg_pad_m <= sj <= gj["u_max"] + cfg.crossing_seg_pad_m):
                continue
            ang = math.degrees(math.acos(min(1.0, abs(float(gi["axis"] @ gj["axis"])))))
            v_ord = {
                vw.view_id: (gid_i if float(np.linalg.norm(qi - vw.T_cur_cam[:3, 3])) <= float(np.linalg.norm(qj - vw.T_cur_cam[:3, 3])) else gid_j)
                for vw in c_views
            }
            u_ord = None if up_u is None else (gid_i if float((qi - qj) @ up_u) >= 0.0 else gid_j)
            crossings.append(CrossingZone(
                pair=(gid_i, gid_j), sep_3d_m=rf(sep),
                surface_clearance_proxy_m=rf(sep - (gi["rad_med_m"] + gj["rad_med_m"])),
                acute_angle_deg=rf(ang, 3), point_a_w=r3(qi), point_b_w=r3(qj),
                u_a_m=rf(si), u_b_m=rf(sj), exclusion_half_width_m=rf(cfg.crossing_exclusion_m),
                view_depth_order=v_ord, up_axis_order=u_ord,
            ))
            cuts_map[gid_i].append((si - cfg.crossing_exclusion_m, si + cfg.crossing_exclusion_m, "crossing_zone", gid_j))
            cuts_map[gid_j].append((sj - cfg.crossing_exclusion_m, sj + cfg.crossing_exclusion_m, "crossing_zone", gid_i))
    return crossings, cuts_map


def _build_groups(
    raw_groups: Sequence[tuple[tuple[str, ...], dict[str, Any], np.ndarray]],
    pts_map: Mapping[str, np.ndarray], pairs: Sequence[PairEvidence],
    acc_status: Mapping[tuple[str, str], str],
    cuts_map: Mapping[str, Sequence[tuple[float, float, str, str]]],
    c_views: Sequence[CalibratedView], cfg: VerifyConfig,
) -> list[MatchGroup]:
    groups: list[MatchGroup] = []
    for mids, gg, pj in raw_groups:
        gid = "+".join(mids)
        ctr, ax = gg["center"], gg["axis"]
        vis_iv: list[tuple[float, float]] = []
        vis_ep: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
        for m in mids:
            um = (pts_map[m] - ctr[None, :]) @ ax
            a, b = float(um.min()), float(um.max())
            vis_iv.append((rf(a), rf(b)))
            vis_ep[m] = (r3(ctr + a * ax), r3(ctr + b * ax))
        vis_iv.sort()
        gaps = tuple((rf(vis_iv[k][1]), rf(vis_iv[k + 1][0]))
                     for k in range(len(vis_iv) - 1) if vis_iv[k + 1][0] > vis_iv[k][1] + 1e-4)
        ex = tuple(sorted((rf(c0), rf(c1), rsn, pid) for c0, c1, rsn, pid in cuts_map[gid]))
        safe = _subtract_iv(vis_iv, [(c0, c1) for c0, c1, _, _ in ex], cfg.min_safe_span_m)
        flags: set[str] = set()
        if ex:
            flags.add("crossing_zone")
        if gaps:
            flags.add("single_frame_gap_occluded")
        if len(c_views) >= 2:
            rc = ray_classify_points(pj, c_views, cfg, None, hit_tol_m=cfg.anchor_hit_tol_m)["per_view"]
            if sum(1 for v in rc.values() if v["hit"] >= cfg.min_dual_view_hits) < 2:
                flags.add("single_view_only")
        elif len(c_views) == 1:
            flags.add("single_view_only")
        mset = set(mids)
        for pe in pairs:
            if (set(pe.pair) & mset) and not set(pe.pair).issubset(mset):
                if pe.status == "rejected_ambiguous":
                    flags.add("ambiguous_partner_rejected")
                elif pe.status == "rejected_free_space":
                    flags.add("free_space_partner_rejected")
        if len(mids) > 1:
            gst = "verified_group" if all(acc_status.get(p) == "matched_bridged" for p in acc_status if set(p).issubset(mset)) else "occlusion_only_group"
        elif gg["shape_class"] == "elongated":
            gst = "singleton_elongated"
        elif gg["shape_class"] == "short_segment":
            gst = "singleton_short_ambiguous"
            flags.add("low_elongation_ambiguous")
        else:
            gst = "singleton_other"
        groups.append(MatchGroup(
            group_id=gid, member_ids=mids, is_merged=(len(mids) > 1), status=gst,
            n_pts=gg["n_pts"], center_w=r3(ctr), axis_w=r3(ax), span_m=rf(gg["span_m"]),
            rad_med_m=rf(gg["rad_med_m"]), rad_p95_m=rf(gg["rad_p95_m"]),
            visible_intervals_m=tuple(vis_iv), visible_endpoints_w=vis_ep,
            occluded_gap_intervals_m=gaps, safe_intervals_m=safe,
            exclusion_zones_m=ex, flags=tuple(sorted(flags)),
        ))
    return groups


def verify_fragments(
    fragments: Mapping[str, np.ndarray] | Sequence[FragmentInput],
    current_views: Sequence[CalibratedView],
    reference_views: Sequence[CalibratedView] = (),
    *,
    config: VerifyConfig | None = None,
    occluder_clouds: Mapping[str, np.ndarray] | None = None,
    trajectory_id: str | None = None,
    up_axis_w: np.ndarray | None = None,
) -> FragmentVerifyResult:
    """Verify cross-frame fragment identity in memory with strict rejection gates."""
    cfg = VerifyConfig() if config is None else config
    up_u = None
    if up_axis_w is not None:
        ua = np.asarray(up_axis_w, dtype=np.float64)
        if ua.shape != (3,) or not np.isfinite(ua).all() or np.linalg.norm(ua) < 1e-6:
            raise ValueError("up_axis_w must be a finite non-zero 3-vector or None")
        up_u = ua / np.linalg.norm(ua)
    frags, c_views, r_views = _normalize_inputs(fragments, current_views, reference_views, trajectory_id)
    pts_map = {f.fragment_id: f.points_w for f in frags}
    gmap = {f.fragment_id: fit_fragment_geometry(f.points_w, cfg) for f in frags}
    tmap = {f.fragment_id: cKDTree(f.points_w) for f in frags}
    occ_trees: dict[str, cKDTree] = {}
    if occluder_clouds:
        for ok, op in sorted(occluder_clouds.items()):
            arr = np.asarray(op, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
                raise ValueError(f"occluder_clouds[{ok!r}] must be finite (N, 3)")
            if len(arr):
                occ_trees[f"occ:{ok}"] = cKDTree(arr)

    anchor_cache, audits = _audit_views(pts_map, c_views, r_views, cfg)
    raw_pairs = [
        evaluate_pair_evidence(
            frags[i], gmap[frags[i].fragment_id], tmap[frags[i].fragment_id],
            frags[j], gmap[frags[j].fragment_id], tmap[frags[j].fragment_id],
            c_views, r_views,
            {**{k: tmap[k] for k in tmap if k not in (frags[i].fragment_id, frags[j].fragment_id)}, **occ_trees},
            [tmap[k] for k in sorted(tmap) if k not in (frags[i].fragment_id, frags[j].fragment_id)],
            anchor_cache, cfg,
        )
        for i in range(len(frags)) for j in range(i + 1, len(frags))
    ]
    pairs = resolve_unique_matches(raw_pairs)

    adj: dict[str, set[str]] = {f.fragment_id: set() for f in frags}
    acc_status: dict[tuple[str, str], str] = {}
    for pe in pairs:
        if pe.decision == "accepted":
            adj[pe.pair[0]].add(pe.pair[1])
            adj[pe.pair[1]].add(pe.pair[0])
            acc_status[pe.pair] = pe.status
    visited: set[str] = set()
    raw_groups: list[tuple[tuple[str, ...], dict[str, Any], np.ndarray]] = []
    for fid in sorted(pts_map):
        if fid in visited:
            continue
        comp, stk = set(), [fid]
        while stk:
            cur = stk.pop()
            if cur in comp:
                continue
            comp.add(cur)
            stk.extend(sorted(adj[cur] - comp))
        visited |= comp
        mids = tuple(sorted(comp))
        pj = np.vstack([pts_map[m] for m in mids])
        raw_groups.append((mids, fit_fragment_geometry(pj, cfg), pj))

    crossings, cuts_map = _build_crossings(raw_groups, c_views, cfg, up_u)
    groups = _build_groups(raw_groups, pts_map, pairs, acc_status, cuts_map, c_views, cfg)
    acc = tuple(pe.pair for pe in pairs if pe.decision == "accepted")
    rej = tuple((pe.pair[0], pe.pair[1], pe.status) for pe in pairs if pe.decision == "rejected")
    return FragmentVerifyResult(
        schema_version="bayessurfel_fragment_verify_v1", trajectory_id=trajectory_id,
        accepted_matches=acc, rejected_pairs=rej,
        groups=tuple(groups), pairs=tuple(pairs),
        crossings=tuple(crossings), view_audits=tuple(audits),
    )


__all__ = [
    "CalibratedView", "CrossingZone", "FragmentInput", "FragmentVerifyResult",
    "MatchGroup", "PairEvidence", "VerifyConfig", "ViewAudit", "verify_fragments",
    "ConsistencyConfig", "FragmentConsistencyResult", "audit_fragment_consistency",
]

from bayessurfel.fragment_consistency import (  # noqa: E402
    ConsistencyConfig,
    FragmentConsistencyResult,
    audit_fragment_consistency,
)

