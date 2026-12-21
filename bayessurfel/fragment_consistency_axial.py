"""SE(3)-invariant ray-support, reverse-tube, fitted-arc, and axial observability.

Pure in-memory NumPy/SciPy (no PyTorch, OpenCV, GPU, or disk I/O).
Reuses `bayessurfel.fragment_gates` primitives without relying on tick, RGB
color, workstation coordinates, or ground truth.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from bayessurfel.fragment_consistency_schema import AxialObservability, ConsistencyConfig, opt_rf
from bayessurfel.fragment_gates import backproject_tube_points, ray_classify_points
from bayessurfel.fragment_schema import CalibratedView, VerifyConfig, r3, rf


def ray_support_detail(
    pts: np.ndarray, vw: CalibratedView, cfg: VerifyConfig,
    self_tree: cKDTree | None, other_trees: Sequence[cKDTree],
    hit_tol_m: float | None = None,
) -> dict[str, Any]:
    """Compute per-view hit/occ/free, 1-px tolerant free, self-occ, and residuals."""
    n = len(pts)
    if n == 0:
        return dict(n_pts=0, inb=0, valid=0, hit=0, occ=0, free=0, inv=0, unocc=0,
                    free_frac=0.0, free_1px=0, free_frac_1px=0.0, occ_frac=0.0,
                    self_occ=0, self_occ_frac=0.0, other_occ=0,
                    hit_res_med_m=None, hit_res_abs_med_m=None, occ_depth_med_m=None, px_pitch_med_m=None)
    htol = cfg.anchor_hit_tol_m if hit_tol_m is None else hit_tol_m
    otol = max(htol, cfg.occ_tol_m)
    dimg = vw.depth_m
    H, W = dimg.shape
    Tcc = vw.T_cur_cam
    Tci = np.linalg.inv(Tcc)
    pc = pts @ Tci[:3, :3].T + Tci[:3, 3][None, :]
    zg = pc[:, 2]
    okz = zg > 1e-4
    zs = np.where(okz, zg, 1.0)
    uu = np.where(okz, np.rint(vw.K[0, 0] * pc[:, 0] / zs + vw.K[0, 2]).astype(int), -1)
    vv = np.where(okz, np.rint(vw.K[1, 1] * pc[:, 1] / zs + vw.K[1, 2]).astype(int), -1)
    inb = okz & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    do = np.zeros(n, dtype=np.float64)
    do[inb] = dimg[vv[inb], uu[inb]]
    val = inb & np.isfinite(do) & (do > 0.0)
    if vw.depth_range is not None:
        val &= (do >= vw.depth_range[0]) & (do <= vw.depth_range[1])
    dz = do - zg
    hit = val & (np.abs(dz) <= htol)
    occ = val & (dz < -otol)
    free = val & (dz > cfg.free_tol_m)

    f1px = 0
    if free.any():
        dr = vw.depth_range
        for ui, vi, zi in zip(uu[free], vv[free], zg[free]):
            patch = dimg[max(0, vi - 1):min(H, vi + 2), max(0, ui - 1):min(W, ui + 2)]
            mk = np.isfinite(patch) & (patch > 0.0)
            if dr is not None:
                mk &= (patch >= dr[0]) & (patch <= dr[1])
            if not np.any(mk & (patch <= zi + cfg.free_tol_m)):
                f1px += 1

    self_occ = other_occ = 0
    occ_dz_med = None
    if occ.any():
        occ_dz_med = float(np.median(-dz[occ]))
        if self_tree is not None or other_trees:
            uo, vo, ddo = uu[occ], vv[occ], do[occ]
            p_cam = np.stack([(uo - vw.K[0, 2]) * ddo / vw.K[0, 0],
                              (vo - vw.K[1, 2]) * ddo / vw.K[1, 1], ddo], axis=1)
            p_cur = p_cam @ Tcc[:3, :3].T + Tcc[:3, 3][None, :]
            if other_trees:
                d_oth = np.minimum.reduce([t.query(p_cur, k=1)[0] for t in other_trees])
            else:
                d_oth = np.full(len(p_cur), math.inf)
            is_oth = d_oth < cfg.occluder_match_m
            other_occ = int(is_oth.sum())
            if self_tree is not None and (~is_oth).any():
                d_self = self_tree.query(p_cur[~is_oth], k=1)[0]
                self_occ = int((d_self < cfg.occluder_match_m).sum())

    nh, no, nf, nv = int(hit.sum()), int(occ.sum()), int(free.sum()), int(val.sum())
    unocc = nh + nf
    f_med = 0.5 * (float(vw.K[0, 0]) + float(vw.K[1, 1]))
    pitch = float(np.median(zg[inb])) / max(f_med, 1e-6) if inb.any() else None
    return dict(
        n_pts=n, inb=int(inb.sum()), valid=nv, hit=nh, occ=no, free=nf,
        inv=int(n - nv), unocc=unocc,
        free_frac=round(nf / max(unocc, 1), 4),
        free_1px=f1px, free_frac_1px=round(f1px / max(unocc, 1), 4),
        occ_frac=round(no / max(nv, 1), 4),
        self_occ=self_occ, self_occ_frac=round(self_occ / max(nv, 1), 4),
        other_occ=other_occ,
        hit_res_med_m=opt_rf(float(np.median(dz[hit]))) if nh else None,
        hit_res_abs_med_m=opt_rf(float(np.median(np.abs(dz[hit])))) if nh else None,
        occ_depth_med_m=opt_rf(occ_dz_med),
        px_pitch_med_m=opt_rf(pitch),
    )


def reverse_tube_detail(
    geom: dict[str, Any], vw_ref: CalibratedView, cur_views: Sequence[CalibratedView],
    cfg: VerifyConfig, ccfg: ConsistencyConfig, other_trees: Sequence[cKDTree],
) -> dict[str, Any]:
    """Backproject reference-view tube around fragment and verify against current views."""
    empty = dict(rev_n=0, rev_hit=0, rev_free_frac_1px=None, rev_hit_res_med_m=None,
                 rev_hit_res_abs_med_m=None, rev_px_pitch_med_m=None)
    if not cur_views or geom["shape_class"] == "blob_or_planar":
        return empty
    tube_r = min(float(geom["rad_p95_m"]) + 0.003, cfg.max_tube_radius_m)
    bp = backproject_tube_points(
        vw_ref, geom["center"], geom["axis"],
        float(geom["u_min"]) - 0.004, float(geom["u_max"]) + 0.004,
        tube_r, other_trees,
    )
    if len(bp) < ccfg.min_rev_points:
        return dict(empty, rev_n=int(len(bp)))
    best_ff1 = -1.0
    best_abs_hmed = -1.0
    worst_hmed: float | None = None
    worst_habs: float | None = None
    worst_pitch: float | None = None
    tot_hit = 0
    for cv in cur_views:
        st = ray_support_detail(bp, cv, cfg, None, ())
        tot_hit = max(tot_hit, st["hit"])
        if st["unocc"] >= cfg.min_anchor_hits:
            best_ff1 = max(best_ff1, st["free_frac_1px"])
        if st["hit"] >= cfg.min_anchor_hits and st["hit_res_med_m"] is not None:
            ah = abs(st["hit_res_med_m"])
            if ah > best_abs_hmed:
                best_abs_hmed = ah
                worst_hmed = st["hit_res_med_m"]
                worst_habs = st["hit_res_abs_med_m"]
                worst_pitch = st["px_pitch_med_m"]
    return dict(
        rev_n=int(len(bp)), rev_hit=tot_hit,
        rev_free_frac_1px=None if best_ff1 < 0.0 else round(best_ff1, 4),
        rev_hit_res_med_m=worst_hmed, rev_hit_res_abs_med_m=worst_habs,
        rev_px_pitch_med_m=worst_pitch,
    )


def fit_fitted_axis_arc(pts: np.ndarray, geom: dict[str, Any]) -> tuple[tuple[float, float, float] | None, float | None, float | None, float | None]:
    """Fit cross-sectional circle in PCA (v, w) frame; return SE(3)-invariant arc & cond."""
    if len(pts) < 15 or geom["shape_class"] == "blob_or_planar":
        return None, None, None, None
    ctr = geom["center"]
    v_ax, w_ax = geom["basis"][:, 1], geom["basis"][:, 2]
    rel = pts - ctr[None, :]
    x, y = rel @ v_ax, rel @ w_ax
    r_init = float(np.clip(geom["rad_med_m"], 0.0025, 0.020))
    res = least_squares(
        lambda p: np.hypot(x - p[0], y - p[1]) - p[2],
        [0.0, 0.0, r_init],
        bounds=([-0.03, -0.03, 0.0015], [0.03, 0.03, 0.040]),
        loss="soft_l1", f_scale=0.0008,
    )
    vc, wc, rr = float(res.x[0]), float(res.x[1]), float(res.x[2])
    c_fit = ctr + vc * v_ax + wc * w_ax
    dx, dy = x - vc, y - wc
    rad = np.hypot(dx, dy)
    wall = np.abs(rad - rr) <= max(0.003, 0.4 * rr)
    if int(wall.sum()) < 8:
        wall = rad > 0.0015
    if int(wall.sum()) < 4:
        return r3(c_fit), rf(rr), None, None
    ang = np.sort(np.arctan2(dy[wall], dx[wall]))
    gaps = np.diff(np.append(ang, ang[0] + 2.0 * math.pi))
    arc_deg = max(0.0, min(360.0, 360.0 - math.degrees(float(gaps.max()))))
    # Transverse 2x2 Fisher condition number from fitted outward radial normals
    nx, ny = dx[wall] / rad[wall], dy[wall] / rad[wall]
    H2 = np.array([[float(np.sum(nx * nx)), float(np.sum(nx * ny))],
                   [float(np.sum(nx * ny)), float(np.sum(ny * ny))]], dtype=np.float64)
    ev = np.linalg.eigvalsh(H2)
    cond = float(ev[1] / max(ev[0], 1e-12)) if ev[0] > 1e-6 else None
    return r3(c_fit), rf(rr), round(arc_deg, 2), (None if cond is None else round(cond, 2))


def _probe_end_boundary(
    ctr: np.ndarray, basis: np.ndarray, u_end: float, side: int,
    views: Sequence[CalibratedView], cfg: VerifyConfig, ccfg: ConsistencyConfig,
) -> str:
    """Classify ray evidence immediately beyond an endpoint using PCA-aligned disk."""
    if not views:
        return "unobserved"
    ax, e1, e2 = basis[:, 0], basis[:, 1], basis[:, 2]
    samps = []
    for du in ccfg.end_probe_offsets_m:
        base = ctr + (u_end + side * du) * ax
        samps.append(base)
        for k in range(6):
            th = k * (math.pi / 3.0)
            samps.append(base + 0.003 * (math.cos(th) * e1 + math.sin(th) * e2))
    rc = ray_classify_points(np.asarray(samps, dtype=np.float64), views, cfg, None)
    if rc["inv_frac"] >= 0.65:
        return "unobserved"
    if rc["free_frac"] >= ccfg.end_probe_free_frac:
        return "free_boundary"
    if rc["occ_frac"] >= ccfg.end_probe_occ_frac and rc["hit_frac"] < ccfg.end_probe_hit_frac:
        return "occluded"
    if rc["hit_frac"] >= ccfg.end_probe_hit_frac:
        return "hit_continues"
    return "occluded_or_contact"


def assess_axial_observability(
    pts: np.ndarray, geom: dict[str, Any], cur_views: Sequence[CalibratedView],
    ref_views_cons: Sequence[CalibratedView], cfg: VerifyConfig,
    ccfg: ConsistencyConfig, other_trees: Sequence[cKDTree],
    duplicate_view_ids: set[str] | None = None,
) -> AxialObservability | None:
    """Evaluate SE(3)-invariant axial shift observability, end boundaries, and tip shift."""
    if geom["shape_class"] == "blob_or_planar":
        return None
    ctr, basis = geom["center"], geom["basis"]
    ax = basis[:, 0]
    u_min, u_max = float(geom["u_min"]), float(geom["u_max"])
    c_fit, r_fit, arc_deg, t_cond = fit_fitted_axis_arc(pts, geom)
    dup_ids = set() if duplicate_view_ids is None else duplicate_view_ids

    def _fwd_probe(side: int) -> tuple[bool, float | None]:
        if not ref_views_cons:
            return False, None
        shifted = pts + (side * ccfg.axial_probe_shift_m) * ax[None, :]
        max_ff1 = 0.0
        obs = False
        any_eval = False
        for vw in ref_views_cons:
            b = ray_support_detail(pts, vw, cfg, None, ())
            s = ray_support_detail(shifted, vw, cfg, None, ())
            if s["unocc"] < cfg.min_anchor_hits:
                continue
            any_eval = True
            max_ff1 = max(max_ff1, s["free_frac_1px"])
            if s["free_frac_1px"] >= ccfg.min_probe_ff1 and (s["free_frac"] - b["free_frac"]) >= ccfg.min_probe_ff0_delta:
                obs = True
        return obs, (round(max_ff1, 4) if any_eval else None)

    fp_obs, fp_ff1 = _fwd_probe(+1)
    fm_obs, fm_ff1 = _fwd_probe(-1)
    p_cur = _probe_end_boundary(ctr, basis, u_max, +1, cur_views, cfg, ccfg)
    m_cur = _probe_end_boundary(ctr, basis, u_min, -1, cur_views, cfg, ccfg)

    pv_p_end: dict[str, str] = {}
    pv_m_end: dict[str, str] = {}
    pv_p_sh: dict[str, float | None] = {}
    pv_m_sh: dict[str, float | None] = {}
    p_all: list[float] = []
    m_all: list[float] = []
    p_uniq: list[float] = []
    m_uniq: list[float] = []
    tip_bad_vids: set[str] = set()
    tube_r = min(float(geom["rad_p95_m"]) + 0.002, cfg.max_tube_radius_m, 0.010)
    marg = ccfg.tip_search_margin_m
    for vw in ref_views_cons:
        bp = backproject_tube_points(vw, ctr, ax, u_min - marg, u_max + marg, tube_r, other_trees)
        if len(bp) < ccfg.min_rev_points:
            pv_p_end[vw.view_id] = pv_m_end[vw.view_id] = "unobserved"
            pv_p_sh[vw.view_id] = pv_m_sh[vw.view_id] = None
            continue
        ub = np.sort((bp - ctr[None, :]) @ ax)
        k_trim = min(2, len(ub) // 20)
        ru_min, ru_max = float(ub[k_trim]), float(ub[-1 - k_trim])
        pr = _probe_end_boundary(ctr, basis, ru_max, +1, (vw,), cfg, ccfg)
        mr = _probe_end_boundary(ctr, basis, ru_min, -1, (vw,), cfg, ccfg)
        pv_p_end[vw.view_id], pv_m_end[vw.view_id] = pr, mr
        # Check free-boundary shift AND overflow (> tip_search_margin_m) when ref continues past cur free tip
        ps_val: float | None = None
        if pr == "free_boundary" and p_cur in ("free_boundary", "hit_continues"):
            ps_val = u_max - ru_max
        elif p_cur == "free_boundary" and pr == "hit_continues" and (ru_max - u_max) >= marg - 0.002:
            if int(((ub > u_max + 0.005) & (ub < u_max + marg - 0.004)).sum()) >= 5:
                ps_val = u_max - ru_max
        ms_val: float | None = None
        if mr == "free_boundary" and m_cur in ("free_boundary", "hit_continues"):
            ms_val = u_min - ru_min
        elif m_cur == "free_boundary" and mr == "hit_continues" and (u_min - ru_min) >= marg - 0.002:
            if int(((ub < u_min - 0.005) & (ub > u_min - marg + 0.004)).sum()) >= 5:
                ms_val = u_min - ru_min
        pv_p_sh[vw.view_id], pv_m_sh[vw.view_id] = opt_rf(ps_val), opt_rf(ms_val)
        if ps_val is not None:
            p_all.append(ps_val)
            if vw.view_id not in dup_ids:
                p_uniq.append(ps_val)
            if abs(ps_val) > ccfg.max_axial_tip_shift_m:
                tip_bad_vids.add(vw.view_id)
        if ms_val is not None:
            m_all.append(ms_val)
            if vw.view_id not in dup_ids:
                m_uniq.append(ms_val)
            if abs(ms_val) > ccfg.max_axial_tip_shift_m:
                tip_bad_vids.add(vw.view_id)

    def _agg_end(states: Sequence[str]) -> str:
        for st in ("free_boundary", "occluded", "hit_continues"):
            if st in states:
                return st
        return states[0] if states else "unobserved"

    p_ref, m_ref = _agg_end(list(pv_p_end.values())), _agg_end(list(pv_m_end.values()))
    p_sh = opt_rf(float(np.median(p_uniq or p_all))) if p_all else None
    m_sh = opt_rf(float(np.median(m_uniq or m_all))) if m_all else None
    # Worst-case per-view shift (never median, so opposite +/- offsets cannot cancel!)
    all_abs = [abs(x) for x in (*p_all, *m_all)]
    max_sh = opt_rf(max(all_abs)) if all_abs else None
    p_sp = opt_rf(max(p_all) - min(p_all)) if len(p_all) >= 2 else None
    m_sp = opt_rf(max(m_all) - min(m_all)) if len(m_all) >= 2 else None
    tip_bad = bool(max_sh is not None and max_sh > ccfg.max_axial_tip_shift_m)
    sp_bad = bool(any(sp is not None and sp > ccfg.max_axial_tip_spread_m for sp in (p_sp, m_sp)))

    p_free = bool(p_cur == "free_boundary" and p_ref == "free_boundary") or fp_obs
    m_free = bool(m_cur == "free_boundary" and m_ref == "free_boundary") or fm_obs
    a_status = "bilateral_observable" if (p_free and m_free) else ("one_sided_only" if (p_free or m_free) else "unobservable")

    uncon = []
    reasons = []
    if not fp_obs:
        uncon.append(r3(ax))
        reasons.append("plus_u_unobservable_in_forward_rays")
    if not fm_obs:
        uncon.append(r3(-ax))
        reasons.append("minus_u_unobservable_in_forward_rays")
    if a_status == "unobservable":
        reasons.append("no_confirmed_free_end_boundary")
    elif a_status == "one_sided_only":
        reasons.append("axial_one_sided_observability_only")
    if tip_bad:
        reasons.append("axial_free_end_tip_shift_exceeded")
    if sp_bad:
        reasons.append("axial_free_end_tip_spread_exceeded")
    reasons.append("roll_unobservable_in_pure_depth")
    return AxialObservability(
        axis_w=r3(ax), center_fit_w=c_fit, radius_fit_m=r_fit,
        cyl_arc_deg=arc_deg, transverse_cond=t_cond,
        probe_shift_m=rf(ccfg.axial_probe_shift_m),
        fwd_plus_u_observable=fp_obs, fwd_minus_u_observable=fm_obs,
        fwd_plus_u_ff1=fp_ff1, fwd_minus_u_ff1=fm_ff1,
        plus_u_end_cur=p_cur, minus_u_end_cur=m_cur,
        plus_u_end_ref=p_ref, minus_u_end_ref=m_ref,
        plus_u_ref_shift_m=p_sh, minus_u_ref_shift_m=m_sh,
        max_abs_tip_shift_m=max_sh, tip_shift_exceeded=tip_bad,
        axial_status=a_status, roll_observable=False,
        unconstrained_axes_w=tuple(uncon), reasons=tuple(reasons),
        per_view_plus_u_end=pv_p_end, per_view_minus_u_end=pv_m_end,
        per_view_plus_u_shift_m=pv_p_sh, per_view_minus_u_shift_m=pv_m_sh,
        plus_u_shift_spread_m=p_sp, minus_u_shift_spread_m=m_sp,
        tip_shift_spread_exceeded=sp_bad, tip_inconsistent_views=tuple(sorted(tip_bad_vids)),
    )
