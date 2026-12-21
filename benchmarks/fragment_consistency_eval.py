"""Offline verification & QA sheet for `pose-v0.1.3` `audit_fragment_consistency`.

Strictly read-only on `W123/W124` `--fragments-npz`
and same-trajectory `--w123-dir`.
Zero GT, zero DPE feedback, `sim_only`, strictly validates `verify_fragments` parity.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import inspect
import itertools
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from bayessurfel.fragment_consistency import ConsistencyConfig, audit_fragment_consistency
from bayessurfel.fragment_verify import CalibratedView, verify_fragments


def _tr(vec: Any) -> np.ndarray:
    M = np.eye(4, dtype=np.float64)
    M[:3, 3] = np.asarray(vec, dtype=np.float64)
    return M


def _ang_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), float(a @ b))))


def _banner(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (22, 22, 22), -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 245, 245), 1, cv2.LINE_AA)
    return out


def _render_qa(rep: dict[str, Any], out_path: Path) -> None:
    pw, ph = 600, 410
    # Panel 1: 24 W123 scenario matrix
    p1 = np.full((ph, pw, 3), 248, dtype=np.uint8)
    cols = {
        "geometry_transfer_supported": (20, 140, 20),
        "credible_identity_needs_view": (160, 100, 10),
        "contradictory_views": (25, 25, 190),
        "insufficient_views": (110, 110, 110),
        "rejected_identity": (90, 30, 130),
    }
    y = 44
    for row in rep["w123_scenarios"]:
        c = cols.get(row["evidence_tier"], (30, 30, 30))
        tip_s = "-" if row["tip_mm"] is None else f"{row['tip_mm']:+.2f}"
        txt = f"{row['name']:23s} id={row['identity_status'][:11]:11s} {row['evidence_tier'][:17]:17s} {row['c_i_o_b']:7s} t={tip_s}"
        cv2.putText(p1, txt[:78], (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.31, c, 1, cv2.LINE_AA)
        y += 14
    cv2.putText(p1, "blue=cred_needs_view | red=contradictory | grey=insuff | grn=xfer_ok", (8, ph - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (40, 40, 40), 1)
    p1 = _banner(p1, "1. W123/W124 24 scenarios (pair f1+f2)")

    # Panel 2: Per-view metrics valid vs swapped M0/M1 (f1+f2)
    p2 = np.full((ph, pw, 3), 248, dtype=np.uint8)
    bars = rep["key_view_metrics"]
    m_keys = [("ff0", 0.70, (200, 120, 20)), ("ff1", 0.70, (30, 30, 210)),
              ("self_occ_frac", 0.25, (160, 40, 160)), ("abs_hmed_mm", 4.0, (20, 150, 40)),
              ("abs_rev_hmed_mm", 4.0, (20, 150, 190))]
    for bi, b in enumerate(bars):
        gx = 28 + bi * 114
        for mi, (mk, scale, col) in enumerate(m_keys):
            v = b.get(mk) or 0.0
            h_px = int(min(v / scale, 1.0) * (ph - 120))
            bx = gx + mi * 18
            cv2.rectangle(p2, (bx, ph - 52 - h_px), (bx + 15, ph - 52), col, -1)
        cv2.putText(p2, b["label"], (gx + 2, ph - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (20, 20, 20), 1)
    cv2.putText(p2, "blu=ff0(/0.7) red=ff1(/0.7) purp=socc(/0.25) grn=|hm|(/4mm) yel=|rhm|(/4mm)", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (30, 30, 30), 1)
    p2 = _banner(p2, "2. Per-view anchor signals: valid vs wrong-M (f1+f2)")

    # Panel 3: Axial tip shift linearity (-10..+10 mm)
    p3 = np.full((ph, pw, 3), 248, dtype=np.uint8)
    cv2.rectangle(p3, (64, 48), (pw - 30, ph - 48), (150, 150, 150), 1)
    def axx(v: float) -> int: return int(64 + (v + 12.0) / 24.0 * (pw - 94))
    def axy(v: float) -> int: return int(ph - 48 - (v + 12.0) / 24.0 * (ph - 96))
    cv2.line(p3, (axx(-12), axy(-12)), (axx(12), axy(12)), (185, 185, 185), 1)
    cv2.line(p3, (64, axy(5.0)), (pw - 30, axy(5.0)), (180, 140, 210), 1)
    cv2.line(p3, (64, axy(-5.0)), (pw - 30, axy(-5.0)), (180, 140, 210), 1)
    pts_p = []
    for row in rep["axial_sweep"]:
        if row["meas_shift_mm"] is not None:
            pt = (axx(row["injected_mm"]), axy(row["meas_shift_mm"]))
            pts_p.append(pt)
            cv2.circle(p3, pt, 5, (25, 25, 190) if row["tier"] == "contradictory_views" else (20, 150, 20), -1)
        elif row["tier"] == "contradictory_views":
            cv2.drawMarker(p3, (axx(row["injected_mm"]), axy(row["injected_mm"])), (25, 25, 190), cv2.MARKER_TILTED_CROSS, 11, 2)
    for a, b in zip(pts_p[:-1], pts_p[1:]):
        cv2.line(p3, a, b, (30, 90, 200), 2)
    cv2.putText(p3, "dot=measured tip | X=rejected by fwd/rev free-space", (70, 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (40, 40, 40), 1)
    for tick in (-10, -5, 0, 5, 10):
        cv2.putText(p3, f"{tick:+d}" if tick else "0", (axx(tick) - 10, ph - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (60, 60, 60), 1)
        cv2.putText(p3, f"{tick:+d}" if tick else "0", (24, axy(tick) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (60, 60, 60), 1)
    cv2.putText(p3, "injected du (mm) vs measured free-end shift | purp=+/-5mm gate", (80, ph - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (30, 30, 30), 1)
    p3 = _banner(p3, "3. Bidirectional axial tip-shift detection (f1+f2, w356)")

    # Panel 4: Backward compat, invariance & parity summary
    p4 = np.full((ph, pw, 3), 248, dtype=np.uint8)
    inv = rep["invariance"]
    bc = rep["backward_compat"]
    lines = [
        f"Schema: {rep['schema_version']}",
        f"verify_fragments sig unchanged: {bc['signature_unchanged']}",
        f"verify_fragments to_dict identical: {bc['result_identical']}",
        f"Reuse verify_result identical: {bc['reuse_identical']}",
        f"Repro w279/w356 ff: {bc['repro_w279_ff']} / {bc['repro_w356_ff']}",
        f"Camera permutations (24/24): passed={inv['perm_passed']}/{inv['perm_total']}",
        f"SE(3) random rigid (12/12): passed={inv['se3_passed']}/{inv['se3_total']}",
        f"  max cyl_arc_deg diff: {inv['se3_max_arc_diff_deg']} deg",
        f"  max tip_shift diff:   {inv['se3_max_tip_diff_mm']} mm",
        f"  max axis angle err:   {inv['se3_max_axis_err_deg']} deg",
        f"Relaxed bilateral surv_279_356 xfer: {rep['relaxed_checks']['surv_xfer']}",
        f"Relaxed bilateral du+10 xfer:        {rep['relaxed_checks']['du_p10_xfer']} (tip={rep['relaxed_checks']['du_p10_tip_mm']}mm)",
        f"Cross-trajectory rejected: {rep['cross_trajectory_rejected']}",
        f"Binding: dup4={rep['binding_checks']['dup_w279_unique']}/4 c1mm={rep['binding_checks']['cur_1mm_tier'][:6]} inf={rep['binding_checks']['inferred_foreign_trajectory_rejected']} stale={rep['binding_checks']['stale_verify_result_recomputed']}",
        f"fragments.npz sha: {rep['inputs']['fragments_sha256'][:16]}...",
    ]
    y = 50
    for ln in lines:
        cv2.putText(p4, ln, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (25, 25, 25), 1, cv2.LINE_AA)
        y += 22
    p4 = _banner(p4, "4. Compatibility, permutation & SE(3) invariance")

    grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def main() -> None:
    if os.environ.get("SWM_EXECUTION_TARGET") != "sim_only":
        raise RuntimeError("requires SWM_EXECUTION_TARGET=sim_only")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fragments-npz", type=Path, default=Path("data/fragments.npz"))
    ap.add_argument("--w123-dir", type=Path, default=Path("data/d06_contents"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    z = np.load(args.fragments_npz, allow_pickle=False)
    frags = dict(f0=z["cloud0"].copy(), f1=z["cloud1"].copy(), f2=z["cloud2"].copy())
    tid = str(z["trial"])
    cw = CalibratedView("w486", z["depth2"], z["K2"], z["T2"], None, (0.07, 0.50), tid)
    cp = CalibratedView("p486", z["depth_primary2"], z["K_primary2"], z["T_primary2"], None, (0.10, 3.0), tid)
    r279_g = CalibratedView("w279", z["depth0"], z["K0"], z["T0"], z["M0"], (0.07, 0.50), tid)
    r356_g = CalibratedView("w356", z["depth1"], z["K1"], z["T1"], z["M1"], (0.07, 0.50), tid)
    r279_m1 = CalibratedView("w279", z["depth0"], z["K0"], z["T0"], z["M1"], (0.07, 0.50), tid)
    r356_m0 = CalibratedView("w356", z["depth1"], z["K1"], z["T1"], z["M0"], (0.07, 0.50), tid)
    p279 = CalibratedView("p279", z["depth_primary0"], z["K_primary0"], z["T_primary0"], z["M0"], (0.10, 3.0), tid)

    tr = json.loads((args.w123_dir / "trial.json").read_text())
    edges = {int(d["tick"]): float(d["observed_edge_m"]) for d in tr["trial"]["diagnostics"]
             if d.get("event") == "SURVEY_FRAME" and d.get("observed_edge_m") is not None}
    q486 = edges[486]
    def _load_w(tk: int, ref_tk: int | None = None) -> CalibratedView:
        s = np.load(args.w123_dir / "slide" / f"{tk:06d}.npz", allow_pickle=False)
        dq = edges[tk if ref_tk is None else ref_tk] - q486
        return CalibratedView(f"w{tk}", s["depth"].copy(), s["K"].copy(), s["T"].copy(), _tr([dq, 0, 0]), (0.07, 0.50), tid)

    r279_s, r356_s = _load_w(279), _load_w(356)
    r39, r200, r254, r449 = _load_w(39), _load_w(200), _load_w(254, 279), _load_w(449)

    u12 = np.array([0.394, 0.9188, 0.0234], dtype=np.float64)
    u12 /= np.linalg.norm(u12)
    fr_p10 = dict(f0=frags["f0"], f1=frags["f1"] + 0.010 * u12, f2=frags["f2"] + 0.010 * u12)
    fr_m10 = dict(f0=frags["f0"], f1=frags["f1"] - 0.010 * u12, f2=frags["f2"] - 0.010 * u12)
    dq356 = edges[356] - q486

    # Backward compatibility
    sig_ok = list(inspect.signature(verify_fragments).parameters) == [
        "fragments", "current_views", "reference_views", "config", "occluder_clouds", "trajectory_id", "up_axis_w",
    ]
    vr_base = verify_fragments(frags, [cw, cp], [r279_g, r356_g], trajectory_id=tid)
    res_base = audit_fragment_consistency(frags, [cw, cp], [r279_g, r356_g], trajectory_id=tid)
    res_reuse = audit_fragment_consistency(frags, [cw, cp], [r279_g, r356_g], verify_result=vr_base, trajectory_id=tid)
    bp12_vr = next(p for p in vr_base.pairs if p.pair == ("f1", "f2"))
    bc = dict(
        signature_unchanged=sig_ok,
        result_identical=(res_base.verify_result.to_dict() == vr_base.to_dict()),
        reuse_identical=(res_base.to_dict() == res_reuse.to_dict()),
        repro_w279_ff=bp12_vr.bridge_evidence["per_view"]["w279"]["anchor_free_frac"],
        repro_w356_ff=bp12_vr.bridge_evidence["per_view"]["w356"]["anchor_free_frac"],
    )

    def _r356_shift(vec: Any) -> CalibratedView:
        return CalibratedView("w356", z["depth1"], z["K1"], z["T1"], _tr(np.array([dq356, 0.0, 0.0]) + vec), (0.07, 0.50), tid)

    specs = [
        ("given_279_356", frags, [cw, cp], [r279_g, r356_g]),
        ("surv_279_356", frags, [cw, cp], [r279_s, r356_s]),
        ("surv_279_356_254", frags, [cw, cp], [r279_s, r356_s, r254]),
        ("given_279+w39occ", frags, [cw, cp], [r279_g, r39]),
        ("given_279+w200occ", frags, [cw, cp], [r279_g, r200]),
        ("given_279+p279occ", frags, [cw, cp], [r279_g, p279]),
        ("given_279_356+w39+w449", frags, [cw, cp], [r279_g, r356_g, r39, r449]),
        ("only_279", frags, [cw, cp], [r279_g]),
        ("only_356", frags, [cw, cp], [r356_g]),
        ("swapped_M0_M1", frags, [cw, cp], [r279_m1, r356_m0]),
        ("w279_wrong_M1", frags, [cw, cp], [r279_m1]),
        ("w356_wrong_M0", frags, [cw, cp], [r356_m0]),
        ("valid_279+bad_356_M0", frags, [cw, cp], [r279_g, r356_m0]),
        ("valid_356+bad_279_M1", frags, [cw, cp], [r356_g, r279_m1]),
        ("f12_du+10_pts_only", fr_p10, [cw, cp], [r356_s]),
        ("f12_du-10_pts_only", fr_m10, [cw, cp], [r356_s]),
        ("f12_du+10_M_shift", frags, [cw, cp], [_r356_shift(-0.010 * u12)]),
        ("f12_du-10_M_shift", frags, [cw, cp], [_r356_shift(+0.010 * u12)]),
        ("w356_dx-3mm", frags, [cw, cp], [_r356_shift([-0.003, 0, 0])]),
        ("w356_dx+3mm", frags, [cw, cp], [_r356_shift([+0.003, 0, 0])]),
        ("only_w39_occ", frags, [cw, cp], [r39]),
        ("only_w449_oob", frags, [cw, cp], [r449]),
        ("no_ref", frags, [cw, cp], []),
        ("only_p486_cur", frags, [cp], [r279_g, r356_g]),
    ]
    rows = []
    full_map = {}
    for name, fr, cv, rv in specs:
        res = audit_fragment_consistency(fr, cv, rv, trajectory_id=tid)
        p12 = next(p for p in res.pairs if p.pair == ("f1", "f2"))
        full_map[name] = p12
        tip_mm = None if (p12.axial is None or p12.axial.max_abs_tip_shift_m is None) else round(p12.axial.max_abs_tip_shift_m * 1000.0, 3)
        rows.append(dict(
            name=name, identity_status=p12.identity_status, identity_credible=p12.identity_credible,
            allow_geometry_transfer=p12.allow_geometry_transfer, evidence_tier=p12.evidence_tier,
            needs_additional_view=p12.needs_additional_view, ref_consistency=p12.ref_consistency,
            c_i_o_b=f"{p12.n_ref_consistent}/{p12.n_ref_inconsistent}/{p12.n_ref_occluded}/{p12.n_ref_oob}",
            axial_status=None if p12.axial is None else p12.axial.axial_status,
            cyl_arc_deg=None if p12.axial is None else p12.axial.cyl_arc_deg,
            tip_mm=tip_mm, block_reasons=list(p12.block_reasons), info_flags=list(p12.info_flags),
        ))

    def _vm(sc: str, vid: str, lbl: str) -> dict[str, Any]:
        m = next(x for x in full_map[sc].per_view if x.view_id == vid)
        return dict(label=lbl, status=m.status, ff0=m.free_frac, ff1=m.free_frac_1px,
                    self_occ_frac=m.self_occ_frac, occ=m.occ,
                    abs_hmed_mm=None if m.hit_res_med_m is None else round(abs(m.hit_res_med_m) * 1000.0, 3),
                    abs_rev_hmed_mm=None if m.rev_hit_res_med_m is None else round(abs(m.rev_hit_res_med_m) * 1000.0, 3),
                    reasons=list(m.reasons))

    key_vm = [
        _vm("given_279_356", "w279", "w279 M0"),
        _vm("given_279_356", "w356", "w356 M1"),
        _vm("surv_279_356", "w356", "w356 surv"),
        _vm("swapped_M0_M1", "w279", "w279 BAD+"),
        _vm("swapped_M0_M1", "w356", "w356 BAD-"),
    ]

    # Axial tip-shift linearity sweep
    ax_sweep = []
    for du_mm in (-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0):
        sh = (du_mm / 1000.0) * u12
        frs = dict(f0=frags["f0"], f1=frags["f1"] + sh, f2=frags["f2"] + sh)
        p12 = next(p for p in audit_fragment_consistency(frs, [cw, cp], [r356_s], trajectory_id=tid).pairs if p.pair == ("f1", "f2"))
        meas = None
        if p12.axial is not None:
            sgn = 1.0 if float(np.asarray(p12.axial.axis_w) @ u12) >= 0.0 else -1.0
            raw = p12.axial.minus_u_ref_shift_m if sgn > 0 else p12.axial.plus_u_ref_shift_m
            if raw is not None:
                meas = round(float(sgn * raw) * 1000.0, 3)
        ax_sweep.append(dict(injected_mm=du_mm, meas_shift_mm=meas, tier=p12.evidence_tier))

    # Relaxed bilateral checks
    rcfg = ConsistencyConfig(require_bilateral_axial_for_transfer=False)
    ps_rel = next(p for p in audit_fragment_consistency(frags, [cw, cp], [r279_s, r356_s], trajectory_id=tid, consistency_config=rcfg).pairs if p.pair == ("f1", "f2"))
    pp_rel = next(p for p in audit_fragment_consistency(fr_p10, [cw, cp], [r279_s, r356_s], trajectory_id=tid, consistency_config=rcfg).pairs if p.pair == ("f1", "f2"))
    relaxed = dict(surv_xfer=ps_rel.allow_geometry_transfer, surv_tier=ps_rel.evidence_tier,
                   du_p10_xfer=pp_rel.allow_geometry_transfer, du_p10_tier=pp_rel.evidence_tier,
                   du_p10_tip_mm=round(pp_rel.axial.max_abs_tip_shift_m * 1000.0, 3))

    # Permutations (2 * 6 = 12) + 12 more on 4-ref = 24
    ref4 = [r279_g, r356_g, r39, r449]
    base4 = audit_fragment_consistency(frags, [cw, cp], ref4, trajectory_id=tid).to_dict()
    perm_ok = perm_tot = 0
    for rp in itertools.permutations(ref4):
        cvp = [cw, cp] if perm_tot % 2 == 0 else [cp, cw]
        if audit_fragment_consistency(frags, cvp, list(rp), trajectory_id=tid).to_dict() == base4:
            perm_ok += 1
        perm_tot += 1

    # 12 random SE(3)
    rng = np.random.default_rng(2026)
    bp12 = next(p for p in res_base.to_dict()["pairs"] if p["pair"] == ("f1", "f2"))
    se3_ok = 0
    max_arc = max_tip = max_ax = 0.0
    for _ in range(12):
        R = Rotation.random(random_state=rng).as_matrix()
        t = rng.uniform(-3.0, 3.0, size=3)
        Tse = np.eye(4); Tse[:3, :3] = R; Tse[:3, 3] = t
        Tinv = np.linalg.inv(Tse)
        fr_t = {k: v @ R.T + t for k, v in frags.items()}
        cv_t = [CalibratedView(v.view_id, v.depth_m, v.K, Tse @ v.T_world_cam, Tse @ v.T_cur_from_view @ Tinv, v.depth_range, v.trajectory_id) for v in (cw, cp)]
        rv_t = [CalibratedView(v.view_id, v.depth_m, v.K, Tse @ v.T_world_cam, Tse @ v.T_cur_from_view @ Tinv, v.depth_range, v.trajectory_id) for v in (r279_g, r356_g)]
        tp = next(p for p in audit_fragment_consistency(fr_t, cv_t, rv_t, trajectory_id=tid).to_dict()["pairs"] if p["pair"] == ("f1", "f2"))
        da = abs(tp["axial"]["cyl_arc_deg"] - bp12["axial"]["cyl_arc_deg"])
        dt = abs(tp["axial"]["max_abs_tip_shift_m"] - bp12["axial"]["max_abs_tip_shift_m"]) * 1000.0
        ua_b = np.asarray(bp12["axial"]["unconstrained_axes_w"], dtype=np.float64) @ R.T
        ua_t = np.asarray(tp["axial"]["unconstrained_axes_w"], dtype=np.float64)
        ae = max(min(_ang_deg(vt, vb) for vb in ua_b) for vt in ua_t)
        max_arc, max_tip, max_ax = max(max_arc, da), max(max_tip, dt), max(max_ax, ae)
        if tp["evidence_tier"] == bp12["evidence_tier"] and tp["ref_consistency"] == bp12["ref_consistency"] and da < 0.05 and dt < 0.02 and ae < 0.01:
            se3_ok += 1

    ct_rej = False
    try:
        audit_fragment_consistency(frags, [cw, cp], [CalibratedView("x", z["depth0"], z["K0"], z["T0"], z["M0"], (0.07, 0.50), "W121")], trajectory_id=tid)
    except ValueError:
        ct_rej = True

    from dataclasses import replace as _replace
    r279_dup = CalibratedView("w279_copy", r279_g.depth_m, r279_g.K, r279_g.T_world_cam, r279_g.T_cur_from_view, r279_g.depth_range, tid)
    r279_rng = CalibratedView("w279_rng", r279_g.depth_m, r279_g.K, r279_g.T_world_cam, r279_g.T_cur_from_view, (0.07, 0.35), tid)
    r279_kf32 = CalibratedView("w279_kf32", r279_g.depth_m, r279_g.K.astype(np.float32).astype(np.float64), r279_g.T_world_cam, r279_g.T_cur_from_view, r279_g.depth_range, tid)
    cw_1mm = CalibratedView("w486_1mm", cw.depth_m, cw.K, cw.T_world_cam, _tr([0.001, 0, 0]), cw.depth_range, tid)
    pdup = next(p for p in audit_fragment_consistency(frags, [cw, cp], [r279_g, r279_dup, r279_rng, r279_kf32], trajectory_id=tid).pairs if p.pair == ("f1", "f2"))
    pc1 = next(p for p in audit_fragment_consistency(frags, [cw, cp], [r279_g, cw_1mm], trajectory_id=tid).pairs if p.pair == ("f1", "f2"))
    inf_rej = False
    try:
        audit_fragment_consistency(frags, [cw, cp], [r279_g, r356_g], verify_result=_replace(vr_base, trajectory_id="unrelated"))
    except ValueError:
        inf_rej = True
    stale_res = audit_fragment_consistency(frags, [cw, cp], [r279_m1, r356_m0], verify_result=vr_base, trajectory_id=tid)

    rep = dict(
        schema_version="pose_fragment_consistency_eval_v2",
        inputs=dict(fragments_npz=str(args.fragments_npz),
                    fragments_sha256=sha256(args.fragments_npz.read_bytes()).hexdigest(),
                    w123_trial_sha256=sha256((args.w123_dir / "trial.json").read_bytes()).hexdigest()),
        backward_compat=bc, w123_scenarios=rows, key_view_metrics=key_vm,
        axial_sweep=ax_sweep, relaxed_checks=relaxed,
        binding_checks=dict(
            dup_w279_4variants_unique=pdup.n_ref_unique, dup_w279_4variants_duplicates=pdup.n_ref_duplicates,
            dup_w279_unique=pdup.n_ref_unique, dup_w279_duplicates=pdup.n_ref_duplicates,
            dup_w279_consistent=pdup.n_ref_consistent, dup_w279_rc=pdup.ref_consistency,
            cur_1mm_unique=pc1.n_ref_unique, cur_1mm_duplicates=pc1.n_ref_duplicates, cur_1mm_tier=pc1.evidence_tier,
            inferred_foreign_trajectory_rejected=inf_rej,
            stale_verify_result_recomputed=stale_res.verify_result_recomputed,
            stale_swapped_tier=next(p for p in stale_res.pairs if p.pair == ("f1", "f2")).evidence_tier,
        ),
        invariance=dict(perm_passed=perm_ok, perm_total=perm_tot, se3_passed=se3_ok, se3_total=12,
                        se3_max_arc_diff_deg=round(max_arc, 5), se3_max_tip_diff_mm=round(max_tip, 5),
                        se3_max_axis_err_deg=round(max_ax, 5)),
        cross_trajectory_rejected=ct_rej,
    )
    (args.out / "fragment_consistency_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, allow_nan=False))
    _render_qa(rep, args.out / "fragment_consistency_qa.jpg")
    print("DONE:", args.out / "fragment_consistency_report.json", flush=True)


if __name__ == "__main__":
    main()
