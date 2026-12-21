"""Official evaluation runner for `bayessurfel.fragment_verify` (pose-v0.1.2).

Runs isolated synthetic/invariance tests, standalone W121 (never concatenated
with W120/W123), standalone W123 convex-hull vertex smoke check, and renders a
compact 2x2 QA sheet. Strictly `SWM_EXECUTION_TARGET=sim_only`.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bayessurfel.fragment_verify import CalibratedView, VerifyConfig, verify_fragments
import test_fragment_verify as tfv


def _trans(vec: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = vec
    return T


def _load_w121_inputs(wdir: Path) -> tuple[dict[str, np.ndarray], np.ndarray, list[CalibratedView], dict[int, CalibratedView], dict[str, Any]]:
    import d06_w121_id_analyze as ana
    tr = json.loads((wdir / "trial.json").read_text())
    cov = json.loads((wdir / "coverage.json").read_text())
    so = np.load(wdir / "work/slide_observation.npz", allow_pickle=False)
    pts, rgb = so["xyz"].copy(), so["rgb"].copy()
    orig, axis, q486 = so["origin"].copy(), so["axis"].copy(), float(so["q"])
    side = np.cross([0.0, 0.0, 1.0], axis)
    diags = tr["trial"]["diagnostics"]
    zf = next(float(d["floor"]) for d in diags if d.get("event") == "SLIDE_SUPPORT")
    lab = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    bg = np.median(lab[pts[:, 2] <= zf + 0.006], 0)
    pay = (pts[:, 2] >= zf + 0.0075) | ((np.linalg.norm(lab - bg[None, :], axis=1) >= 14.5) & (pts[:, 2] >= zf + 0.0035))
    pp = pts[pay]
    lbl, _ = ana.euclid_cc_open(pp, 0.004, 20, 10000)
    c0, c1, c2 = pp[lbl == 0], pp[lbl == 1], pp[lbl == 2]
    t_all = (pts - orig) @ side
    hw = float(max(abs(t_all.min()), abs(t_all.max())) + 0.022)
    wm, _ = ana.detect_vertical_walls(pp, orig, axis, side, zf, hw, margin_m=0.0035, q_vis=q486)
    wall = c0[wm[lbl == 0]]
    bar_raw = c0[~wm[lbl == 0]]
    bl, _ = ana.euclid_cc_open(bar_raw, 0.004, 20, 10000)
    bar = bar_raw[bl == 0]
    frags = dict(green_pen=c1, lower_barrel=bar, red_cap=c2)

    edges = {int(lb["tick"]): float(lb["observed_edge_m"]) for lb in cov["labels"] if lb.get("observed_edge_m") is not None}
    # Visual primary-edge estimates for non-labeled pull frames (from RUN-03d956a2 zero-GT leading_edge)
    with np.load(wdir / "slide/000486.npz", allow_pickle=False) as z486:
        cur = [
            CalibratedView("w486", z486["depth"], z486["K"], z486["T"], depth_range=(0.07, 0.50), trajectory_id="W121"),
            CalibratedView("p486", z486["depth_primary"], z486["K_primary"], z486["T_primary"], depth_range=(0.10, 3.0), trajectory_id="W121"),
        ]
    refs: dict[int, CalibratedView] = {}
    for tk in (39, 200, 279, 356, 449):
        with np.load(wdir / f"slide/{tk:06d}.npz", allow_pickle=False) as zt:
            qt = edges.get(tk, q486)
            refs[tk] = CalibratedView(
                f"w{tk}", zt["depth"], zt["K"], zt["T"],
                T_cur_from_view=_trans((q486 - qt) * axis),
                depth_range=(0.07, 0.50), trajectory_id="W121",
            )
    # Also load pull frame w254 using nearest release edge t=279 (143.81 mm) vs t=254 primary check
    with np.load(wdir / "slide/000254.npz", allow_pickle=False) as z254:
        refs[254] = CalibratedView(
            "w254", z254["depth"], z254["K"], z254["T"],
            T_cur_from_view=_trans((q486 - edges[279]) * axis),
            depth_range=(0.07, 0.50), trajectory_id="W121",
        )
    meta = dict(
        trial_sha256=sha256((wdir / "trial.json").read_bytes()).hexdigest(),
        counts={k: len(v) for k, v in frags.items()}, wall_pts=len(wall),
        axis=axis.tolist(), q486=q486, edges=edges,
    )
    return frags, wall, cur, refs, meta


def eval_w121(wdir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    frags, wall, cur, refs, meta = _load_w121_inputs(wdir)
    occ = {"drawer_wall": wall}
    r_full = verify_fragments(frags, cur, [refs[254], refs[279], refs[356], refs[449]],
                              occluder_clouds=occ, trajectory_id="W121")
    r_miss = verify_fragments(frags, cur, (), occluder_clouds=occ, trajectory_id="W121")
    r_occ = verify_fragments(frags, cur, (), occluder_clouds=occ, trajectory_id="W121",
                             config=VerifyConfig(require_bridge=False))
    r_w39 = verify_fragments(frags, cur, [refs[39]], occluder_clouds=occ, trajectory_id="W121")
    r_w449 = verify_fragments(frags, cur, [refs[449]], occluder_clouds=occ, trajectory_id="W121")

    v356 = refs[356]
    v356_sh = CalibratedView("w356_sh20", v356.depth_m, v356.K, v356.T_world_cam,
                             T_cur_from_view=_trans(np.array([0.020, 0.0, 0.0])) @ v356.T_cur_from_view,
                             depth_range=v356.depth_range, trajectory_id="W121")
    T_r = np.eye(4); T_r[:3, :3] = Rotation.from_euler("z", 15.0, degrees=True).as_matrix()
    ctr_bar = frags["lower_barrel"].mean(0)
    T_piv = _trans(ctr_bar) @ T_r @ _trans(-ctr_bar)
    v356_rot = CalibratedView("w356_rot15", v356.depth_m, v356.K, v356.T_world_cam,
                              T_cur_from_view=T_piv @ v356.T_cur_from_view,
                              depth_range=v356.depth_range, trajectory_id="W121")
    r_sh = verify_fragments(frags, cur, [v356_sh], occluder_clouds=occ, trajectory_id="W121")
    r_rot = verify_fragments(frags, cur, [v356_rot], occluder_clouds=occ, trajectory_id="W121")

    # 0.07 vs 0.08 on w254-only ref
    v254 = refs[254]
    v254_08 = CalibratedView("w254_08", v254.depth_m, v254.K, v254.T_world_cam,
                             T_cur_from_view=v254.T_cur_from_view, depth_range=(0.08, 0.50), trajectory_id="W121")
    r_254_07 = verify_fragments(frags, cur, [v254], trajectory_id="W121")
    r_254_08 = verify_fragments(frags, cur, [v254_08], trajectory_id="W121")

    # SE(3) + permutation invariance on real W121 data (3 rotations + 3 shuffles)
    rng = np.random.default_rng(7)
    base_d = r_full.to_dict()
    for _ in range(3):
        ks = list(frags.keys()); rng.shuffle(ks)
        sf = {k: frags[k][rng.permutation(len(frags[k]))] for k in ks}
        gd = verify_fragments(sf, list(reversed(cur)), [refs[449], refs[356], refs[279], refs[254]],
                              occluder_clouds=occ, trajectory_id="W121").to_dict()
        assert gd["accepted_matches"] == base_d["accepted_matches"]
        assert gd["rejected_pairs"] == base_d["rejected_pairs"]
    max_se3_err = 0.0
    for _ in range(3):
        R = Rotation.random(random_state=int(rng.integers(1, 99999))).as_matrix()
        t = rng.uniform(-3.0, 3.0, 3)
        Trt = np.eye(4); Trt[:3, :3] = R; Trt[:3, 3] = t
        Ti = np.linalg.inv(Trt)
        rf_p = {k: v @ R.T + t for k, v in frags.items()}
        rc = [CalibratedView(v.view_id, v.depth_m, v.K, Trt @ v.T_world_cam, depth_range=v.depth_range, trajectory_id="W121") for v in cur]
        rr = [CalibratedView(v.view_id, v.depth_m, v.K, Trt @ v.T_world_cam, T_cur_from_view=Trt @ v.T_cur_from_view @ Ti, depth_range=v.depth_range, trajectory_id="W121") for v in (refs[279], refs[356])]
        gr = verify_fragments(rf_p, rc, rr, trajectory_id="W121")
        assert gr.accepted_matches == r_full.accepted_matches
        max_se3_err = max(max_se3_err, abs(gr.crossings[0].sep_3d_m - r_full.crossings[0].sep_3d_m))

    p_pair = lambda r: next(p for p in r.pairs if p.pair == ("lower_barrel", "red_cap"))
    assert r_full.accepted_matches == (("lower_barrel", "red_cap"),)
    assert r_miss.accepted_matches == () and p_pair(r_miss).occlusion_consistent
    assert r_occ.accepted_matches == (("lower_barrel", "red_cap"),)
    assert r_w39.accepted_matches == () and r_w449.accepted_matches == ()
    assert r_sh.accepted_matches == () and r_rot.accepted_matches == ()
    out = dict(
        meta=meta,
        full_accepted=list(r_full.accepted_matches),
        full_pair=p_pair(r_full).status,
        full_bridge_views={k: {kk: vv for kk, vv in v.items() if kk in ("view_status", "gap_hit_frac", "d3_to_a_m", "d3_to_b_m", "single_cc_bridge", "bridged")} for k, v in p_pair(r_full).bridge_evidence["per_view"].items()},
        full_crossing=r_full.to_dict()["crossings"],
        full_groups=[{k: g[k] for k in ("group_id", "status", "span_m", "visible_intervals_m", "occluded_gap_intervals_m", "safe_intervals_m", "flags")} for g in r_full.to_dict()["groups"]],
        missing_ref=dict(status=p_pair(r_miss).status, occ_consistent=p_pair(r_miss).occlusion_consistent, free_refuted=p_pair(r_miss).free_space_refuted),
        occ_only_accepted=list(r_occ.accepted_matches),
        wrong_w39=p_pair(r_w39).status,
        oob_w449=p_pair(r_w449).status,
        shifted_w356_20mm=p_pair(r_sh).status,
        rotated_w356_15deg=p_pair(r_rot).status,
        w254_07=p_pair(r_254_07).status,
        w254_08=p_pair(r_254_08).status,
        real_perm_invariance_3x=True,
        real_se3_max_sep_err_m=round(max_se3_err, 8),
    )
    return out, frags


def eval_w123_standalone(wdir: Path) -> dict[str, Any]:
    """Standalone W123 smoke test using sparse convex-hull vertices (never mixed with W121)."""
    sc_p = wdir / "slide_contacts.npz"
    if not sc_p.exists():
        return dict(available=False)
    sc = np.load(sc_p, allow_pickle=False)
    ids = [str(x) for x in sc["payload_ids"]]
    lens = [int(x) for x in sc["payload_lengths"]]
    verts = sc["payload_vertices"]
    frags: dict[str, np.ndarray] = {}
    off = 0
    for pid, ln in zip(ids, lens):
        frags[pid] = verts[off:off + ln].copy()
        off += ln
    axis, q486 = sc["axis"].copy(), float(sc["q"])
    cov_p = wdir / "coverage.json"
    edges: dict[int, float] = {}
    if cov_p.exists():
        for lb in json.loads(cov_p.read_text()).get("labels", []):
            if lb.get("observed_edge_m") is not None:
                edges[int(lb["tick"])] = float(lb["observed_edge_m"])
    else:
        tr = json.loads((wdir / "trial.json").read_text())
        for d in tr.get("trial", {}).get("diagnostics", []):
            if d.get("event") == "SURVEY_FRAME" and d.get("observed_edge_m") is not None:
                edges[int(d["tick"])] = float(d["observed_edge_m"])
    with np.load(wdir / "slide/000486.npz", allow_pickle=False) as z486:
        cur = [
            CalibratedView("w486", z486["depth"], z486["K"], z486["T"], depth_range=(0.07, 0.50), trajectory_id="W123"),
            CalibratedView("p486", z486["depth_primary"], z486["K_primary"], z486["T_primary"], depth_range=(0.10, 3.0), trajectory_id="W123"),
        ]
    refs = []
    for tk in (279, 356):
        fp = wdir / f"slide/{tk:06d}.npz"
        if fp.exists() and tk in edges:
            with np.load(fp, allow_pickle=False) as zt:
                refs.append(CalibratedView(f"w{tk}", zt["depth"], zt["K"], zt["T"],
                                           T_cur_from_view=_trans((q486 - edges[tk]) * axis),
                                           depth_range=(0.07, 0.50), trajectory_id="W123"))
    r = verify_fragments(frags, cur, refs, trajectory_id="W123")
    r_occ = verify_fragments(frags, cur, (), trajectory_id="W123", config=VerifyConfig(require_bridge=False))
    # Cross-trajectory rejection check
    try:
        verify_fragments(frags, cur, refs, trajectory_id="W121")
        cross_rej = False
    except ValueError:
        cross_rej = True
    return dict(
        available=True, slide_contacts_sha256=sha256(sc_p.read_bytes()).hexdigest(),
        vertex_counts=dict(zip(ids, lens)), ref_views=[v.view_id for v in refs],
        accepted_matches=list(r.accepted_matches),
        pair_statuses={f"{p.pair[0]}|{p.pair[1]}": dict(status=p.status, occ=p.occlusion_consistent, free=p.free_space_refuted, min_d=p.min_dist_m, ang=p.angle_deg, lat=p.lat_offset_m, r95=p.joint_rad_p95_m) for p in r.pairs},
        occ_only_accepted=list(r_occ.accepted_matches),
        cross_trajectory_rejected=cross_rej,
    )


def _render_qa(frags: dict[str, np.ndarray], w121_res: dict[str, Any], out_path: Path) -> None:
    W, H = 480, 320
    def canvas(title: str) -> np.ndarray:
        img = np.full((H, W, 3), 248, dtype=np.uint8)
        cv2.rectangle(img, (0, 0), (W, 28), (22, 22, 22), -1)
        cv2.putText(img, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
        return img
    p1 = canvas("1. Real W121 (t486 + w254/279/356): unique match")
    def xy_px(p: np.ndarray) -> tuple[int, int]:
        return (int(40 + (p[0] - 0.27) / 0.12 * (W - 80)), int(H - 35 - (p[1] + 0.04) / 0.14 * (H - 75)))
    for k, col in (("green_pen", (30, 170, 30)), ("lower_barrel", (210, 150, 0)), ("red_cap", (30, 30, 220))):
        for q in frags[k]:
            cv2.circle(p1, xy_px(q), 1, col, -1)
    cv2.putText(p1, f"accepted={w121_res['full_accepted']}", (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (10, 110, 10), 1)
    p2 = canvas("2. W121 missing / wrong / shifted / rotated gates")
    rows = [
        f"missing_ref:  {w121_res['missing_ref']['status']} (occ={w121_res['missing_ref']['occ_consistent']})",
        f"occ_only_cfg: {w121_res['occ_only_accepted']}",
        f"wrong_w39:    {w121_res['wrong_w39']}",
        f"oob_w449:     {w121_res['oob_w449']}",
        f"shift_20mm:   {w121_res['shifted_w356_20mm']}",
        f"rot_15deg:    {w121_res['rotated_w356_15deg']}",
        f"w254 07/08:   {w121_res['w254_07']} / {w121_res['w254_08']}",
        f"SE3 err(m):   {w121_res['real_se3_max_sep_err_m']}  perm_3x={w121_res['real_perm_invariance_3x']}",
    ]
    for i, ln in enumerate(rows):
        cv2.putText(p2, ln, (12, 60 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    p3 = canvas("3. Synthetic fork ambiguity (rejected_ambiguous)")
    stem = tfv._rod((-0.06, 0, 0.035), (-0.012, 0, 0.035), seed=41)
    b1 = tfv._rod((0.012, 0.003, 0.035), (0.06, 0.006, 0.035), seed=42)
    b2 = tfv._rod((0.012, -0.003, 0.035), (0.06, -0.006, 0.035), seed=43)
    def spx(q: np.ndarray) -> tuple[int, int]:
        return (int(W / 2 + q[0] * 2600), int(H / 2 - q[1] * 4000))
    for arr, col in ((stem, (40, 40, 210)), (b1, (200, 130, 0)), (b2, (160, 40, 180))):
        for q in arr:
            cv2.circle(p3, spx(q), 2, col, -1)
    cv2.rectangle(p3, spx(np.array([-0.015, 0.015])), spx(np.array([0.015, -0.015])), (120, 120, 120), 2)
    cv2.putText(p3, "both branches share stem end -> BOTH REJECTED", (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 190), 1)
    p4 = canvas("4. Free-space veto (rejected_free_space)")
    fa = tfv._rod((-0.055, 0, 0.035), (-0.012, 0, 0.035), seed=1)
    fb = tfv._rod((0.012, 0, 0.035), (0.055, 0, 0.035), seed=2)
    for arr in (fa, fb):
        for q in arr:
            cv2.circle(p4, spx(q), 2, (40, 120, 220), -1)
    for x in np.linspace(-0.010, 0.010, 9):
        cv2.circle(p4, spx(np.array([x, 0.0])), 4, (0, 200, 240), -1)
    cv2.putText(p4, "yellow: observed empty floor -> VETO (0 merges)", (10, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 120, 180), 1)
    cv2.imwrite(str(out_path), np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])]), [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def main() -> None:
    if os.environ.get("SWM_EXECUTION_TARGET") != "sim_only":
        raise RuntimeError("requires SWM_EXECUTION_TARGET=sim_only")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-root", type=Path, required=True)
    ap.add_argument("--w121-dir", type=Path, default=Path("data/d06_active"))
    ap.add_argument("--w123-dir", type=Path, default=Path("data/d06_contents"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if str(args.pkg_root) not in sys.path:
        sys.path.insert(0, str(args.pkg_root))

    print("[1/4] Running isolated CPU unit & SE(3)/permutation invariance suite...", flush=True)
    unit = tfv.run_all(args.pkg_root)
    assert unit["all_passed"]
    ex = subprocess.run([sys.executable, str(SCRIPT_DIR / "fragment_verify_example.py")],
                        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(args.pkg_root), "CUDA_VISIBLE_DEVICES": ""},
                        capture_output=True, text=True, check=True)
    print("[2/4] Evaluating standalone W121...", flush=True)
    w121, frags = eval_w121(args.w121_dir)
    print("[3/4] Evaluating standalone W123 convex-hull smoke check...", flush=True)
    w123 = eval_w123_standalone(args.w123_dir)
    print("[4/4] Rendering QA sheet & writing report...", flush=True)
    rep = dict(schema_version="fragment_verify_eval_v1", unit_suite=unit,
               example_stdout=ex.stdout.strip().splitlines(), w121=w121, w123_standalone=w123)
    (args.out / "fragment_verify_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    _render_qa(frags, w121, args.out / "fragment_verify_qa.jpg")
    print("DONE:", args.out / "fragment_verify_report.json", flush=True)


if __name__ == "__main__":
    main()
