"""Isolated pure-CPU verification suite for `bayessurfel.fragment_verify`.

Covers zero-circular-import / zero-file-I/O hygiene, strict validation,
open-set K, separated rods, 3-piece chains, endpoint ambiguity, missing/wrong
frames, depth-range gating, SO(3)+SE(3) equivariance, and permutation invariance.
"""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from bayessurfel.fragment_verify import (
    CalibratedView,
    FragmentInput,
    VerifyConfig,
    verify_fragments,
)


def _rod(p0: tuple[float, float, float], p1: tuple[float, float, float],
         n: int = 360, r: float = 0.004, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    d = (b - a) / np.linalg.norm(b - a)
    e1 = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.8 else [1, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    s = rng.uniform(0.0, np.linalg.norm(b - a), size=n)
    th = rng.uniform(0.0, 2.0 * math.pi, size=n)
    return a + s[:, None] * d + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)


def _render_top(K: np.ndarray, T_wc: np.ndarray, H: int, W: int, z_floor: float,
                boxes: list[tuple[float, float, float, float, float]]) -> np.ndarray:
    zc = float(T_wc[2, 3])
    depth = np.full((H, W), zc - z_floor, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    for x0, x1, y0, y1, zt in boxes:
        d = zc - zt
        xw = (xx - K[0, 2]) * d / K[0, 0] + T_wc[0, 3]
        yw = -(yy - K[1, 2]) * d / K[1, 1] + T_wc[1, 3]
        m = (xw >= x0) & (xw <= x1) & (yw >= y0) & (yw <= y1)
        depth[m] = np.minimum(depth[m], d)
    return depth


def _cam(H: int = 160, W: int = 200, z: float = 0.28) -> tuple[np.ndarray, np.ndarray]:
    K = np.array([[280.0, 0.0, W / 2.0], [0.0, 280.0, H / 2.0], [0.0, 0.0, 1.0]])
    T = np.array([[1, 0, 0, 0.0], [0, -1, 0, 0.0], [0, 0, -1, z], [0, 0, 0, 1]], float)
    return K, T


def _trans(dx: float, dy: float = 0.0, dz: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = (dx, dy, dz)
    return T


def _assert_raises(fn: Any) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def _base_scene() -> tuple[dict[str, np.ndarray], list[CalibratedView], list[CalibratedView]]:
    K, T = _cam()
    fa = _rod((-0.055, 0.0, 0.035), (-0.012, 0.0, 0.035), seed=1)
    fb = _rod((0.012, 0.0, 0.035), (0.055, 0.0, 0.035), seed=2)
    ft = _rod((0.0, -0.050, 0.056), (0.0, 0.050, 0.056), seed=3)
    d_occ = _render_top(K, T, 160, 200, 0.015, [
        (-0.056, -0.011, -0.004, 0.004, 0.035),
        (0.011, 0.056, -0.004, 0.004, 0.035),
        (-0.014, 0.014, -0.050, 0.050, 0.056),
    ])
    d_ref = _render_top(K, T, 160, 200, 0.015, [
        (-0.066, 0.046, -0.004, 0.004, 0.035),
    ])
    cur = [CalibratedView("v_cur", d_occ, K, T, depth_range=(0.07, 0.50), trajectory_id="t0")]
    ref = [CalibratedView("v_ref", d_ref, K, T, T_cur_from_view=_trans(0.010),
                          depth_range=(0.07, 0.50), trajectory_id="t0")]
    return {"a": fa, "b": fb, "top": ft}, cur, ref


def check_hygiene(pkg_root: Path) -> dict[str, Any]:
    """Verify zero torch/cv2/disk-I/O imports in AST and fresh CPU subprocess."""
    mods = ["fragment_schema.py", "fragment_gates.py", "fragment_matching.py", "fragment_verify.py"]
    banned_imports = {"torch", "cv2", "pathlib", "io", "os", "json", "pickle"}
    banned_calls = {"open", "load", "save", "savez", "savez_compressed"}
    net_lines: dict[str, int] = {}
    for m in mods:
        p = pkg_root / "bayessurfel" / m
        src = p.read_text()
        net = sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))
        assert net <= 350, (m, net)
        net_lines[m] = net
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert al.name.split(".")[0] not in banned_imports, (m, al.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned_imports, (m, node.module)
            elif isinstance(node, ast.Call):
                fn = node.func.id if isinstance(node.func, ast.Name) else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                assert fn not in banned_calls, (m, fn)
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(pkg_root), "CUDA_VISIBLE_DEVICES": ""}
    code = (
        "import sys; from bayessurfel.fragment_verify import verify_fragments, CalibratedView; "
        "bad = [k for k in sys.modules if k.split('.')[0] in ('torch','cv2',)]; "
        "assert not bad, bad; print('CLEAN')"
    )
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "CLEAN" in r.stdout
    return dict(passed=True, net_lines=net_lines)


def check_validation() -> dict[str, Any]:
    K, T = _cam()
    d = np.full((10, 10), 0.2, dtype=np.float32)
    pts = _rod((0, 0, 0), (0.05, 0, 0), n=50)
    _assert_raises(lambda: CalibratedView("", d, K, T))
    _assert_raises(lambda: CalibratedView("v", np.zeros((10,)), K, T))
    Kb = K.copy(); Kb[0, 0] = -1.0
    _assert_raises(lambda: CalibratedView("v", d, Kb, T))
    Tref = T.copy(); Tref[0, 0] = -1.0  # det = -1 reflection
    _assert_raises(lambda: CalibratedView("v", d, K, Tref))
    Tsh = T.copy(); Tsh[0, 1] = 0.2
    _assert_raises(lambda: CalibratedView("v", d, K, Tsh))
    Tbot = T.copy(); Tbot[3, 0] = 0.1
    _assert_raises(lambda: CalibratedView("v", d, K, Tbot))
    _assert_raises(lambda: CalibratedView("v", d, K, T, depth_range=(0.5, 0.07)))
    _assert_raises(lambda: CalibratedView("v", d, K, T, depth_range=(0.0, 0.5)))
    _assert_raises(lambda: CalibratedView("v", d, K, T, depth_range=(True, 0.5)))  # type: ignore[arg-type]
    pnan = pts.copy(); pnan[0, 0] = np.nan
    _assert_raises(lambda: FragmentInput("a", pnan))
    _assert_raises(lambda: FragmentInput("a", np.zeros((2, 3))))
    _assert_raises(lambda: verify_fragments([FragmentInput("a", pts), FragmentInput("a", pts)], []))
    v1 = CalibratedView("v", d, K, T, trajectory_id="t1")
    v2 = CalibratedView("v2", d, K, T, trajectory_id="t2")
    _assert_raises(lambda: verify_fragments({"a": pts}, [v1], [CalibratedView("v", d, K, T)]))
    _assert_raises(lambda: verify_fragments({"a": pts}, [v1], [v2]))
    _assert_raises(lambda: verify_fragments({"a": pts}, [v1], [], trajectory_id="t2"))
    return dict(passed=True)


def check_scenarios() -> dict[str, Any]:
    K, T = _cam()
    # K=0 and K=1
    r0 = verify_fragments({}, [])
    assert r0.accepted_matches == () and r0.groups == () and r0.pairs == ()
    r1 = verify_fragments({"only": _rod((-0.03, 0, 0.03), (0.03, 0, 0.03))}, [])
    assert len(r1.groups) == 1 and r1.groups[0].status == "singleton_elongated"

    # Base bridged scene
    frags, cur, ref = _base_scene()
    rb = verify_fragments(frags, cur, ref, trajectory_id="t0")
    assert rb.accepted_matches == (("a", "b"),), rb.to_dict()
    assert len(rb.crossings) == 1 and abs(rb.crossings[0].sep_3d_m - 0.021) < 0.002
    assert rb.crossings[0].view_depth_order["v_cur"] == "top"
    assert rb.crossings[0].up_axis_order is None

    # Free-space separated collinear rods
    d_free = _render_top(K, T, 160, 200, 0.015, [
        (-0.056, -0.011, -0.004, 0.004, 0.035),
        (0.011, 0.056, -0.004, 0.004, 0.035),
    ])
    rf = verify_fragments({"a": frags["a"], "b": frags["b"]}, [CalibratedView("vf", d_free, K, T)])
    assert rf.accepted_matches == () and rf.pairs[0].status == "rejected_free_space" and rf.pairs[0].free_space_refuted

    # Parallel side-by-side rods (14 mm apart, overlapping)
    p1 = _rod((-0.04, -0.007, 0.035), (0.04, -0.007, 0.035), seed=10)
    p2 = _rod((-0.04, 0.007, 0.035), (0.04, 0.007, 0.035), seed=11)
    rp = verify_fragments({"p1": p1, "p2": p2}, cur)
    assert rp.accepted_matches == () and rp.pairs[0].status == "rejected_geometry"

    # K=3 separated rods
    s1 = _rod((-0.05, -0.04, 0.03), (0.04, -0.04, 0.03), seed=21)
    s2 = _rod((-0.04, 0.0, 0.03), (0.05, 0.01, 0.03), seed=22)
    s3 = _rod((-0.05, 0.05, 0.03), (0.02, 0.04, 0.03), seed=23)
    d3 = _render_top(K, T, 160, 200, 0.015, [(-0.05, 0.04, -0.044, -0.036, 0.03)])
    r3 = verify_fragments({"s1": s1, "s2": s2, "s3": s3}, [CalibratedView("v3", d3, K, T)])
    assert r3.accepted_matches == () and len(r3.groups) == 3

    # 3-piece collinear chain (no fixed K=2)
    c1 = _rod((-0.075, 0.0, 0.035), (-0.040, 0.0, 0.035), seed=31)
    c2 = _rod((-0.018, 0.0, 0.035), (0.018, 0.0, 0.035), seed=32)
    c3 = _rod((0.040, 0.0, 0.035), (0.075, 0.0, 0.035), seed=33)
    dc = _render_top(K, T, 160, 200, 0.015, [
        (-0.076, -0.039, -0.004, 0.004, 0.035), (-0.019, 0.019, -0.004, 0.004, 0.035),
        (0.039, 0.076, -0.004, 0.004, 0.035),
        (-0.042, -0.016, -0.03, 0.03, 0.058), (0.016, 0.042, -0.03, 0.03, 0.058),
    ])
    dcr = _render_top(K, T, 160, 200, 0.015, [(-0.076, 0.076, -0.004, 0.004, 0.035)])
    rch = verify_fragments({"c1": c1, "c2": c2, "c3": c3}, [CalibratedView("vc", dc, K, T)], [CalibratedView("vcr", dcr, K, T)])
    assert len(rch.groups) == 1 and rch.groups[0].member_ids == ("c1", "c2", "c3")
    assert len(rch.groups[0].visible_intervals_m) == 3 and len(rch.groups[0].occluded_gap_intervals_m) == 2

    # Ambiguity: two competing branches on same endpoint (both require_bridge=False and True)
    stem = _rod((-0.060, 0.0, 0.035), (-0.012, 0.0, 0.035), seed=41)
    br1 = _rod((0.012, 0.003, 0.035), (0.060, 0.006, 0.035), seed=42)
    br2 = _rod((0.012, -0.003, 0.035), (0.060, -0.006, 0.035), seed=43)
    dfk = _render_top(K, T, 160, 200, 0.015, [(-0.016, 0.016, -0.03, 0.03, 0.058)])
    r_amb_occ = verify_fragments({"stem": stem, "br1": br1, "br2": br2},
                                 [CalibratedView("vf", dfk, K, T)],
                                 config=VerifyConfig(require_bridge=False))
    assert r_amb_occ.accepted_matches == ()
    st_map = {p.pair: p.status for p in r_amb_occ.pairs}
    assert st_map[("br1", "stem")] == "rejected_ambiguous" and st_map[("br2", "stem")] == "rejected_ambiguous"
    assert "ambiguous_partner_rejected" in next(g for g in r_amb_occ.groups if g.group_id == "stem").flags

    dfk_br = _render_top(K, T, 160, 200, 0.015, [(-0.061, 0.061, -0.009, 0.009, 0.035)])
    r_amb_br = verify_fragments({"stem": stem, "br1": br1, "br2": br2},
                                [CalibratedView("vf", dfk, K, T)],
                                [CalibratedView("vfb", dfk_br, K, T)])
    assert r_amb_br.accepted_matches == ()
    assert sum(p.status == "rejected_ambiguous" for p in r_amb_br.pairs) == 2

    # Short symmetric blob
    rng = np.random.default_rng(99)
    blob = rng.normal(0.0, 0.003, size=(120, 3)) + np.array([0.0, -0.04, 0.035])
    rbl = verify_fragments({"blob": blob}, [])
    assert rbl.groups[0].status in ("singleton_short_ambiguous", "singleton_other")

    # Missing frames & OOB ref
    r_none = verify_fragments({"a": frags["a"], "b": frags["b"]}, [])
    assert r_none.pairs[0].status == "rejected_unobserved"
    r_miss = verify_fragments(frags, cur, ())
    p_ab = next(p for p in r_miss.pairs if p.pair == ("a", "b"))
    assert p_ab.status == "rejected_no_bridge" and p_ab.occlusion_consistent and not p_ab.free_space_refuted
    r_occ_ok = verify_fragments(frags, cur, (), config=VerifyConfig(require_bridge=False))
    assert r_occ_ok.accepted_matches == (("a", "b"),)
    T_oob = _cam()[1].copy(); T_oob[0, 3] = 0.50
    r_oob = verify_fragments(frags, cur, [CalibratedView("oob", ref[0].depth_m, K, T_oob)])
    assert r_oob.accepted_matches == ()

    # Wrong frames / wrong transform (shifted +18mm, rotated 15deg, empty floor, poisoned ref alongside valid ref)
    v_sh = CalibratedView("v_sh", ref[0].depth_m, K, T, T_cur_from_view=_trans(0.010, 0.018))
    r_sh = verify_fragments(frags, cur, [v_sh])
    assert r_sh.accepted_matches == ()
    assert next(p for p in r_sh.pairs if p.pair == ("a", "b")).status == "rejected_wrong_views"

    T_rot = _trans(0.010)
    T_rot[:3, :3] = Rotation.from_euler("z", 15.0, degrees=True).as_matrix()
    r_rot = verify_fragments(frags, cur, [CalibratedView("v_rot", ref[0].depth_m, K, T, T_cur_from_view=T_rot)])
    assert r_rot.accepted_matches == ()

    d_empty = np.full((160, 200), 0.28 - 0.015, dtype=np.float32)
    v_bad = CalibratedView("v_empty", d_empty, K, T, trajectory_id="t0")
    r_poison = verify_fragments(frags, cur, [ref[0], v_bad], trajectory_id="t0")
    assert r_poison.accepted_matches == (("a", "b"),)  # wrong view rejected, does NOT poison valid bridge!

    # Depth-range gating (0.075 m bridge pixels)
    Kn, Tn = _cam(z=0.110)
    dn_occ = _render_top(Kn, Tn, 160, 200, 0.015, [(-0.014, 0.014, -0.05, 0.05, 0.039)])
    dn_ref = _render_top(Kn, Tn, 160, 200, 0.015, [(-0.056, 0.056, -0.004, 0.004, 0.035)])  # depth = 0.075 m
    r_clip = verify_fragments({"a": frags["a"], "b": frags["b"]},
                              [CalibratedView("cn", dn_occ, Kn, Tn, depth_range=(0.07, 0.50))],
                              [CalibratedView("rn", dn_ref, Kn, Tn, depth_range=(0.08, 0.50))])
    r_pass = verify_fragments({"a": frags["a"], "b": frags["b"]},
                              [CalibratedView("cn", dn_occ, Kn, Tn, depth_range=(0.07, 0.50))],
                              [CalibratedView("rn", dn_ref, Kn, Tn, depth_range=(0.07, 0.50))])
    assert r_clip.accepted_matches == () and r_pass.accepted_matches == (("a", "b"),)
    return dict(passed=True)


def check_se3_and_permutation() -> dict[str, Any]:
    frags, cur, ref = _base_scene()
    base = verify_fragments(frags, cur, ref, trajectory_id="t0")
    base_d = base.to_dict()
    base_ab = next(p for p in base.pairs if p.pair == ("a", "b"))
    base_cr = base.crossings[0]

    # 10 random permutation + point-row shuffle trials
    rng = np.random.default_rng(2026)
    for _ in range(10):
        keys = list(frags.keys())
        rng.shuffle(keys)
        sh_f = {k: frags[k][rng.permutation(len(frags[k]))] for k in keys}
        got = verify_fragments(sh_f, list(reversed(cur)), list(reversed(ref)), trajectory_id="t0").to_dict()
        assert got["accepted_matches"] == base_d["accepted_matches"]
        assert got["rejected_pairs"] == base_d["rejected_pairs"]
        for gp, bp in zip(got["pairs"], base_d["pairs"]):
            for k in ("pair", "decision", "status", "reason", "min_dist_m", "angle_deg", "lat_offset_m", "skew_dist_m"):
                assert gp[k] == bp[k], (k, gp[k], bp[k])

    # 12 SE(3) rotations/translations (incl. vertical 90deg and inverted 180deg)
    rots = [
        Rotation.from_euler("y", 90.0, degrees=True).as_matrix(),
        Rotation.from_euler("x", 180.0, degrees=True).as_matrix(),
    ] + [Rotation.random(random_state=int(rng.integers(1, 100000))).as_matrix() for _ in range(10)]
    max_pos_err = 0.0
    max_ang_err = 0.0
    for R in rots:
        t = rng.uniform(-5.0, 5.0, size=3)
        Trt = np.eye(4); Trt[:3, :3] = R; Trt[:3, 3] = t
        Trt_inv = np.linalg.inv(Trt)
        rf_pts = {k: v @ R.T + t[None, :] for k, v in frags.items()}
        rcur = [CalibratedView(v.view_id, v.depth_m, v.K, Trt @ v.T_world_cam,
                               depth_range=v.depth_range, trajectory_id=v.trajectory_id) for v in cur]
        rref = [CalibratedView(v.view_id, v.depth_m, v.K, Trt @ v.T_world_cam,
                               T_cur_from_view=Trt @ v.T_cur_from_view @ Trt_inv,
                               depth_range=v.depth_range, trajectory_id=v.trajectory_id) for v in ref]
        got = verify_fragments(rf_pts, rcur, rref, trajectory_id="t0")
        assert got.accepted_matches == base.accepted_matches, got.rejected_pairs
        assert len(got.crossings) == 1
        gab = next(p for p in got.pairs if p.pair == ("a", "b"))
        gcr = got.crossings[0]
        assert gcr.view_depth_order == base_cr.view_depth_order
        max_pos_err = max(max_pos_err, abs(gab.min_dist_m - base_ab.min_dist_m),
                          abs(gab.lat_offset_m - base_ab.lat_offset_m),
                          abs(gcr.sep_3d_m - base_cr.sep_3d_m),
                          float(np.linalg.norm((np.array(base_cr.point_a_w) @ R.T + t) - np.array(gcr.point_a_w))))
        max_ang_err = max(max_ang_err, abs(gab.angle_deg - base_ab.angle_deg),
                          abs(gcr.acute_angle_deg - base_cr.acute_angle_deg))
    assert max_pos_err < 2e-5 and max_ang_err < 1e-2, (max_pos_err, max_ang_err)
    return dict(passed=True, n_perm=10, n_se3=len(rots), max_pos_err_m=round(max_pos_err, 8), max_ang_err_deg=round(max_ang_err, 6))


def run_all(pkg_root: Path) -> dict[str, Any]:
    res = dict(
        hygiene=check_hygiene(pkg_root),
        validation=check_validation(),
        scenarios=check_scenarios(),
        se3_and_permutation=check_se3_and_permutation(),
    )
    res["all_passed"] = all(v["passed"] for v in res.values())
    return res


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    out = run_all(root)
    print(out)
