"""SE(3)-invariant geometry and depth-ray gates for online fragment verification.

Pure in-memory NumPy/SciPy (no PyTorch, OpenCV, GPU, or disk I/O).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from bayessurfel.fragment_schema import CalibratedView, VerifyConfig


def _canonical_sign(d: np.ndarray, diff: np.ndarray) -> np.ndarray:
    """Fix eigenvector sign using permutation-invariant skewness, else max coord."""
    proj = diff @ d
    scale = max(float(np.max(np.abs(proj))), 1e-12)
    skew = float(np.mean((proj / scale) ** 3))
    if abs(skew) > 1e-5:
        return d if skew > 0.0 else -d
    k = int(np.argmax(np.abs(d)))
    return d if float(d[k]) >= 0.0 else -d


def _pca3_sorted(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Order-invariant 3D PCA (eigvals descending, columns = unit eigenvectors)."""
    ctr = pts.mean(axis=0)
    diff = pts - ctr[None, :]
    cov = (diff.T @ diff) / max(len(pts) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1]
    vals = np.maximum(vals[idx], 0.0)
    vecs = vecs[:, idx].copy()
    vecs[:, 0] = _canonical_sign(vecs[:, 0], diff)
    vecs[:, 1] = _canonical_sign(vecs[:, 1], diff)
    if float(np.linalg.det(vecs)) < 0.0:
        vecs[:, 2] = -vecs[:, 2]
    return ctr, vecs, vals


def fit_fragment_geometry(pts: np.ndarray, cfg: VerifyConfig) -> dict[str, Any]:
    """Fit SE(3)-equivariant 3D axis, extent, radial residuals, and shape class."""
    ctr, vecs, eig = _pca3_sorted(pts)
    d = vecs[:, 0]
    rel = pts - ctr[None, :]
    u = rel @ d
    rad = np.linalg.norm(rel - u[:, None] * d[None, :], axis=1)
    u0, u1 = float(u.min()), float(u.max())
    up2, up98 = float(np.percentile(u, 2.0)), float(np.percentile(u, 98.0))
    span = u1 - u0
    elong = math.sqrt(float(eig[0]) / max(float(eig[1]), 1e-14))
    r_med = float(np.median(rad))
    r_p95 = float(np.percentile(rad, 95.0))
    r_lim = cfg.max_joint_rad_p95_m + 0.003
    if span >= cfg.min_elongated_span_m and elong >= cfg.min_elongation and r_p95 <= r_lim:
        scls = "elongated"
    elif span >= cfg.min_short_span_m and r_p95 <= r_lim:
        scls = "short_segment"
    else:
        scls = "blob_or_planar"
    return dict(
        n_pts=int(len(pts)), shape_class=scls, center=ctr, axis=d, basis=vecs,
        eig_std=[math.sqrt(float(v)) for v in eig], elongation=elong,
        span_m=span, u_min=u0, u_max=u1, u_p02=up2, u_p98=up98,
        rad_med_m=r_med, rad_p95_m=r_p95,
        ep_p=(ctr + up2 * d, ctr + up98 * d), ep_full=(ctr + u0 * d, ctr + u1 * d),
    )


def _downsample_pca_voxel(pts: np.ndarray, voxel_m: float, basis: np.ndarray,
                          origin: np.ndarray) -> np.ndarray:
    """SE(3)-equivariant, permutation-invariant voxel centroid downsampling."""
    loc = (pts - origin[None, :]) @ basis
    vq = np.floor(loc / voxel_m).astype(np.int64)
    keys = np.ascontiguousarray(vq).view(np.dtype((np.void, vq.dtype.itemsize * 3))).ravel()
    _, inv, cnts = np.unique(keys, return_inverse=True, return_counts=True)
    out = np.zeros((len(cnts), 3), dtype=np.float64)
    np.add.at(out, inv, pts)
    return out / cnts[:, None]


def connected_components_3d(pts: np.ndarray, eps_m: float = 0.004, min_pts: int = 20,
                            max_points: int = 3000) -> tuple[np.ndarray, int]:
    """Open-set, permutation-invariant, SE(3)-invariant 3D Euclidean clustering."""
    n = len(pts)
    if n < min_pts:
        return np.full(n, -1, dtype=np.int32), 0
    sub = pts
    if n > max_points:
        ctr, vecs, _ = _pca3_sorted(pts)
        sub = _downsample_pca_voxel(pts, max(eps_m * 0.25, 0.0008), vecs, ctr)
        if len(sub) > max_points * 2:
            sub = _downsample_pca_voxel(pts, max(eps_m * 0.45, 0.0015), vecs, ctr)
    tree = cKDTree(np.ascontiguousarray(sub, dtype=np.float64))
    pairs = tree.query_pairs(eps_m, output_type="ndarray")
    if len(pairs) == 0:
        return np.full(n, -1, dtype=np.int32), 0
    g = coo_matrix((np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
                   shape=(len(sub), len(sub)))
    _, slbl = connected_components(g, directed=False)
    if len(sub) == n:
        raw = slbl
    else:
        dist, idx = tree.query(pts, k=1)
        raw = np.where(dist <= eps_m * 1.25, slbl[idx], -1)
    vals, cnts = np.unique(raw[raw >= 0], return_counts=True)
    order = [int(v) for v, c in sorted(zip(vals, cnts), key=lambda x: (-int(x[1]), int(x[0]))) if int(c) >= min_pts]
    out = np.full(n, -1, dtype=np.int32)
    for nid, oid in enumerate(order):
        out[raw == oid] = nid
    return out, len(order)


def ray_classify_points(samples_cur: np.ndarray, views: Sequence[CalibratedView],
                        cfg: VerifyConfig, ref_trees: Mapping[str, cKDTree] | None = None,
                        hit_tol_m: float | None = None, return_labels: bool = False) -> dict[str, Any]:
    """Classify 3D points (in current frame) against depth views with free-space veto."""
    m = len(samples_cur)
    htol = cfg.hit_tol_m if hit_tol_m is None else hit_tol_m
    otol = max(htol, cfg.occ_tol_m)
    any_free = np.zeros(m, dtype=bool)
    any_hit = np.zeros(m, dtype=bool)
    any_occ = np.zeros(m, dtype=bool)
    per_view: dict[str, dict[str, Any]] = {}
    occ_by_all: dict[str, int] = {}
    sorted_ref = sorted(ref_trees.items()) if ref_trees else []
    for vw in views:
        dimg = vw.depth_m
        H, W = dimg.shape
        T_cam_cur = np.linalg.inv(vw.T_cur_cam)
        pc = samples_cur @ T_cam_cur[:3, :3].T + T_cam_cur[:3, 3][None, :]
        zg = pc[:, 2]
        okz = zg > 1e-4
        zs = np.where(okz, zg, 1.0)
        u = np.where(okz, np.rint(vw.K[0, 0] * pc[:, 0] / zs + vw.K[0, 2]).astype(int), -1)
        v = np.where(okz, np.rint(vw.K[1, 1] * pc[:, 1] / zs + vw.K[1, 2]).astype(int), -1)
        inb = okz & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        do = np.zeros(m, dtype=np.float64)
        do[inb] = dimg[v[inb], u[inb]]
        val = inb & np.isfinite(do) & (do > 0.0)
        if vw.depth_range is not None:
            val &= (do >= vw.depth_range[0]) & (do <= vw.depth_range[1])
        hit = val & (np.abs(do - zg) <= htol)
        occ = val & (do < zg - otol)
        free = val & (do > zg + cfg.free_tol_m)
        any_free |= free
        any_hit |= hit
        any_occ |= occ
        v_occ: dict[str, int] = {}
        occ_med = None
        if occ.any():
            uo, vo, ddo = u[occ], v[occ], do[occ]
            p_cam = np.stack([(uo - vw.K[0, 2]) * ddo / vw.K[0, 0],
                              (vo - vw.K[1, 2]) * ddo / vw.K[1, 1], ddo], axis=1)
            Tcc = vw.T_cur_cam
            p_cur = p_cam @ Tcc[:3, :3].T + Tcc[:3, 3][None, :]
            occ_med = [round(float(x), 5) for x in np.median(p_cur, axis=0)]
            if sorted_ref:
                for p in p_cur:
                    bk, bd = "unlabeled_occluder", cfg.occluder_match_m
                    for rk, rt in sorted_ref:
                        dd = float(rt.query(p, k=1)[0])
                        if dd < bd:
                            bd, bk = dd, rk
                    v_occ[bk] = v_occ.get(bk, 0) + 1
                    occ_by_all[bk] = occ_by_all.get(bk, 0) + 1
        per_view[vw.view_id] = dict(
            n=m, inb=int(inb.sum()), hit=int(hit.sum()), occ=int(occ.sum()),
            free=int(free.sum()), inv=int((~val).sum()),
            occ_by=dict(sorted(v_occ.items())), occ_med_cur_w=occ_med,
        )
    den = max(m, 1)
    ff = any_free
    fh = any_hit & (~any_free)
    fo = any_occ & (~any_free) & (~any_hit)
    fi = (~ff) & (~fh) & (~fo)
    out = dict(
        n=m, hit_count=int(fh.sum()), occ_count=int(fo.sum()),
        free_count=int(ff.sum()), inv_count=int(fi.sum()),
        hit_frac=round(float(fh.sum()) / den, 4), occ_frac=round(float(fo.sum()) / den, 4),
        free_frac=round(float(ff.sum()) / den, 4), inv_frac=round(float(fi.sum()) / den, 4),
        occ_by=dict(sorted(occ_by_all.items())), per_view=dict(sorted(per_view.items())),
    )
    if return_labels:
        out["labels"] = np.where(ff, "free", np.where(fh, "hit", np.where(fo, "occ", "inv"))).tolist()
    return out


def backproject_tube_points(vw: CalibratedView, ctr: np.ndarray, axis: np.ndarray,
                            u_lo: float, u_hi: float, radius_m: float,
                            other_trees: Sequence[cKDTree]) -> np.ndarray:
    """Backproject view depth pixels strictly inside a 3D cylinder (SE(3)-invariant)."""
    dimg = vw.depth_m
    H, W = dimg.shape
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(axis, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    rp = radius_m + 0.004
    corners = np.array([ctr + u * axis + sx * rp * e1 + sy * rp * e2
                        for u in (u_lo - 0.004, u_hi + 0.004) for sx in (-1, 1) for sy in (-1, 1)])
    T_cam_cur = np.linalg.inv(vw.T_cur_cam)
    cc = corners @ T_cam_cur[:3, :3].T + T_cam_cur[:3, 3][None, :]
    if not (cc[:, 2] > 1e-3).any():
        return np.zeros((0, 3), dtype=np.float64)
    pos = cc[cc[:, 2] > 1e-3]
    uc = vw.K[0, 0] * pos[:, 0] / pos[:, 2] + vw.K[0, 2]
    vc = vw.K[1, 1] * pos[:, 1] / pos[:, 2] + vw.K[1, 2]
    x0, x1 = max(0, int(math.floor(uc.min())) - 2), min(W, int(math.ceil(uc.max())) + 3)
    y0, y1 = max(0, int(math.floor(vc.min())) - 2), min(H, int(math.ceil(vc.max())) + 3)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 3), dtype=np.float64)
    sub = dimg[y0:y1, x0:x1]
    val = np.isfinite(sub) & (sub > 0.0)
    if vw.depth_range is not None:
        val &= (sub >= vw.depth_range[0]) & (sub <= vw.depth_range[1])
    if not val.any():
        return np.zeros((0, 3), dtype=np.float64)
    vy, vx = np.nonzero(val)
    dd = sub[vy, vx]
    pc = np.stack([(vx + x0 - vw.K[0, 2]) * dd / vw.K[0, 0],
                   (vy + y0 - vw.K[1, 2]) * dd / vw.K[1, 1], dd], axis=1)
    Tcc = vw.T_cur_cam
    pw = pc @ Tcc[:3, :3].T + Tcc[:3, 3][None, :]
    rel = pw - ctr[None, :]
    u = rel @ axis
    rad = np.linalg.norm(rel - u[:, None] * axis[None, :], axis=1)
    keep = (u >= u_lo) & (u <= u_hi) & (rad <= radius_m)
    pw, rad = pw[keep], rad[keep]
    for ot in other_trees:
        if not len(pw):
            break
        ok = ot.query(pw, k=1)[0] > np.maximum(rad, 0.002)
        pw, rad = pw[ok], rad[ok]
    return pw


def closest_points_3d(pa: np.ndarray, da: np.ndarray,
                      pb: np.ndarray, db: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Exact closest points between two infinite 3D lines (sa, sb, dist, qa, qb)."""
    w0 = pa - pb
    b = float(da @ db)
    d = float(da @ w0)
    e = float(db @ w0)
    denom = 1.0 - b * b
    if denom < 1e-8:
        sa = 0.0
        sb = e / b if abs(b) > 1e-8 else 0.0
    else:
        sa = (b * e - d) / denom
        sb = (e - b * d) / denom
    qa, qb = pa + sa * da, pb + sb * db
    return sa, sb, float(np.linalg.norm(qa - qb)), qa, qb


def check_view_anchor(pts_map: Mapping[str, np.ndarray], vw: CalibratedView,
                      cfg: VerifyConfig) -> dict[str, Any]:
    """Verify whether a view's depth agrees with known current-frame fragment points."""
    per_frag: dict[str, dict[str, Any]] = {}
    ti = th = tf = to = tu = 0
    for fid in sorted(pts_map):
        rc = ray_classify_points(pts_map[fid], (vw,), cfg, None, hit_tol_m=cfg.anchor_hit_tol_m)["per_view"][vw.view_id]
        unocc = rc["hit"] + rc["free"]
        per_frag[fid] = dict(
            inb=rc["inb"], hit=rc["hit"], occ=rc["occ"], free=rc["free"], unocc=unocc,
            free_frac=round((rc["free"] / unocc) if unocc else 0.0, 4),
            hit_frac=round((rc["hit"] / unocc) if unocc else 0.0, 4),
        )
        ti += rc["inb"]
        th += rc["hit"]
        tf += rc["free"]
        to += rc["occ"]
        tu += unocc
    return dict(
        inb=ti, hit=th, occ=to, free=tf, unocc=tu,
        free_frac=round((tf / tu) if tu else 0.0, 4),
        hit_frac=round((th / tu) if tu else 0.0, 4),
        per_frag=per_frag,
    )
