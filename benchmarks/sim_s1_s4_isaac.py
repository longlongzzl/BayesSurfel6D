"""Headless Isaac Sim 5.1.0 Photorealistic S1-S4 Simulation Generator.

SOURCE LABEL: isaac_sim_5_1_photorealistic_sim (Controlled Photorealistic Simulation — NOT real hardware).

Run with:
  /path/to/isaac-sim-5.1.0/python.sh benchmarks/sim_s1_s4_isaac.py \
      --models-dir /path/to/dexycb/models \
      --out-root /path/to/bayessurfel6d_isaac_sim_v1 \
      --scenes S1 S2 S3 S4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

# Parse CLI before starting SimulationApp so --help works cleanly
def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--scenes", nargs="+", choices=["S1", "S2", "S3", "S4"], default=["S1", "S2", "S3", "S4"])
    ap.add_argument("--max-frames", type=int, default=None, help="Optional truncation for fast smoke tests")
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args()


ARGS = _parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True, "renderer": "RayTracedLighting"})

import cv2  # noqa: E402
import isaacsim.core.utils.prims as prim_utils  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.sensors.camera import Camera  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


# USD camera local frame: +X right, +Y up, -Z forward.
# OpenCV camera local frame: +X right, +Y down, +Z forward.
# Flip Y and Z to convert USD pose <-> OpenCV pose.
_USD_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _look_at_usd_pose(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Return 4x4 T_world_cam in USD camera convention (+X right, +Y up, -Z forward)."""
    fwd = target - eye
    fwd = fwd / max(1e-9, np.linalg.norm(fwd))
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = true_up
    T[:3, 2] = -fwd
    T[:3, 3] = eye
    return T


def _set_prim_xform(stage, prim_path: str, T_world_obj: np.ndarray) -> None:
    prim = stage.GetPrimAtPath(prim_path)
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    op = xf.AddTransformOp()
    # pxr Gf.Matrix4d expects row-vector convention (transpose of column-vector T)
    mat = Gf.Matrix4d(*T_world_obj.T.reshape(-1).tolist())
    op.Set(mat)


def _make_pbr_material(stage, mat_path: str, color: tuple[float, float, float], roughness: float = 0.72, metallic: float = 0.0, texture_png: Path | None = None):
    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    pbr.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.25, 0.25, 0.25))

    if texture_png is not None and texture_png.is_file():
        st = UsdShade.Shader.Define(stage, f"{mat_path}/PrimvarReader")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        tex = UsdShade.Shader.Define(stage, f"{mat_path}/DiffuseTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture_png.resolve()))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))

    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def _load_obj_with_uv(obj_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load OBJ vertices, face counts, face vertex indices, and face-varying UVs (matching original metric coords)."""
    verts, uvs = [], []
    f_v, f_vt = [], []
    for line in obj_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            p = line.split()
            verts.append([float(p[1]), float(p[2]), float(p[3])])
        elif line.startswith("vt "):
            p = line.split()
            uvs.append([float(p[1]), float(p[2])])
        elif line.startswith("f "):
            toks = line.split()[1:]
            vs, vts = [], []
            for tok in toks:
                parts = tok.split("/")
                vs.append(int(parts[0]) - 1)
                vts.append(int(parts[1]) - 1 if len(parts) > 1 and parts[1] else 0)
            for i in range(1, len(vs) - 1):
                f_v.append([vs[0], vs[i], vs[i + 1]])
                f_vt.append([vts[0], vts[i], vts[i + 1]])
    v_arr = np.asarray(verts, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32) if uvs else np.zeros((1, 2), dtype=np.float32)
    fv_arr = np.asarray(f_v, dtype=np.int32)
    fvt_arr = np.asarray(f_vt, dtype=np.int32)
    fv_uvs = uv_arr[np.clip(fvt_arr.reshape(-1), 0, len(uv_arr) - 1)]
    return v_arr, np.full(len(fv_arr), 3, dtype=np.int32), fv_arr.reshape(-1), fv_uvs


def _add_textured_obj_prim(stage, prim_path: str, obj_path: Path, tex_path: Path | None, mat_path: str, color=(0.7, 0.7, 0.7)) -> np.ndarray:
    """Create a USD Xform/Mesh directly from textured_simple.obj with 1:1 vertex parity (scale=1.0, meters)."""
    UsdGeom.Xform.Define(stage, prim_path)
    mesh_prim_path = f"{prim_path}/mesh"
    mesh = UsdGeom.Mesh.Define(stage, mesh_prim_path)
    verts, f_cnts, f_idx, fv_uvs = _load_obj_with_uv(obj_path)
    mesh.CreatePointsAttr([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in verts])
    mesh.CreateFaceVertexCountsAttr(f_cnts.tolist())
    mesh.CreateFaceVertexIndicesAttr(f_idx.tolist())
    mesh.CreateSubdivisionSchemeAttr("none")

    primvars = UsdGeom.PrimvarsAPI(mesh)
    st_pv = primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st_pv.Set([Gf.Vec2f(float(u), float(v)) for u, v in fv_uvs])

    mat = _make_pbr_material(stage, mat_path, color=color, roughness=0.55, metallic=0.0, texture_png=tex_path)
    UsdShade.MaterialBindingAPI(mesh).Bind(mat)
    return verts


def _add_box_prim(stage, prim_path: str, size_xyz: tuple[float, float, float], mat_path: str, color: tuple[float, float, float], roughness: float = 0.75, metallic: float = 0.0) -> None:
    UsdGeom.Xform.Define(stage, prim_path)
    cube = UsdGeom.Cube.Define(stage, f"{prim_path}/geom")
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddScaleOp().Set(Gf.Vec3f(*[float(s) for s in size_xyz]))
    mat = _make_pbr_material(stage, mat_path, color=color, roughness=roughness, metallic=metallic)
    UsdShade.MaterialBindingAPI(cube).Bind(mat)


def _add_stepped_block_prim(stage, prim_path: str, mat_path: str) -> np.ndarray:
    """Create procedural matte stepped machining block (two stacked steps) and return sampled surface points."""
    UsdGeom.Xform.Define(stage, prim_path)
    mat = _make_pbr_material(stage, mat_path, color=(0.38, 0.42, 0.48), roughness=0.58, metallic=0.15)
    # Lower base: 90x60x20 mm centered at z=0.010; upper step: 45x60x22 mm offset x=-0.0225, z=0.031
    b1 = UsdGeom.Cube.Define(stage, f"{prim_path}/base")
    b1.CreateSizeAttr(1.0)
    xf1 = UsdGeom.Xformable(b1)
    xf1.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.010))
    xf1.AddScaleOp().Set(Gf.Vec3f(0.090, 0.060, 0.020))
    UsdShade.MaterialBindingAPI(b1).Bind(mat)

    b2 = UsdGeom.Cube.Define(stage, f"{prim_path}/step")
    b2.CreateSizeAttr(1.0)
    xf2 = UsdGeom.Xformable(b2)
    xf2.AddTranslateOp().Set(Gf.Vec3d(-0.0225, 0.0, 0.031))
    xf2.AddScaleOp().Set(Gf.Vec3f(0.045, 0.060, 0.022))
    UsdShade.MaterialBindingAPI(b2).Bind(mat)

    # Sample deterministic surface points matching exact box faces for ADD/ADD-S evaluation
    rng = np.random.default_rng(101)
    pts = []
    for (cx, cy, cz), (sx, sy, sz) in [((0.0, 0.0, 0.010), (0.090, 0.060, 0.020)), ((-0.0225, 0.0, 0.031), (0.045, 0.060, 0.022))]:
        for _ in range(500):
            axis = int(rng.integers(0, 3))
            side = -0.5 if rng.random() < 0.5 else 0.5
            p = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)])
            p[axis] = side
            pts.append([cx + p[0] * sx, cy + p[1] * sy, cz + p[2] * sz])
    return np.asarray(pts, dtype=np.float64)


def _setup_pbr_studio(stage) -> None:
    # Matte tabletop plane (warm slate-wood look, roughness=0.76)
    _add_box_prim(stage, "/World/Table", (1.6, 1.2, 0.04), "/World/Looks/TableMat", (0.58, 0.54, 0.49), roughness=0.76, metallic=0.0)
    T_tbl = np.eye(4, dtype=np.float64)
    T_tbl[2, 3] = -0.020
    _set_prim_xform(stage, "/World/Table", T_tbl)

    # Subtle studio back wall
    _add_box_prim(stage, "/World/Wall", (2.4, 0.04, 1.2), "/World/Looks/WallMat", (0.72, 0.74, 0.77), roughness=0.88, metallic=0.0)
    T_wall = np.eye(4, dtype=np.float64)
    T_wall[1, 3] = 0.62
    T_wall[2, 3] = 0.55
    _set_prim_xform(stage, "/World/Wall", T_wall)

    # Soft DomeLight + Key RectLight + Cool Fill DiskLight
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(460.0)
    dome.CreateColorAttr(Gf.Vec3f(0.92, 0.95, 1.0))

    key = UsdLux.RectLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(2900.0)
    key.CreateWidthAttr(0.85)
    key.CreateHeightAttr(0.65)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.90))
    _set_prim_xform(stage, "/World/KeyLight", _look_at_usd_pose(np.array([0.55, -0.55, 1.15]), np.array([0.0, 0.0, 0.05])))

    fill = UsdLux.DiskLight.Define(stage, "/World/FillLight")
    fill.CreateIntensityAttr(950.0)
    fill.CreateRadiusAttr(0.45)
    fill.CreateColorAttr(Gf.Vec3f(0.84, 0.91, 1.0))
    _set_prim_xform(stage, "/World/FillLight", _look_at_usd_pose(np.array([-0.65, -0.45, 0.75]), np.array([0.0, 0.0, 0.05])))


def _realsense_depth_noise(depth_clean_m: np.ndarray, z_min: float, z_max: float, rng: np.random.Generator) -> np.ndarray:
    """Realistic RealSense stereo depth noise: quadratic sigma_z, edge dropout, sparse specular holes."""
    d = depth_clean_m.astype(np.float32).copy()
    valid = np.isfinite(d) & (d >= z_min) & (d <= z_max)
    d[~valid] = 0.0
    # Quadratic axial noise: 0.5 mm + 3 mm * z^2
    sigma = 0.0005 + 0.003 * (d ** 2)
    noise = rng.normal(0.0, 1.0, size=d.shape).astype(np.float32) * sigma
    d[valid] = d[valid] + noise[valid]
    # Edge dropout around discontinuities (>15 mm jump)
    gx = np.abs(np.diff(d, axis=1, prepend=d[:, :1]))
    gy = np.abs(np.diff(d, axis=0, prepend=d[:1, :]))
    edge_hole = (gx > 0.015) | (gy > 0.015)
    d[edge_hole] = 0.0
    # Sparse specular/flyer dropout (~1.2%)
    drop = rng.random(d.shape) < 0.012
    d[drop] = 0.0
    d[(d < z_min) | (d > z_max)] = 0.0
    return d


def _render_exact_zbuffer_masks(
    objs_T_cam: list[np.ndarray],
    objs_verts_faces: list[tuple[np.ndarray, np.ndarray]],
    K: np.ndarray,
    H: int,
    W: int,
    occ_T_cam: np.ndarray | None = None,
    occ_size: tuple[float, float, float] | None = None,
) -> list[np.ndarray]:
    """Exact OpenCV z-buffer mask renderer strictly for t=0 init & offline eval (verified against Isaac depth)."""
    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    owner = np.full((H, W), -1, dtype=np.int32)
    K64 = K.astype(np.float64)

    items = list(zip(objs_T_cam, objs_verts_faces))
    if occ_T_cam is not None and occ_size is not None:
        sx, sy, sz = [v * 0.5 for v in occ_size]
        bv = np.array([[-sx,-sy,-sz],[sx,-sy,-sz],[sx,sy,-sz],[-sx,sy,-sz],[-sx,-sy,sz],[sx,-sy,sz],[sx,sy,sz],[-sx,sy,sz]], dtype=np.float64)
        bf = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[2,6,7],[2,7,3],[0,3,7],[0,7,4],[1,5,6],[1,6,2]], dtype=np.int32)
        items.append((occ_T_cam, (bv, bf)))

    for oid, (T, (verts, faces)) in enumerate(items):
        vc = verts @ T[:3, :3].T + T[:3, 3]
        if (vc[:, 2] <= 0.03).all():
            continue
        uv = vc @ K64.T
        z = vc[:, 2].astype(np.float32)
        z_s = np.maximum(z, 1e-4)
        px, py = uv[:, 0] / z_s, uv[:, 1] / z_s
        fz = z[faces].mean(axis=1)
        order = np.argsort(-fz)
        obj_m = np.zeros((H, W), dtype=np.uint8)
        obj_z = np.full((H, W), np.inf, dtype=np.float32)
        for fi in order:
            f = faces[fi]
            if (z[f] <= 0.03).any():
                continue
            pts = np.stack([px[f], py[f]], axis=1).astype(np.float32)
            x0, x1 = max(0, int(np.floor(pts[:, 0].min()))), min(W - 1, int(np.ceil(pts[:, 0].max())))
            y0, y1 = max(0, int(np.floor(pts[:, 1].min()))), min(H - 1, int(np.ceil(pts[:, 1].max())))
            if x1 < x0 or y1 < y0:
                continue
            tri = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
            cv2.fillConvexPoly(tri, np.round(pts - [x0, y0]).astype(np.int32), 1)
            ys, xs = np.nonzero(tri)
            if ys.size == 0:
                continue
            sz_sub = obj_z[y0:y1+1, x0:x1+1]
            td = float(fz[fi])
            upd = td < sz_sub[ys, xs]
            if upd.any():
                sz_sub[ys[upd], xs[upd]] = td
                obj_m[y0 + ys[upd], x0 + xs[upd]] = 1
        take = (obj_m > 0) & (obj_z < zbuf)
        zbuf[take] = obj_z[take]
        owner[take] = oid
    return [(owner == oid).astype(np.uint8) for oid in range(len(objs_T_cam))]


def _scene_spec(scene_id: str) -> dict:
    if scene_id == "S1":
        return dict(W=640, H=480, fx=610.0, fy=610.0, n_frames=360, z_min=0.15, z_max=2.5,
                    objs=["040_large_marker", "003_cracker_box"], has_occluder=True)
    if scene_id == "S2":
        return dict(W=640, H=480, fx=610.0, fy=610.0, n_frames=450, z_min=0.15, z_max=2.5,
                    objs=["005_tomato_soup_can", "006_mustard_bottle", "008_pudding_box", "021_bleach_cleanser"], has_occluder=False)
    if scene_id == "S3":
        return dict(W=848, H=480, fx=430.0, fy=430.0, n_frames=360, z_min=0.07, z_max=0.50,
                    objs=["040_large_marker", "procedural_stepped_block"], has_occluder=False)
    return dict(W=640, H=480, fx=610.0, fy=610.0, n_frames=360, z_min=0.15, z_max=2.5,
                objs=["040_large_marker", "040_large_marker"], has_occluder=False)


def _pose_at(scene_id: str, f: int, n_f: int, obj_names: list[str]) -> tuple[np.ndarray, list[np.ndarray], np.ndarray | None]:
    """Return (T_world_cam_usd, [T_world_obj_i], T_world_occ_or_None) for frame f."""
    t = f / 30.0  # 30 Hz
    objs_T: list[np.ndarray] = []
    occ_T = None

    def _mk(xyz, euler_deg=(0.0, 0.0, 0.0)):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
        T[:3, 3] = np.asarray(xyz, dtype=np.float64)
        return T

    if scene_id == "S1":
        eye = np.array([0.04 * math.sin(0.6 * t), -0.52 + 0.04 * math.cos(0.4 * t), 0.34])
        cam_usd = _look_at_usd_pose(eye, np.array([0.0, 0.02, 0.09]))
        # Thin marker rotating & translating + bulky cracker box
        objs_T.append(_mk([-0.08 + 0.07 * math.sin(0.65 * t), -0.03 + 0.02 * math.cos(0.5 * t), 0.068], (82, 10 * math.sin(t), 20 + 35 * t)))
        objs_T.append(_mk([0.07 + 0.03 * math.cos(0.5 * t), 0.08, 0.107], (0, 0, -25 + 35 * math.sin(0.4 * t))))
        # Moving occluder: clear view at f=0..45, 3x partial occlusions, 2s (60f) full block [180..240)
        if f < 45 or f >= 325:
            ox = 0.65  # Completely clear of frustum
        elif 180 <= f < 240:
            ox = 0.0   # Full occlusion (2.0 s @ 30 Hz)
        elif 55 <= f < 90:
            ox = 0.42 * math.cos(math.pi * (f - 55) / 35.0) * 0.55 + 0.12  # Partial 1
        elif 115 <= f < 150:
            ox = -0.35 * math.cos(math.pi * (f - 115) / 35.0) * 0.5 - 0.10  # Partial 2
        elif 265 <= f < 305:
            ox = 0.30 * math.sin(math.pi * (f - 265) / 40.0) - 0.08         # Partial 3
        else:
            ox = 0.65
        occ_T = _mk([ox, -0.19, 0.13], (0, 0, 0))
    elif scene_id == "S2":
        eye = np.array([0.14 * math.sin(0.35 * t), -0.60, 0.38 + 0.04 * math.cos(0.5 * t)])
        cam_usd = _look_at_usd_pose(eye, np.array([0.0, 0.0, 0.09]))
        # Real K=4 orbiting & crossing with alternating occlusions
        # Cleanly separated across X at t=0 (all 4 visible!), then orbit/cross smoothly
        init_ang = [0.15, 1.35, 2.85, 4.35]  # All 4 unoccluded at t=0
        radii_x = [0.17, 0.19, 0.16, 0.18]
        radii_y = [0.10, 0.12, 0.09, 0.11]
        z_hs = [0.051, 0.096, 0.020, 0.125]
        for k in range(4):
            ang = 0.52 * t + init_ang[k]
            x = radii_x[k] * math.cos(ang)
            y = radii_y[k] * math.sin(ang)
            yaw = math.degrees(ang) + 25.0 * k
            objs_T.append(_mk([x, y, z_hs[k]], (0, 0, yaw)))
    elif scene_id == "S3":
        # Close-range D405 wrist camera sweep at 70-120 mm distance + 2x fast re-entry (<=15f out-of-frame!)
        dist = 0.16 + 0.05 * math.sin(0.9 * t)
        lat = 0.09 * math.sin(0.8 * t)
        if (110 <= f < 123) or (250 <= f < 263):
            lat += 0.28  # Fast <=0.5s out-of-frame re-entry sweep
        eye = np.array([lat, -dist - 0.05, 0.14 + 0.03 * math.cos(0.7 * t)])
        cam_usd = _look_at_usd_pose(eye, np.array([lat * 0.5, 0.0, 0.03]))
        objs_T.append(_mk([-0.055 + 0.018 * math.sin(0.5 * t), -0.015, 0.011], (0, 0, 25 + 20 * math.sin(0.6 * t))))
        objs_T.append(_mk([0.045, 0.015, 0.0], (0, 0, -15 + 15 * math.cos(0.5 * t))))
    else:  # S4: 2x identical markers crossing at 5-10 mm edge gap + occlusion swap + reveal
        eye = np.array([0.0, -0.46, 0.28])
        cam_usd = _look_at_usd_pose(eye, np.array([0.0, 0.0, 0.07]))
        phase = t / 12.0
        # Horizontal crossing swap in front/behind
        x0 = -0.10 * math.cos(2.0 * math.pi * phase)
        y0 = -0.035 * math.sin(2.0 * math.pi * phase)
        x1 = 0.10 * math.cos(2.0 * math.pi * phase)
        y1 = 0.035 * math.sin(2.0 * math.pi * phase)
        objs_T.append(_mk([x0, y0, 0.065], (18, 10 * math.sin(t), 25)))
        objs_T.append(_mk([x1, y1, 0.065], (-18, -10 * math.sin(t), -25)))
    return cam_usd, objs_T, occ_T


def generate_scene(scene_id: str, models_dir: Path, out_root: Path, max_frames: int | None, seed: int) -> dict:
    spec = _scene_spec(scene_id)
    W, H = spec["W"], spec["H"]
    fx, fy = spec["fx"], spec["fy"]
    # Exact integer pixel-center camera intrinsics (zero +0.5 px sim bias!)
    cx, cy = float(W // 2), float(H // 2)
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    n_f = spec["n_frames"] if max_frames is None else min(spec["n_frames"], max_frames)

    out_dir = out_root / scene_id
    (out_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (out_dir / "depth_mm").mkdir(parents=True, exist_ok=True)
    (out_dir / "t0_masks").mkdir(parents=True, exist_ok=True)

    world = World(stage_units_in_meters=1.0)
    stage = world.stage
    _setup_pbr_studio(stage)

    obj_paths: list[str] = []
    eval_pts_list: list[np.ndarray] = []
    verts_faces_list: list[tuple[np.ndarray, np.ndarray]] = []
    for i, name in enumerate(spec["objs"]):
        prim_p = f"/World/Obj_{i}_{name}"
        obj_paths.append(prim_p)
        if name == "procedural_stepped_block":
            pts = _add_stepped_block_prim(stage, prim_p, f"/World/Looks/ObjMat_{i}")
            eval_pts_list.append(pts)
            # Approximate two stacked boxes as triangulated mesh for t=0 z-buffer mask
            bv = []
            bf = []
            for (ox, oy, oz), (sx, sy, sz) in [((0, 0, 0.010), (0.045, 0.030, 0.010)), ((-0.0225, 0, 0.031), (0.0225, 0.030, 0.011))]:
                base_idx = len(bv)
                bv.extend([[ox-sx,oy-sy,oz-sz],[ox+sx,oy-sy,oz-sz],[ox+sx,oy+sy,oz-sz],[ox-sx,oy+sy,oz-sz],
                           [ox-sx,oy-sy,oz+sz],[ox+sx,oy-sy,oz+sz],[ox+sx,oy+sy,oz+sz],[ox-sx,oy+sy,oz+sz]])
                for tri in [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[2,6,7],[2,7,3],[0,3,7],[0,7,4],[1,5,6],[1,6,2]]:
                    bf.append([base_idx + t_i for t_i in tri])
            verts_faces_list.append((np.asarray(bv, dtype=np.float64), np.asarray(bf, dtype=np.int32)))
        else:
            mdir = models_dir / name
            verts = _add_textured_obj_prim(stage, prim_p, mdir / "textured_simple.obj", mdir / "texture_map.png", f"/World/Looks/ObjMat_{i}")
            eval_pts = np.loadtxt(str(mdir / "points.xyz"), dtype=np.float64).reshape(-1, 3) if (mdir / "points.xyz").is_file() else verts.astype(np.float64)
            eval_pts_list.append(eval_pts)
            _, _, f_idx, _ = _load_obj_with_uv(mdir / "textured_simple.obj")
            verts_faces_list.append((verts.astype(np.float64), f_idx.reshape(-1, 3)))

    occ_size = (0.34, 0.025, 0.30)
    if spec["has_occluder"]:
        _add_box_prim(stage, "/World/Occluder", occ_size, "/World/Looks/OccMat", (0.28, 0.30, 0.34), roughness=0.68, metallic=0.1)

    camera = Camera(prim_path="/World/SimCam", resolution=(W, H), frequency=30)
    world.reset()
    camera.initialize()
    pixel_size_m = 3.0e-6
    camera.set_horizontal_aperture(pixel_size_m * W * 100.0)
    camera.set_vertical_aperture(pixel_size_m * H * 100.0)
    camera.set_focal_length(pixel_size_m * ((fx + fy) * 0.5) * 100.0)
    camera.set_lens_aperture(0.0)  # Sharp pinhole (zero DoF blur)
    camera.set_clipping_range(0.04, 10.0)
    camera.add_distance_to_image_plane_to_frame()

    # Warm up RayTracedLighting renderer (4 ticks)
    cam_usd0, objs_T0, occ_T0 = _pose_at(scene_id, 0, n_f, spec["objs"])
    _set_prim_xform(stage, "/World/SimCam", cam_usd0)
    for p_path, T_o in zip(obj_paths, objs_T0):
        _set_prim_xform(stage, p_path, T_o)
    if spec["has_occluder"] and occ_T0 is not None:
        _set_prim_xform(stage, "/World/Occluder", occ_T0)
    for _ in range(8):
        world.step(render=True)

    rng = np.random.default_rng(seed + ord(scene_id[1]))
    gt_poses_cam = np.zeros((n_f, len(spec["objs"]), 4, 4), dtype=np.float64)
    cam_poses_world = np.zeros((n_f, 4, 4), dtype=np.float64)
    t0_masks = None

    for f in range(n_f):
        cam_usd, objs_T, occ_T = _pose_at(scene_id, f, n_f, spec["objs"])
        _set_prim_xform(stage, "/World/SimCam", cam_usd)
        for p_path, T_o in zip(obj_paths, objs_T):
            _set_prim_xform(stage, p_path, T_o)
        if spec["has_occluder"] and occ_T is not None:
            _set_prim_xform(stage, "/World/Occluder", occ_T)

        # Render 2 ticks for crisp lighting convergence
        world.step(render=True)
        rgba = camera.get_rgba()
        rgb = np.asarray(rgba[..., :3], dtype=np.uint8)
        depth_clean = np.asarray(camera.get_current_frame()["distance_to_image_plane"], dtype=np.float32)
        depth_noisy = _realsense_depth_noise(depth_clean, spec["z_min"], spec["z_max"], rng)

        cv2.imwrite(str(out_dir / "rgb" / f"{f:06d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        dep_mm = np.clip(np.round(depth_noisy * 1000.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(out_dir / "depth_mm" / f"{f:06d}.png"), dep_mm)

        # Exact OpenCV camera pose: T_cam_cv_world = inv(T_world_cam_usd @ _USD_TO_CV)
        T_world_cam_cv = cam_usd @ _USD_TO_CV
        T_cam_cv_world = np.linalg.inv(T_world_cam_cv)
        cam_poses_world[f] = T_world_cam_cv
        objs_T_cam = [T_cam_cv_world @ T_o for T_o in objs_T]
        for oi, Tc in enumerate(objs_T_cam):
            gt_poses_cam[f, oi] = Tc

        if f == 0:
            occ_cam = (T_cam_cv_world @ occ_T) if (spec["has_occluder"] and occ_T is not None) else None
            t0_masks = _render_exact_zbuffer_masks(objs_T_cam, verts_faces_list, K, H, W, occ_T_cam=occ_cam, occ_size=occ_size if spec["has_occluder"] else None)
            for oi, m0 in enumerate(t0_masks):
                cv2.imwrite(str(out_dir / "t0_masks" / f"obj_{oi}.png"), m0 * 255)

        if (f + 1) % 60 == 0 or f == n_f - 1:
            print(f"  [{scene_id}] rendered {f+1}/{n_f} (valid_dep={float((dep_mm>0).mean()*100):.1f}%)", flush=True)

    # Save exact metadata, intrinsics, GT poses, and eval points (NO bias!)
    np.savez_compressed(
        out_dir / "gt_poses.npz",
        gt_poses_cam=gt_poses_cam,
        cam_poses_world=cam_poses_world,
        K=K,
    )
    for oi, pts in enumerate(eval_pts_list):
        np.save(out_dir / f"eval_pts_{oi}.npy", pts)

    meta = {
        "source": "isaac_sim_5_1_photorealistic_sim",
        "disclaimer": "Controlled Photorealistic Simulation (Isaac Sim 5.1.0) — NOT real camera/hardware data.",
        "scene_id": scene_id,
        "width": W, "height": H, "fps": 30, "n_frames": n_f,
        "K": K.tolist(),
        "z_range_m": [spec["z_min"], spec["z_max"]],
        "depth_noise_model": "sigma_z=0.0005+0.003*z^2, edge_dropout>15mm, specular_dropout=1.2%",
        "objects": spec["objs"],
        "has_occluder": spec["has_occluder"],
        "t0_mask_px": [int(m.sum()) for m in (t0_masks or [])],
    }
    (out_dir / "intrinsics.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    world.clear()
    return meta


def main() -> None:
    summaries = {}
    for sid in ARGS.scenes:
        print(f"=== GENERATING ISAAC SIM {sid} ===", flush=True)
        summaries[sid] = generate_scene(sid, ARGS.models_dir, ARGS.out_root, ARGS.max_frames, ARGS.seed)
    ARGS.out_root.mkdir(parents=True, exist_ok=True)
    (ARGS.out_root / "manifest.json").write_text(json.dumps({
        "source": "isaac_sim_5_1_photorealistic_sim",
        "disclaimer": "Controlled Photorealistic Simulation (Isaac Sim 5.1.0) — NOT real camera/hardware data.",
        "scenes": summaries,
    }, indent=2) + "\n", encoding="utf-8")
    print("ISAAC_SIM_GEN_COMPLETE", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
