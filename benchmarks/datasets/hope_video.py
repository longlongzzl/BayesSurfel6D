"""HOPE-Video dataset adapter with cm->m conversion and strict zero-GT-leakage API."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def hope_pose_cm_to_m(T_cm: np.ndarray) -> np.ndarray:
    """Convert HOPE JSON 4x4 pose matrix (translation in centimeters) to metric meters."""
    T = np.asarray(T_cm, dtype=np.float64).reshape(4, 4).copy()
    T[:3, 3] *= 0.01
    return T


def load_hope_mesh_m(obj_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load HOPE .obj mesh vertices (converted cm -> m) and triangle faces."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for line in Path(obj_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            parts = line.split()
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("f "):
            idxs = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
            for i in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[i], idxs[i + 1]])
    return np.asarray(verts, dtype=np.float64) * 0.01, np.asarray(faces, dtype=np.int32)


def render_zbuffer_masks_t0(
    objs_gt_m: dict[str, np.ndarray],
    meshes_m: dict[str, tuple[np.ndarray, np.ndarray]],
    K: np.ndarray,
    H: int,
    W: int,
    obs_depth_m: np.ndarray | None = None,
    depth_tol_m: float = 0.05,
    min_pixels: int = 150,
) -> dict[str, np.ndarray]:
    """Rasterize frame-0 object poses to mutually-occluded uint8 masks (strictly t=0 only)."""
    import cv2

    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    owner = np.full((H, W), -1, dtype=np.int32)
    names = sorted(k for k in objs_gt_m if k in meshes_m)
    K64 = np.asarray(K, dtype=np.float64)

    for oid, name in enumerate(names):
        T = objs_gt_m[name]
        verts, faces = meshes_m[name]
        if len(verts) == 0 or len(faces) == 0:
            continue
        vc = verts @ T[:3, :3].T + T[:3, 3]
        if (vc[:, 2] <= 0.05).all():
            continue
        uv = vc @ K64.T
        z = vc[:, 2].astype(np.float32)
        z_safe = np.maximum(z, 1e-4)
        px = (uv[:, 0] / z_safe)
        py = (uv[:, 1] / z_safe)

        # Render faces back-to-front by centroid depth per object, then compare against global zbuf
        fz = z[faces].mean(axis=1)
        order = np.argsort(-fz)
        obj_mask = np.zeros((H, W), dtype=np.uint8)
        obj_z = np.full((H, W), np.inf, dtype=np.float32)
        for fi in order:
            f = faces[fi]
            if (z[f] <= 0.05).any():
                continue
            pts = np.stack([px[f], py[f]], axis=1).astype(np.float32)
            x0 = max(0, int(np.floor(pts[:, 0].min())))
            x1 = min(W - 1, int(np.ceil(pts[:, 0].max())))
            y0 = max(0, int(np.floor(pts[:, 1].min())))
            y1 = min(H - 1, int(np.ceil(pts[:, 1].max())))
            if x1 < x0 or y1 < y0:
                continue
            tri_m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
            cv2.fillConvexPoly(tri_m, np.round(pts - [x0, y0]).astype(np.int32), 1)
            ys, xs = np.nonzero(tri_m)
            if ys.size == 0:
                continue
            sub_z = obj_z[y0 : y1 + 1, x0 : x1 + 1]
            tri_depth = float(fz[fi])
            upd = tri_depth < sub_z[ys, xs]
            if upd.any():
                sub_z[ys[upd], xs[upd]] = tri_depth
                obj_mask[y0 + ys[upd], x0 + xs[upd]] = 1
        take = (obj_mask > 0) & (obj_z < zbuf)
        zbuf[take] = obj_z[take]
        owner[take] = oid

    out: dict[str, np.ndarray] = {}
    for oid, name in enumerate(names):
        m = (owner == oid).astype(np.uint8)
        if obs_depth_m is not None:
            valid = (m > 0) & (obs_depth_m > 0.05)
            if int(valid.sum()) >= min_pixels:
                med_err = float(np.median(np.abs(obs_depth_m[valid] - zbuf[valid])))
                if med_err > depth_tol_m:
                    continue
        if int(m.sum()) >= min_pixels:
            out[name] = m
    return out


class HopeVideoSequence:
    """Strict causal/eval split: `get_frame_causal` NEVER exposes GT poses or post-t0 masks."""

    def __init__(self, scene_dir: str | Path, *, load_images: bool = True) -> None:
        self.scene_dir = Path(scene_dir)
        self.name = self.scene_dir.name
        self._load_images = load_images
        self.frame_ids = sorted(p.name[:-8] for p in self.scene_dir.glob("*_rgb.jpg"))
        self.num_frames = len(self.frame_ids)
        self._gt_cache: dict[int, dict[str, Any]] = {}
        self.K = self._read_intrinsics(0) if self.num_frames > 0 else np.eye(3, dtype=np.float32)

    def _read_json(self, idx: int) -> dict[str, Any]:
        if idx not in self._gt_cache:
            fid = self.frame_ids[idx]
            jp = self.scene_dir / f"{fid}.json"
            if not jp.is_file():
                jp = self.scene_dir / f"{fid}_rgb.json"
            self._gt_cache[idx] = json.loads(jp.read_text(encoding="utf-8")) if jp.is_file() else {}
        return self._gt_cache[idx]

    def _read_intrinsics(self, idx: int) -> np.ndarray:
        meta = self._read_json(idx)
        # Official HOPE-Video format: camera.intrinsics is a 3x3 matrix
        cam = meta.get("camera", {})
        intr_mat = cam.get("intrinsics")
        if isinstance(intr_mat, list) and len(intr_mat) == 3:
            return np.asarray(intr_mat, dtype=np.float32).reshape(3, 3)
        # Legacy dict format fallback
        intr = meta.get("camera_data", {}).get("intrinsics", {})
        if isinstance(intr, dict) and intr:
            return np.array([
                [float(intr["fx"]), 0.0, float(intr["cx"])],
                [0.0, float(intr["fy"]), float(intr["cy"])],
                [0.0, 0.0, 1.0],
            ], dtype=np.float32)
        return np.eye(3, dtype=np.float32)

    def get_frame_causal(self, idx: int) -> dict[str, Any]:
        """Causal observation ONLY (rgb, depth_m, K, frame_id) — zero GT pose or per-frame GT mask."""
        import cv2
        fid = self.frame_ids[idx]
        rgb_p = self.scene_dir / f"{fid}_rgb.jpg"
        dep_p = self.scene_dir / f"{fid}_depth.png"
        rgb = cv2.cvtColor(cv2.imread(str(rgb_p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if self._load_images and rgb_p.is_file() else None
        raw_d = cv2.imread(str(dep_p), cv2.IMREAD_UNCHANGED) if self._load_images and dep_p.is_file() else None
        depth_m = (raw_d.astype(np.float32) / 1000.0) if raw_d is not None else None
        return {"frame_id": idx, "rgb": rgb, "depth_m": depth_m, "K": self.K.copy()}

    def get_gt_eval_only(self, idx: int) -> dict[str, np.ndarray]:
        """Evaluation-only GT poses converted strictly from cm -> m."""
        meta = self._read_json(idx)
        out: dict[str, np.ndarray] = {}
        for obj in meta.get("objects", []):
            cls_name = str(obj["class"])
            pose_raw = obj.get("pose")
            if pose_raw is None:
                pose_raw = obj.get("pose_transform")
            if pose_raw is not None:
                out[cls_name] = hope_pose_cm_to_m(np.asarray(pose_raw, dtype=np.float64))
        return out
