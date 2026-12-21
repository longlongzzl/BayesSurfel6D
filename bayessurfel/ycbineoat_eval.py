"""Official YCBInEOAT (Wen et al., IROS 2020 / BundleTrack / BundleSDF / FoundationPose / 6DOPE-GS / Point2Pose)
Real Robotic End-of-Arm-Tooling Manipulation Sequence Reader!

Handles BOTH:
  - Full Rutgers YCBInEOAT sequences (rgb/, depth/, depth_filled/, annotated_poses/, masks/, cam_K.txt)
  - Official FoundationPose demo sequence YCBInEOAT_demo/mustard0 (rgb/, depth/, masks/, mesh/, cam_K.txt)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import trimesh


YCBINEOAT_OBJ_MAP = {
    "bleach0": "021_bleach_cleanser",
    "bleach_hard_00_03_chaitanya": "021_bleach_cleanser",
    "cracker_box_reorient": "003_cracker_box",
    "cracker_box_yalehand0": "003_cracker_box",
    "mustard0": "006_mustard_bottle",
    "mustard_easy_00_02": "006_mustard_bottle",
    "sugar_box1": "004_sugar_box",
    "sugar_box_yalehand0": "004_sugar_box",
    "tomato_soup_can_yalehand0": "005_tomato_soup_can",
}


_MESH_EVAL_CACHE: dict = {}


class YCBInEOATSequence:
    def __init__(self, seq_dir: str, models_dir: str):
        self.seq_dir = Path(seq_dir)
        self.models_dir = Path(models_dir)
        self.name = self.seq_dir.name
        self.obj_name = YCBINEOAT_OBJ_MAP.get(self.name, "006_mustard_bottle")

        # Intrinsics
        k_path = self.seq_dir / "cam_K.txt"
        if k_path.exists():
            self.K = np.loadtxt(str(k_path), dtype=np.float32).reshape(3, 3)
        else:
            # Official Rutgers YCBInEOAT Kinect/RealSense default intrinsics (from NVlabs FoundationPose datareader)
            self.K = np.array([[319.582, 0.0, 320.215], [0.0, 417.119, 244.349], [0.0, 0.0, 1.0]], dtype=np.float32)

        rgb_files = sorted((self.seq_dir / "rgb").glob("*.png"))
        if not rgb_files:
            rgb_files = sorted((self.seq_dir / "rgb").glob("*.jpg"))
        self.frame_ids = [p.stem for p in rgb_files]
        self.rgb_ext = rgb_files[0].suffix if rgb_files else ".png"
        self.num_frames = len(self.frame_ids)

        # Depth directory (prefer depth_filled if present, else depth)
        self.depth_dir = self.seq_dir / "depth_filled"
        if not self.depth_dir.is_dir() or len(list(self.depth_dir.glob("*.png"))) < self.num_frames // 2:
            self.depth_dir = self.seq_dir / "depth"
        # Keep only frames that have BOTH rgb and depth files present
        self.frame_ids = [fid for fid in self.frame_ids if (self.depth_dir / f"{fid}.png").exists()]
        self.num_frames = len(self.frame_ids)

        # Optional per-frame GT annotated poses
        self.gt_poses: List[Optional[np.ndarray]] = [None] * self.num_frames
        self.has_gt = False
        pose_dir = self.seq_dir / "annotated_poses"
        if pose_dir.is_dir():
            seq_txts = sorted(pose_dir.glob("*.txt"))
            for i, fid in enumerate(self.frame_ids):
                pp = pose_dir / f"{fid}.txt"
                if pp.exists():
                    self.gt_poses[i] = np.loadtxt(str(pp), dtype=np.float32).reshape(4, 4)
                    self.has_gt = True
                elif len(seq_txts) == self.num_frames:
                    self.gt_poses[i] = np.loadtxt(str(seq_txts[i]), dtype=np.float32).reshape(4, 4)
                    self.has_gt = True

        # Optional masks (official Rutgers YCBInEOAT uses gt_mask/ + init_mask.png)
        self.mask_dir = self.seq_dir / "gt_mask"
        if not self.mask_dir.is_dir():
            self.mask_dir = self.seq_dir / "masks"
        if not self.mask_dir.is_dir():
            self.mask_dir = self.seq_dir / "masks_xmem"
        self.init_mask_path = self.seq_dir / "init_mask.png"

        # Mesh path (local mesh/ first, then models_dir)
        cand_meshes = [
            self.seq_dir / "mesh" / "textured_simple.obj",
            self.models_dir / self.obj_name / "textured_simple.obj",
            self.models_dir / self.obj_name / "textured.obj",
        ]
        self.mesh_path = next(str(p) for p in cand_meshes if p.exists())
        cached = _MESH_EVAL_CACHE.get(self.mesh_path)
        if cached is None:
            mesh = trimesh.load(self.mesh_path, force="mesh")
            pts, _ = trimesh.sample.sample_surface(mesh, 2048, seed=42)
            cached = (
                pts.astype(np.float32),
                mesh.bounds[0].astype(np.float32),
                mesh.bounds[1].astype(np.float32),
            )
            _MESH_EVAL_CACHE[self.mesh_path] = cached
        self.model_pts = cached[0].copy()
        self.bmin = cached[1].copy()
        self.bmax = cached[2].copy()

    def get_rgb(self, idx: int) -> np.ndarray:
        fid = self.frame_ids[idx]
        bgr = cv2.imread(str(self.seq_dir / "rgb" / f"{fid}{self.rgb_ext}"), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def get_depth(self, idx: int) -> np.ndarray:
        fid = self.frame_ids[idx]
        raw = cv2.imread(str(self.depth_dir / f"{fid}.png"), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return np.zeros((480, 640), dtype=np.float32)
        d = raw.astype(np.float32) / 1000.0
        d[(d < 0.10) | (d > 3.5)] = 0.0
        return d

    def get_mask(self, idx: int) -> Optional[np.ndarray]:
        fid = self.frame_ids[idx]
        if self.mask_dir.is_dir():
            mp = self.mask_dir / f"{fid}.png"
            if mp.exists():
                m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
                if m is not None:
                    if m.ndim == 3: m = m[..., 0]
                    return (m > 0).astype(np.uint8)
        if idx == 0 and self.init_mask_path.exists():
            m = cv2.imread(str(self.init_mask_path), cv2.IMREAD_UNCHANGED)
            if m is not None:
                if m.ndim == 3: m = m[..., 0]
                return (m > 0).astype(np.uint8)
        return None
