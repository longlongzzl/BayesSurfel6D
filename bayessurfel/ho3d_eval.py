"""Official HO3D-v3 (Hampali et al., CVPR 2020 / BundleSDF / FoundationPose) Reader & Evaluator."""
from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import trimesh

from bayessurfel.foundationpose_5090 import _CUDARasterModule


GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
HO3D_DEPTH_SCALE = 0.00012498664727900177


class HO3DSequence:
    def __init__(self, seq_dir: str, models_dir: str):
        self.seq_dir = Path(seq_dir)
        self.models_dir = Path(models_dir)
        self.name = self.seq_dir.name

        rgb_files = sorted((self.seq_dir / "rgb").glob("*.jpg"))
        if not rgb_files:
            rgb_files = sorted((self.seq_dir / "rgb").glob("*.png"))
        self.frame_ids = [p.stem for p in rgb_files]
        self.rgb_ext = rgb_files[0].suffix if rgb_files else ".jpg"
        self.num_frames = len(self.frame_ids)

        # Load first valid annotation to get K and objName
        self.K = None
        self.obj_name = None
        self.valid_gt = np.zeros(self.num_frames, dtype=bool)
        self.gt_poses = [None] * self.num_frames

        for i, fid in enumerate(self.frame_ids):
            mp = self.seq_dir / "meta" / f"{fid}.pkl"
            if not mp.exists():
                continue
            with open(mp, "rb") as f:
                anno = pickle.load(f)
            if anno.get("objRot") is None or anno.get("objTrans") is None:
                continue
            if self.K is None:
                self.K = np.asarray(anno["camMat"], dtype=np.float32).reshape(3, 3)
                self.obj_name = str(anno["objName"])
            R_gl, _ = cv2.Rodrigues(np.asarray(anno["objRot"], dtype=np.float32).reshape(3))
            t_gl = np.asarray(anno["objTrans"], dtype=np.float32).reshape(3)
            T_gl = np.eye(4, dtype=np.float32)
            T_gl[:3, :3] = R_gl
            T_gl[:3, 3] = t_gl
            self.gt_poses[i] = GL_TO_CV @ T_gl
            self.valid_gt[i] = True

        self.mesh_path = str(self.models_dir / self.obj_name / "textured_simple.obj")
        mesh = trimesh.load(self.mesh_path, force="mesh")
        self.model_pts = np.asarray(mesh.vertices, dtype=np.float32)

    def get_rgb(self, idx: int) -> np.ndarray:
        fid = self.frame_ids[idx]
        bgr = cv2.imread(str(self.seq_dir / "rgb" / f"{fid}{self.rgb_ext}"), cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def get_depth(self, idx: int) -> np.ndarray:
        fid = self.frame_ids[idx]
        bgr = cv2.imread(str(self.seq_dir / "depth" / f"{fid}.png"), cv2.IMREAD_COLOR)
        dpt = (bgr[:, :, 2].astype(np.float32) + bgr[:, :, 1].astype(np.float32) * 256.0) * HO3D_DEPTH_SCALE
        dpt[(dpt < 0.10) | (dpt > 3.0)] = 0.0
        return dpt

    def get_init_mask(self, idx: int, fp_runner) -> np.ndarray:
        """Obtain Frame-0 object silhouette mask (strictly for Frame-0 initialization, matching BundleSDF/Point2Pose)."""
        d = self.get_depth(idx)
        H, W = d.shape
        T = self.gt_poses[idx]
        obj = fp_runner.prepare_object(self.mesh_path)
        Tc = T @ obj["tf_from_center"]
        tf_id = torch.eye(3, device="cuda", dtype=torch.float32).unsqueeze(0)
        _, xyz_r = fp_runner.rast.render_crops(obj, torch.as_tensor(Tc[None], device="cuda"), self.K, tf_id, H, W)
        z_r = xyz_r[0, 2].cpu().numpy()
        # Only keep pixels where rendered mesh is visible and depth matches within 3 cm (excludes occluding fingers at t=0!)
        mask = (z_r > 0.08) & (d > 0.08) & (np.abs(d - z_r) < 0.03)
        return mask.astype(np.uint8)
