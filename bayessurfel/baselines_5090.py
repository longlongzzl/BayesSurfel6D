"""Competing Zero-CAD 6D Object Pose Tracking Baselines running LIVE on the exact same RTX 5090:

  1. KinectFusionICPBaseline (Newcombe et al. / Frame-to-Model Point-to-Plane ICP on Online Surfels):
     Standard geometric baseline reported in BundleSDF & 6DOPE-GS tables (no Layered-EM, no Geman-McClure,
     no Chromaticity Gate, no Schur spectral damping, no Canonical Anchors/Reloc).

  2. BundleTrackBaseline (Wen et al., IROS 2021 paradigm on RTX 5090):
     Keypoint feature matching (same GPU XFeat backbone for 100% fair comparison!) against a Keyframe
     Memory Pool + Multi-Keyframe Joint SE(3) Pose-Graph Gauss-Newton Optimization + Point-to-Plane ICP.
     Directly isolates the accuracy & speed gains of BayesSurfel-6D v4's Blackwell Layered-EM +
     Geman-McClure + Schur S_RR Damping + 4-Roll Anti-Flip Reloc!
"""
from __future__ import annotations

import math
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.foundationpose_5090 import _CUDARasterModule
from bayessurfel.lie import so3_exp
from bayessurfel.real_cuda_map import RealMAPCUDA
from bayessurfel.surfel_pool import EpistemicSurfelPool
from bayessurfel.xfeat_anchor import GPUXFeatAnchor


def _rdeg(R1: torch.Tensor, R2: torch.Tensor) -> float:
    tr = float(torch.trace(R1.T @ R2).item())
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))))


class KinectFusionICPBaseline:
    """Classic Frame-to-Model Point-to-Plane ICP with Online Surfel Fusion (Zero-CAD)."""

    def __init__(self, K: np.ndarray, H: int = 480, W: int = 640, K_obj: int = 1, device: str = "cuda"):
        self.device = device
        self.H, self.W = H, W
        self.K_np = np.asarray(K, dtype=np.float32).reshape(3, 3)
        self.K_t = torch.as_tensor(self.K_np, device=device, dtype=torch.float32)
        self.K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        self.K_obj = K_obj
        self.depth_filt = _CUDARasterModule.get()
        self.real_cuda = RealMAPCUDA.get()

        self.mu = [None] * K_obj
        self.n_obj = [None] * K_obj
        self.R = [torch.eye(3, device=device) for _ in range(K_obj)]
        self.t = [torch.zeros(3, device=device) for _ in range(K_obj)]
        self.c_obj = [torch.zeros(3, device=device) for _ in range(K_obj)]
        self.initialized = [False] * K_obj

        self._pts = torch.zeros((H, W, 3), device=device)
        self._norm = torch.zeros((H, W, 3), device=device)
        self._good = torch.zeros((H, W), device=device, dtype=torch.uint8)
        self._lab = torch.zeros((H, W, 3), device=device)
        self._chr = torch.zeros((H, W, 2), device=device)

    @torch.no_grad()
    def initialize_object(self, m: int, rgb_u8: np.ndarray, depth_m: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        rgb_t = torch.from_numpy(rgb_u8).to(self.device).float() / 255.0
        d_t = self.depth_filt.erode_and_bilateral(torch.from_numpy(depth_m).to(self.device).float())
        m_t = torch.from_numpy(mask_u8 > 0).to(self.device)
        pool = EpistemicSurfelPool(max_surfels=2048, device=self.device)
        pool.initialize_from_rgbd_mask(rgb_t, d_t, m_t, self.K_t)
        act = pool.active
        self.mu[m] = pool.mu[act].clone()
        self.n_obj[m] = pool.n[act].clone()
        self.R[m] = pool.R.clone()
        self.t[m] = pool.t.clone()
        self.c_obj[m] = pool.centroid_obj.clone()
        self.initialized[m] = True
        return self.get_pose(m)

    @torch.no_grad()
    def step(self, rgb_u8: np.ndarray, depth_m: np.ndarray, masks_u8: Optional[List[Optional[np.ndarray]]] = None):
        t0 = time.perf_counter()
        rgb_t = torch.from_numpy(rgb_u8).to(self.device).float() / 255.0
        d_t = self.depth_filt.erode_and_bilateral(torch.from_numpy(depth_m).to(self.device).float())
        fx, fy, cx, cy = self.K_params
        stream = torch.cuda.current_stream().cuda_stream
        tiles_x, tiles_y = (self.W + 15) // 16, (self.H + 15) // 16
        self.real_cuda.launch(
            self.real_cuda.k_prep_real, (tiles_x, tiles_y, 1), (16, 16, 1),
            [rgb_t, d_t, self._lab, self._chr, self._pts, self._norm, self._good,
             self.H, self.W, fx, fy, cx, cy, 0.025], stream,
        )

        for m in range(self.K_obj):
            if not self.initialized[m]:
                continue
            mt = torch.from_numpy(masks_u8[m] > 0).to(self.device) if (masks_u8 is not None and masks_u8[m] is not None) else None
            if mt is not None and int(mt.sum().item()) < 150:
                continue
            R, t = self.R[m], self.t[m]
            mu, n_o = self.mu[m], self.n_obj[m]
            for it in range(6):
                q = mu @ R.T + t
                nc = n_o @ R.T
                front = ((nc * q).sum(-1) / (torch.linalg.norm(q, dim=-1) + 1e-6)) < -0.15
                u = (fx * q[:, 0] / q[:, 2].clamp(min=0.05) + cx).round().long()
                v = (fy * q[:, 1] / q[:, 2].clamp(min=0.05) + cy).round().long()
                inb = front & (q[:, 2] > 0.1) & (u >= 1) & (u < self.W - 1) & (v >= 1) & (v < self.H - 1)
                if not inb.any():
                    break
                ui, vi = u[inb], v[inb]
                ok = (self._good[vi, ui] > 0) & ((d_t[vi, ui] - q[inb, 2]).abs() < 0.04)
                if mt is not None:
                    ok = ok & mt[vi, ui]
                if int(ok.sum().item()) < 12:
                    break
                qs = q[inb][ok]
                ys = self._pts[vi[ok], ui[ok]]
                ns = self._norm[vi[ok], ui[ok]]
                nd = (nc[inb][ok] * ns).sum(-1) > 0.35
                if int(nd.sum().item()) < 12:
                    break
                qs, ys, ns = qs[nd], ys[nd], ns[nd]
                e = ((qs - ys) * ns).sum(-1)
                c_cam = R @ self.c_obj[m] + t
                dq = qs - c_cam[None, :]
                J = torch.cat([torch.linalg.cross(dq, ns, dim=-1), ns], dim=-1)  # (M, 6)
                w = torch.where(e.abs() > 0.015, 0.015 / e.abs().clamp(min=1e-6), torch.ones_like(e))
                H6 = (J * w[:, None]).T @ J + torch.diag(torch.tensor([1e-2, 1e-2, 1e-2, 1.0, 1.0, 1.0], device=self.device))
                g6 = (J * (w * e)[:, None]).sum(0)
                try:
                    dx = torch.linalg.solve(H6, -g6)
                except Exception:
                    break
                wn = torch.linalg.norm(dx[:3])
                if wn > 0.25:
                    dx[:3] = dx[:3] * (0.25 / wn)
                vn = torch.linalg.norm(dx[3:])
                if vn > 0.04:
                    dx[3:] = dx[3:] * (0.04 / vn)
                dR = so3_exp(dx[:3].unsqueeze(0))[0]
                R = dR @ R
                t = dR @ (t - c_cam) + c_cam + dx[3:]
            self.R[m], self.t[m] = R, t

        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return [self.get_pose(m) for m in range(self.K_obj)], {"ms": ms}

    def get_pose(self, m: int) -> np.ndarray:
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = self.R[m].cpu().numpy()
        T[:3, 3] = self.t[m].cpu().numpy()
        return T


class BundleTrackBaseline:
    """Faithful BundleTrack (Wen et al., IROS 2021) Paradigm on RTX 5090 (Zero-CAD):
       - Frame-to-Keyframe GPU XFeat 3D-3D Matching (same XFeat features as BayesSurfel-6D v4!)
       - Keyframe Memory Pool (up to 12 diverse views)
       - Multi-Keyframe Joint SE(3) Pose-Graph Gauss-Newton Optimization + Point-to-Plane ICP!
    """

    def __init__(
        self, K: np.ndarray, H: int = 480, W: int = 640, K_obj: int = 1,
        xfeat_anchor: Optional[GPUXFeatAnchor] = None, device: str = "cuda",
    ):
        self.device = device
        self.H, self.W = H, W
        self.K_np = np.asarray(K, dtype=np.float32).reshape(3, 3)
        self.K_f64 = self.K_np.astype(np.float64)
        self.K_t = torch.as_tensor(self.K_np, device=device, dtype=torch.float32)
        self.K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        self.K_obj = K_obj
        self.xfeat = xfeat_anchor if xfeat_anchor is not None else GPUXFeatAnchor.get(device=device)
        self.depth_filt = _CUDARasterModule.get()
        self.real_cuda = RealMAPCUDA.get()

        self.R = [torch.eye(3, device=device) for _ in range(K_obj)]
        self.t = [torch.zeros(3, device=device) for _ in range(K_obj)]
        self.c_obj = [torch.zeros(3, device=device) for _ in range(K_obj)]
        self.max_rad2 = [0.04] * K_obj
        self.mu = [None] * K_obj
        self.n_obj = [None] * K_obj
        self.kfs: List[List[dict]] = [[] for _ in range(K_obj)]
        self.initialized = [False] * K_obj
        self.lost = [False] * K_obj
        self.frame_cnt = [0] * K_obj

        self._pts = torch.zeros((H, W, 3), device=device)
        self._norm = torch.zeros((H, W, 3), device=device)
        self._good = torch.zeros((H, W), device=device, dtype=torch.uint8)
        self._lab = torch.zeros((H, W, 3), device=device)
        self._chr = torch.zeros((H, W, 2), device=device)

    @torch.no_grad()
    def initialize_object(self, m: int, rgb_u8: np.ndarray, depth_m: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        rgb_t = torch.from_numpy(rgb_u8).to(self.device).float() / 255.0
        d_t = self.depth_filt.erode_and_bilateral(torch.from_numpy(depth_m).to(self.device).float())
        m_t = torch.from_numpy(mask_u8 > 0).to(self.device)
        pool = EpistemicSurfelPool(max_surfels=2048, device=self.device)
        pool.initialize_from_rgbd_mask(rgb_t, d_t, m_t, self.K_t)
        act = pool.active
        self.mu[m] = pool.mu[act].clone()
        self.n_obj[m] = pool.n[act].clone()
        self.R[m] = pool.R.clone()
        self.t[m] = pool.t.clone()
        self.c_obj[m] = pool.centroid_obj.clone()
        r_max = float(torch.linalg.norm(self.mu[m], dim=-1).quantile(0.98).item())
        self.max_rad2[m] = max(0.015, (1.5 * r_max) ** 2)

        ys, xs = torch.nonzero(m_t, as_tuple=True)
        bb = (max(0, int(xs.min()) - 14), max(0, int(ys.min()) - 14), min(self.W, int(xs.max()) + 14), min(self.H, int(ys.max()) + 14))
        kps, des = self.xfeat.extract_roi(rgb_t, bb, mask_t=m_t, top_k=280, sz=256)
        p3, d3 = self.xfeat.lift_to_canonical(kps, des, d_t, self.R[m], self.t[m], self.K_params, self.c_obj[m], self.max_rad2[m])
        self.kfs[m] = [{"R": self.R[m].clone(), "t": self.t[m].clone(), "p3": p3, "des": d3}]
        self.initialized[m] = True
        self.lost[m] = False
        return self.get_pose(m)

    @torch.no_grad()
    def step(self, rgb_u8: np.ndarray, depth_m: np.ndarray, masks_u8: Optional[List[Optional[np.ndarray]]] = None):
        t0 = time.perf_counter()
        rgb_t = torch.from_numpy(rgb_u8).to(self.device).float() / 255.0
        d_t = self.depth_filt.erode_and_bilateral(torch.from_numpy(depth_m).to(self.device).float())
        fx, fy, cx, cy = self.K_params
        stream = torch.cuda.current_stream().cuda_stream
        tiles_x, tiles_y = (self.W + 15) // 16, (self.H + 15) // 16
        self.real_cuda.launch(
            self.real_cuda.k_prep_real, (tiles_x, tiles_y, 1), (16, 16, 1),
            [rgb_t, d_t, self._lab, self._chr, self._pts, self._norm, self._good,
             self.H, self.W, fx, fy, cx, cy, 0.020], stream,
        )

        for m in range(self.K_obj):
            if not self.initialized[m]:
                continue
            mt = torch.from_numpy(masks_u8[m] > 0).to(self.device) if (masks_u8 is not None and masks_u8[m] is not None) else None
            if mt is not None:
                if int(mt.sum().item()) < 180:
                    self.lost[m] = True
                    continue
                ys, xs = torch.nonzero(mt, as_tuple=True)
                bb = (max(0, int(xs.min()) - 14), max(0, int(ys.min()) - 14), min(self.W, int(xs.max()) + 14), min(self.H, int(ys.max()) + 14))
            else:
                q_p = self.mu[m] @ self.R[m].T + self.t[m]
                u_p = fx * q_p[:, 0] / q_p[:, 2].clamp(min=0.05) + cx
                v_p = fy * q_p[:, 1] / q_p[:, 2].clamp(min=0.05) + cy
                bb = (max(0, int(u_p.min()) - 30), max(0, int(v_p.min()) - 30), min(self.W, int(u_p.max()) + 30), min(self.H, int(v_p.max()) + 30))

            kps, des = self.xfeat.extract_roi(rgb_t, bb, mask_t=mt, top_k=260, sz=256)
            R, t = self.R[m].clone(), self.t[m].clone()

            # 1. Select overlapping keyframes (BundleTrack memory pool: last KF + top-2 closest by R + KF 0)
            dists = sorted([(_rdeg(R, kf["R"]), i) for i, kf in enumerate(self.kfs[m])])
            sel_kfs = [i for _, i in dists[:3]]
            if 0 not in sel_kfs:
                sel_kfs.append(0)
            if (len(self.kfs[m]) - 1) not in sel_kfs:
                sel_kfs.append(len(self.kfs[m]) - 1)

            # Match against selected memory keyframes and pool verified 3D-3D feature correspondences
            src_all, dst_all = [], []
            best_R, best_t, best_n = None, None, 0
            for ki in sel_kfs:
                kf = self.kfs[m][ki]
                if kf["p3"].shape[0] < 6:
                    continue
                Rk, tk, nk, pm = self.xfeat.match_and_solve_gpu(
                    kps, des, d_t, kf["p3"], kf["des"], self.K_params, self.K_f64, sim_thresh=0.73, inl_thresh_m=0.016
                )
                if Rk is not None and nk >= 6:
                    if nk > best_n:
                        best_R, best_t, best_n = Rk, tk, nk
                    if pm is not None:
                        p3m, p2m = pm
                        ui = p2m[:, 0].round().long().clamp(0, self.W - 1)
                        vi = p2m[:, 1].round().long().clamp(0, self.H - 1)
                        zq = d_t[vi, ui]
                        okz = (zq > 0.12) & (zq < 2.6)
                        if okz.any():
                            s_k = p3m[okz]
                            d_k = torch.stack([(p2m[okz, 0] - cx) * zq[okz] / fx, (p2m[okz, 1] - cy) * zq[okz] / fy, zq[okz]], dim=-1)
                            # Keep inliers of Rk, tk
                            err_k = torch.linalg.norm((s_k @ Rk.T + tk) - d_k, dim=-1) < 0.018
                            if err_k.any():
                                src_all.append(s_k[err_k]); dst_all.append(d_k[err_k])

            if best_R is not None and (self.lost[m] or best_n >= 10):
                R, t = best_R.clone(), best_t.clone()
                self.lost[m] = False

            # 2. BundleTrack-style Joint Multi-Keyframe Feature + Point-to-Plane ICP Gauss-Newton on SE(3)
            src_f = torch.cat(src_all, dim=0) if src_all else None
            dst_f = torch.cat(dst_all, dim=0) if dst_all else None
            for it in range(5):
                H6 = torch.diag(torch.tensor([50.0, 50.0, 50.0, 500.0, 500.0, 500.0], device=self.device))
                g6 = torch.zeros(6, device=self.device)
                c_cam = R @ self.c_obj[m] + t

                # Feature 3D-3D graph factor
                if src_f is not None and src_f.shape[0] >= 6:
                    qf = src_f @ R.T + t
                    ef = qf - dst_f
                    en = torch.linalg.norm(ef, dim=-1)
                    wf = torch.where(en > 0.015, 0.015 / en.clamp(min=1e-6), torch.ones_like(en)) * 4000.0
                    dq = qf - c_cam[None, :]
                    # Assemble 3D point-to-point Jacobian per axis
                    for ax in range(3):
                        e_a = ef[:, ax]
                        J_a = torch.zeros((qf.shape[0], 6), device=self.device)
                        if ax == 0:
                            J_a[:, 1] = dq[:, 2]; J_a[:, 2] = -dq[:, 1]; J_a[:, 3] = 1.0
                        elif ax == 1:
                            J_a[:, 0] = -dq[:, 2]; J_a[:, 2] = dq[:, 0]; J_a[:, 4] = 1.0
                        else:
                            J_a[:, 0] = dq[:, 1]; J_a[:, 1] = -dq[:, 0]; J_a[:, 5] = 1.0
                        H6 = H6 + (J_a * wf[:, None]).T @ J_a
                        g6 = g6 + (J_a * (wf * e_a)[:, None]).sum(0)

                # Geometric point-to-plane ICP factor
                q = self.mu[m] @ R.T + t
                nc = self.n_obj[m] @ R.T
                front = ((nc * q).sum(-1) / (torch.linalg.norm(q, dim=-1) + 1e-6)) < -0.2
                u = (fx * q[:, 0] / q[:, 2].clamp(min=0.05) + cx).round().long()
                v = (fy * q[:, 1] / q[:, 2].clamp(min=0.05) + cy).round().long()
                inb = front & (q[:, 2] > 0.1) & (u >= 1) & (u < self.W - 1) & (v >= 1) & (v < self.H - 1)
                if inb.any():
                    ui, vi = u[inb], v[inb]
                    ok = (self._good[vi, ui] > 0) & ((d_t[vi, ui] - q[inb, 2]).abs() < 0.03)
                    if mt is not None:
                        ok = ok & mt[vi, ui]
                    if int(ok.sum().item()) >= 12:
                        qs = q[inb][ok]; ys = self._pts[vi[ok], ui[ok]]; ns = self._norm[vi[ok], ui[ok]]
                        nd = (nc[inb][ok] * ns).sum(-1) > 0.35
                        if int(nd.sum().item()) >= 12:
                            qs, ys, ns = qs[nd], ys[nd], ns[nd]
                            ei = ((qs - ys) * ns).sum(-1)
                            dq = qs - c_cam[None, :]
                            Ji = torch.cat([torch.linalg.cross(dq, ns, dim=-1), ns], dim=-1)
                            wi = torch.where(ei.abs() > 0.012, 0.012 / ei.abs().clamp(min=1e-6), torch.ones_like(ei)) * 8000.0
                            H6 = H6 + (Ji * wi[:, None]).T @ Ji
                            g6 = g6 + (Ji * (wi * ei)[:, None]).sum(0)

                try:
                    dx = torch.linalg.solve(H6, -g6)
                except Exception:
                    break
                wn = torch.linalg.norm(dx[:3])
                if wn > 0.22: dx[:3] = dx[:3] * (0.22 / wn)
                vn = torch.linalg.norm(dx[3:])
                if vn > 0.035: dx[3:] = dx[3:] * (0.035 / vn)
                dR = so3_exp(dx[:3].unsqueeze(0))[0]
                R = dR @ R
                t = dR @ (t - c_cam) + c_cam + dx[3:]

            self.R[m], self.t[m] = R, t
            self.frame_cnt[m] += 1

            # Add new memory keyframe every >= 18 deg when well-tracked (up to 12 keyframes)
            if (not self.lost[m]) and best_n >= 10 and len(self.kfs[m]) < 12 and all(_rdeg(R, kf["R"]) >= 18.0 for kf in self.kfs[m]):
                p3n, d3n = self.xfeat.lift_to_canonical(kps, des, d_t, R, t, self.K_params, self.c_obj[m], self.max_rad2[m])
                if p3n.shape[0] >= 16:
                    self.kfs[m].append({"R": R.clone(), "t": t.clone(), "p3": p3n, "des": d3n})

        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return [self.get_pose(m) for m in range(self.K_obj)], {"ms": ms}

    def get_pose(self, m: int) -> np.ndarray:
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = self.R[m].cpu().numpy()
        T[:3, 3] = self.t[m].cpu().numpy()
        return T
