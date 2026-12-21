"""Zero-CAD Zero-Drift Multi-Object Real-World BayesSurfel-6D v4 Tracker (RTX 5090 Blackwell sm_120).

Two-Factor Canonical-Anchored Bayesian EM with 100%-GPU XFeat 4-Roll Anchoring:
  1. Fused Blackwell sm_120 RealMAPCUDA v3 Solver (Zero CPU-GPU sync across 8 iters!):
     - Redescending Geman-McClure Symmetric-Normal Depth M-Step + Mask-Interior Guard + Chromaticity Gate
     - Brightness-Gated Illumination-Invariant Canonical Chromaticity Alignment (rn, gn)
     - Occlusion-Verified 2D/3D Flow (cached ROI-eroded prev_mask + prev_depth gated)
     - True-Background-Only Outer-SDF Silhouette Barrier (strictly z_obs > z_surfel + 4.5 cm)
     - Anisotropic Spectral-Floor Schur-Complement Damping on S_RR
     - Unified Calibrated Canonical Anchor Prior (R_anc, t_anc, w_anc) solved jointly in 6x6 Cholesky
  2. 100%-GPU XFeat (CVPR 2024) + 384-D DINOv2 360-deg Verified Canonical Keyframe Bank:
     - Immutable Frame-0 Anchor (~200-240 GPU XFeat 3D landmarks) + clean novel-view minting (up to 14 views)
     - Periodic (~6-frame) 100%-GPU XFeat Kabsch-RANSAC Anchor Factor (KF 0 priority + periodic 4-roll rescue!)
  3. Anti-Flip 4-Roll GPU XFeat + DINOv2 Multi-Cue Relocalization:
     - Single batched (4, 3, 224, 224) GPU XFeat forward pass across [0, 90, 180, 270 deg] (~3.1 ms)
     - Jointly scored by Tight Depth Inliers + Canonical Chromaticity + DINOv2 Cosine + GPU XFeat 2D Reprojection
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from bayessurfel.async_semantics import AsyncDINOv2Stream
from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.foundationpose_5090 import _CUDARasterModule
from bayessurfel.layered_em import estimate_bg_halo_stats
from bayessurfel.real_cuda_map import RealMAPCUDA
from bayessurfel.surfel_pool import (
    EpistemicSurfelPool,
    build_init_geometry_plan,
    estimate_depth_normals_and_edges,
    rgb_to_lab_approx,
)
from bayessurfel.xfeat_anchor import GPUXFeatAnchor, inplane_twist_rad


def _rot_geodesic_deg(R1: torch.Tensor, R2: torch.Tensor) -> float:
    tr = float(torch.trace(R1.T @ R2).item())
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5)))))


def _rgb_to_chroma(rgb: torch.Tensor) -> torch.Tensor:
    inv_s = 1.0 / (rgb[..., 0] + rgb[..., 1] + rgb[..., 2] + 0.10)
    return torch.stack([rgb[..., 0] * inv_s, rgb[..., 1] * inv_s], dim=-1)


class RealWorldBayesSurfelTracker:
    def __init__(
        self,
        K: np.ndarray,
        H: int = 480,
        W: int = 640,
        K_obj: int = 1,
        max_surfels: int = 4096,
        filter_depth: bool = True,
        use_masks_after_init: bool = True,
        w_reproj: float = 0.38,
        w_pt3d: float = 0.42,
        w_sil: float = 0.025,
        w_chroma: float = 0.35,
        chroma_gate_sig: float = 0.14,
        lam_rot: float = 3000.0,       # spectral floor for S_RR
        lam_trans: float = 18000.0,    # spectral floor for H_tt
        lam_rot_min: float = 280.0,
        lam_trans_min: float = 2000.0,
        anchor_interval: int = 10,
        dino_stream: Optional[AsyncDINOv2Stream] = None,
        cuda_engine: Optional[FusedBayesSurfelCUDA] = None,
        xfeat_anchor: Optional[GPUXFeatAnchor] = None,
        use_dino: bool = True,
        device: str = "cuda",
    ):
        if not (1 <= int(K_obj) <= 5):
            raise ValueError(f"K_obj must be in [1, 5] for frozen E-step kernels, got {K_obj}")
        self.device = device
        self.H, self.W = H, W
        self.K_np = np.asarray(K, dtype=np.float32).reshape(3, 3)
        self.K_f64 = self.K_np.astype(np.float64)
        self.K_t = torch.as_tensor(self.K_np, device=device, dtype=torch.float32)
        self.K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        self.K_obj = int(K_obj)
        self.N = max_surfels
        self.filter_depth = filter_depth
        self.use_masks_after_init = use_masks_after_init
        self.w_reproj = w_reproj
        self.w_pt3d = w_pt3d
        self.w_sil = w_sil
        self.w_chroma = w_chroma
        self.chroma_gate_sig = chroma_gate_sig
        self.lam_rot_floor = lam_rot
        self.lam_trans_floor = lam_trans
        self.lam_rot_min = lam_rot_min
        self.lam_trans_min = lam_trans_min
        self.anchor_interval = anchor_interval

        self.engine = cuda_engine if cuda_engine is not None else FusedBayesSurfelCUDA()
        self.real_cuda = RealMAPCUDA.get()
        self.dino = (dino_stream if dino_stream is not None else AsyncDINOv2Stream(device=device)) if use_dino else None
        self.xfeat = xfeat_anchor if xfeat_anchor is not None else GPUXFeatAnchor.get(device=device)
        self.depth_filt = _CUDARasterModule.get() if filter_depth else None

        self._k3 = np.ones((3, 3), np.uint8)

        self.bufs = self.engine.alloc_workspace(K_obj, max_surfels, H, W, device=device)
        self.reloc_bufs = self.engine.alloc_workspace(1, max_surfels, H, W, device=device)
        self.chroma_img = torch.zeros((H, W, 2), device=device, dtype=torch.float32)
        self.reloc_chroma_img = torch.zeros((H, W, 2), device=device, dtype=torch.float32)

        # Pre-allocated static GPU buffers (double-buffered prev_depth_gpu for zero-aliasing frame rollback!)
        self._rgb_u8_gpu = torch.empty((H, W, 3), device=device, dtype=torch.uint8)
        self._rgb_f_gpu = torch.empty((H, W, 3), device=device, dtype=torch.float32)
        self._d_raw_gpu = torch.empty((H, W), device=device, dtype=torch.float32)
        self._prev_depth_bufs = [
            torch.zeros((H, W), device=device, dtype=torch.float32),
            torch.zeros((H, W), device=device, dtype=torch.float32),
        ]
        self._prev_depth_slot: int = 0
        self.prev_depth_gpu = self._prev_depth_bufs[0]
        self._has_prev_depth = False
        self.prev_masks_er: List[Optional[np.ndarray]] = [None] * K_obj
        self._cur_masks_er: List[Optional[np.ndarray]] = [None] * K_obj
        self.prev_mask_step: List[int] = [-10] * K_obj
        self._camera_step: int = 0
        self.obj_state: List[str] = ["ABSENT"] * K_obj  # "VISIBLE" | "ABSENT" | "UNSAMPLED"
        self.mask_valid_buf = torch.zeros((K_obj,), device=device, dtype=torch.uint8)
        self._mask_valid_py: List[bool] = [False] * K_obj
        self._pending_life_ctx: Optional[dict] = None
        self._last_prep_done: bool = False
        self.last_lifecycle_maint: List[bool] = [False] * K_obj

        # SoA GPU buffers across K_obj objects
        self.mu = torch.zeros((K_obj, max_surfels, 3), device=device, dtype=torch.float32)
        self.n_obj = torch.zeros((K_obj, max_surfels, 3), device=device, dtype=torch.float32)
        self.scale = torch.zeros((K_obj, max_surfels, 2), device=device, dtype=torch.float32)
        self.area = torch.zeros((K_obj, max_surfels), device=device, dtype=torch.float32)
        self.tau = torch.zeros((K_obj, max_surfels), device=device, dtype=torch.float32)
        self.log_odds = torch.zeros((K_obj, max_surfels), device=device, dtype=torch.float32)
        self.active = torch.zeros((K_obj, max_surfels), device=device, dtype=torch.uint8)
        self.is_prior = torch.zeros((K_obj, max_surfels), device=device, dtype=torch.uint8)
        self.ghost_strikes = torch.zeros((K_obj, max_surfels), device=device, dtype=torch.int32)
        self.surfel_rgb = torch.zeros((K_obj, max_surfels, 3), device=device, dtype=torch.float32)
        self.surfel_chroma = torch.zeros((K_obj, max_surfels, 2), device=device, dtype=torch.float32)
        self.surfel_lum = torch.zeros((K_obj, max_surfels), device=device, dtype=torch.float32)
        self.dino_feat = torch.zeros((K_obj, max_surfels, 384), device=device, dtype=torch.float16)
        self.dino_valid = torch.zeros((K_obj, max_surfels), device=device, dtype=torch.bool)

        self.R_all = torch.eye(3, device=device, dtype=torch.float32).reshape(1, 9).repeat(K_obj, 1).contiguous()
        self.t_all = torch.zeros((K_obj, 3), device=device, dtype=torch.float32)
        self.R_prev = self.R_all.clone()
        self.t_prev = self.t_all.clone()
        self.R_anc = self.R_all.clone()
        self.t_anc = self.t_all.clone()
        self.w_anc = torch.zeros((K_obj, 2), device=device, dtype=torch.float32)

        self.c_obj = torch.zeros((K_obj, 3), device=device, dtype=torch.float32)
        self.s_metric = torch.full((K_obj,), 0.005, device=device, dtype=torch.float32)
        self.max_rad2 = torch.full((K_obj,), 0.04, device=device, dtype=torch.float32)
        self.obj_rad: List[float] = [0.05] * K_obj
        self.gammas = torch.ones((K_obj,), device=device, dtype=torch.float32)
        self.hist_obj = torch.zeros((K_obj, 2048), device=device, dtype=torch.float32)

        # Flow & SDF GPU buffers
        self.flow_mu = torch.zeros((K_obj, 256, 3), device=device, dtype=torch.float32)
        self.flow_uv = torch.zeros((K_obj, 256, 2), device=device, dtype=torch.float32)
        self.flow_p3d = torch.zeros((K_obj, 256, 3), device=device, dtype=torch.float32)
        self.flow_p3ok = torch.zeros((K_obj, 256), device=device, dtype=torch.uint8)
        self.flow_cnt = torch.zeros((K_obj,), device=device, dtype=torch.int32)
        # Deterministic spatial-spread hash in (0.5, 1.5) for zero-sync fixed-shape topk flow selection!
        self._flow_hash = (0.5 + ((torch.arange(max_surfels, device=device, dtype=torch.int64) * 2654435761) & 0xFFFF).float() / 65536.0).contiguous()
        self.sdf_d = torch.zeros((K_obj, H, W), device=device, dtype=torch.float32)
        self.sdf_gx = torch.zeros((K_obj, H, W), device=device, dtype=torch.float32)
        self.sdf_gy = torch.zeros((K_obj, H, W), device=device, dtype=torch.float32)
        self.obs_mask_buf = torch.zeros((K_obj, H, W), device=device, dtype=torch.uint8)

        self.bg_hist = torch.full((16, 256), 1.0 / 256.0, device=device, dtype=torch.float32)
        self.bg_z_med = torch.full((16,), 1.6, device=device, dtype=torch.float32)
        self.bg_z_std = torch.full((16,), 0.25, device=device, dtype=torch.float32)
        self.bg_z_val = 1.6

        self.initialized = [False] * K_obj
        self.lost = [True] * K_obj
        self.disable_internal_reloc: bool = False
        self.enable_surfel_growth: bool = True
        self.disable_em_weights: bool = False
        self.total_surfels_born: List[int] = [0] * K_obj
        self.tentative_reloc = [False] * K_obj
        self.init_mask_px = [2000] * K_obj
        self.last_valid_R: List[Optional[torch.Tensor]] = [None] * K_obj
        self.last_valid_t: List[Optional[torch.Tensor]] = [None] * K_obj
        self.tracked_frames = [0] * K_obj
        self.masked_since_maint = [4] * K_obj
        self._last_zncc_valid: bool = False
        self._last_chroma_valid: bool = False
        self._last_pair_zncc_valid: Tuple[bool, bool] = (False, False)
        self._last_pair_chroma_valid: Tuple[bool, bool] = (False, False)
        self._last_pair_comparable: bool = False
        self._last_pair_tr_stats: Tuple[int, float, int, float] = (0, 1.0, 0, 1.0)
        self.reloc_count = [0] * K_obj
        self.anchor_hits = [0] * K_obj
        self._reloc_cd = [0] * K_obj
        self.keyframes: List[List[dict]] = [[] for _ in range(K_obj)]
        self.prev_gray: Optional[np.ndarray] = None
        self._bg_ready = False
        self._occ_pair_buf = torch.zeros((2, H * W + 1), device=device, dtype=torch.uint8)
        self._occ_ones_u8 = torch.ones((max_surfels,), device=device, dtype=torch.uint8)
        self._occ_zeros_u8 = torch.zeros((max_surfels,), device=device, dtype=torch.uint8)
        self._btc_i4 = torch.tensor([1, 2, 0, 2], device=device, dtype=torch.long)

    def _erode_mask_fast(self, m_u8: np.ndarray, bbox: Optional[Tuple[int, int, int, int]] = None) -> np.ndarray:
        if bbox is None:
            x, y, bw, bh = cv2.boundingRect(m_u8)
        else:
            x, y, bw, bh = bbox
        out = np.zeros_like(m_u8)
        if bw > 2 and bh > 2:
            out[y : y + bh, x : x + bw] = cv2.erode(
                m_u8[y : y + bh, x : x + bw], self._k3, iterations=1,
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            )
        return out

    @staticmethod
    def _lower_median_f32(vals: np.ndarray) -> float:
        """Exact lower-median matching `torch.median` bit-for-bit on even and odd sample counts."""
        v = np.asarray(vals, dtype=np.float32).reshape(-1)
        k = (int(v.size) - 1) // 2
        return float(np.partition(v, k)[k])

    @torch.no_grad()
    def prepare_init_mask_geom_on_device(
        self,
        mask_u8: np.ndarray,
        d_t: torch.Tensor,
        pts_normals_cache: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        ry0: int = 0,
        rx0: int = 0,
    ) -> Tuple[bool, Optional[torch.Tensor], Optional[dict], Optional[np.ndarray]]:
        """Authoritative device-side initialization geometry preparation shared by entrant preflight & direct init.
        Executes strictly on `d_t.device` (identical CUDA float32 reductions & normal/fallback/subsampling logic!).
        """
        m_bin = (mask_u8 > 0).astype(np.uint8)
        if int(cv2.countNonZero(m_bin)) < 16:
            return False, None, None, None
        m_er = self._erode_mask_fast(m_bin)
        if int(cv2.countNonZero(m_er)) < 120:
            m_er = m_bin
        mask_t = torch.as_tensor(m_er > 0, device=d_t.device, dtype=torch.bool)
        H_r, W_r = int(mask_t.shape[0]), int(mask_t.shape[1])
        dep_r = d_t[ry0 : ry0 + H_r, rx0 : rx0 + W_r] if d_t.shape != mask_t.shape else d_t
        valid_d = dep_r[mask_t & (dep_r > 0.10) & (dep_r < 2.8) & torch.isfinite(dep_r)]
        if int(valid_d.numel()) < 12:
            return False, None, None, m_er
        if int(valid_d.numel()) > 30:
            zmed = torch.median(valid_d)
            mask_clean = mask_t & ((dep_r - zmed).abs() < 0.14)
        else:
            mask_clean = mask_t
        plan = build_init_geometry_plan(
            d_t, mask_clean, self.K_t, self.N,
            pts_normals_cache=pts_normals_cache, ry0=ry0, rx0=rx0,
        )
        return bool(plan.get("feasible", False)), mask_clean, plan, m_er

    @staticmethod
    def prepare_init_mask_geom(
        mask_u8: np.ndarray,
        dep_np: np.ndarray,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        ry0: int = 0,
        rx0: int = 0,
        k3: Optional[np.ndarray] = None,
        device: Optional[str] = None,
        max_surfels: int = 4096,
    ) -> Tuple[bool, Optional[np.ndarray], int]:
        """Shared exact initialization geometry preparation delegating to `build_init_geometry_plan`."""
        m_bin = (mask_u8 > 0).astype(np.uint8)
        if int(cv2.countNonZero(m_bin)) < 16:
            return False, None, 0
        k3_u = np.ones((3, 3), dtype=np.uint8) if k3 is None else k3
        x, y, bw, bh = cv2.boundingRect(m_bin)
        m_er = np.zeros_like(m_bin)
        if bw > 2 and bh > 2:
            m_er[y : y + bh, x : x + bw] = cv2.erode(
                m_bin[y : y + bh, x : x + bw], k3_u, iterations=1,
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            )
        if int(cv2.countNonZero(m_er)) < 120:
            m_er = m_bin
        dev = torch.device(device) if device is not None else torch.device("cpu")
        d_t = torch.as_tensor(np.asarray(dep_np, dtype=np.float32), device=dev, dtype=torch.float32)
        mask_t = torch.as_tensor(m_er > 0, device=dev, dtype=torch.bool)
        valid_d = d_t[mask_t & (d_t > 0.10) & (d_t < 2.8) & torch.isfinite(d_t)]
        if int(valid_d.numel()) < 12:
            return False, None, 0
        if int(valid_d.numel()) > 30:
            zmed = torch.median(valid_d)
            mask_clean = mask_t & ((d_t - zmed).abs() < 0.14)
        else:
            mask_clean = mask_t
        K_t = torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            device=dev, dtype=torch.float32,
        )
        plan = build_init_geometry_plan(d_t, mask_clean, K_t, max_surfels, ry0=ry0, rx0=rx0)
        return bool(plan.get("feasible", False)), mask_clean.detach().cpu().numpy(), int(plan.get("M", 0))

    @torch.no_grad()
    def snapshot_step_state(self) -> dict:
        """Lightweight pre-step scalar/pose/history snapshot for full-frame atomic rollback (no surfel map clone!)."""
        return {
            "camera_step": int(self._camera_step),
            "R_all": self.R_all.clone(),
            "t_all": self.t_all.clone(),
            "R_prev": self.R_prev.clone(),
            "t_prev": self.t_prev.clone(),
            "R_anc": self.R_anc.clone(),
            "t_anc": self.t_anc.clone(),
            "w_anc": self.w_anc.clone(),
            "gammas": self.gammas.clone(),
            "obj_state": list(self.obj_state),
            "lost": list(self.lost),
            "tentative_reloc": list(self.tentative_reloc),
            "last_valid_R": [None if r is None else r.clone() for r in self.last_valid_R],
            "last_valid_t": [None if t is None else t.clone() for t in self.last_valid_t],
            "tracked_frames": list(self.tracked_frames),
            "masked_since_maint": list(self.masked_since_maint),
            "last_lifecycle_maint": list(self.last_lifecycle_maint),
            "total_surfels_born": list(self.total_surfels_born),
            "reloc_count": list(self.reloc_count),
            "anchor_hits": list(self.anchor_hits),
            "reloc_cd": list(self._reloc_cd),
            "prev_gray": self.prev_gray,
            "prev_depth_slot": int(self._prev_depth_slot),
            "has_prev_depth": bool(self._has_prev_depth),
            "prev_masks_er": list(self.prev_masks_er),
            "cur_masks_er": list(self._cur_masks_er),
            "prev_mask_step": list(self.prev_mask_step),
            "mask_valid_py": list(self._mask_valid_py),
            "pending_life_ctx": self._pending_life_ctx,
            "last_prep_done": bool(self._last_prep_done),
            "last_has_frame_mask": bool(getattr(self, "_last_has_frame_mask", False)),
        }

    @torch.no_grad()
    def restore_step_state(self, snap: dict) -> None:
        """Restore exact pre-step inner tracker state on transaction abort (zero prev_depth aliasing!)."""
        self._camera_step = int(snap["camera_step"])
        self.R_all.copy_(snap["R_all"])
        self.t_all.copy_(snap["t_all"])
        self.R_prev.copy_(snap["R_prev"])
        self.t_prev.copy_(snap["t_prev"])
        self.R_anc.copy_(snap["R_anc"])
        self.t_anc.copy_(snap["t_anc"])
        self.w_anc.copy_(snap["w_anc"])
        self.gammas.copy_(snap["gammas"])
        self.obj_state = list(snap["obj_state"])
        self.lost = list(snap["lost"])
        self.tentative_reloc = list(snap["tentative_reloc"])
        self.last_valid_R = list(snap["last_valid_R"])
        self.last_valid_t = list(snap["last_valid_t"])
        self.tracked_frames = list(snap["tracked_frames"])
        self.masked_since_maint = list(snap["masked_since_maint"])
        self.last_lifecycle_maint = list(snap["last_lifecycle_maint"])
        self.total_surfels_born = list(snap["total_surfels_born"])
        self.reloc_count = list(snap["reloc_count"])
        self.anchor_hits = list(snap["anchor_hits"])
        self._reloc_cd = list(snap["reloc_cd"])
        self.prev_gray = snap["prev_gray"]
        self._prev_depth_slot = int(snap["prev_depth_slot"])
        self.prev_depth_gpu = self._prev_depth_bufs[self._prev_depth_slot]
        self._has_prev_depth = bool(snap["has_prev_depth"])
        self.prev_masks_er = list(snap["prev_masks_er"])
        self._cur_masks_er = list(snap["cur_masks_er"])
        self.prev_mask_step = list(snap["prev_mask_step"])
        self._mask_valid_py = list(snap["mask_valid_py"])
        self._pending_life_ctx = snap["pending_life_ctx"]
        self._last_prep_done = bool(snap["last_prep_done"])
        self._last_has_frame_mask = bool(snap["last_has_frame_mask"])

    @torch.no_grad()
    def snapshot_obj_map(self, m: int) -> dict:
        """Journal ONLY the single due lifecycle object's surfel rows (~0.04 ms) for atomic carve+birth rollback."""
        return {
            "m": int(m),
            "mu": self.mu[m].clone(),
            "n_obj": self.n_obj[m].clone(),
            "scale": self.scale[m].clone(),
            "area": self.area[m].clone(),
            "tau": self.tau[m].clone(),
            "log_odds": self.log_odds[m].clone(),
            "active": self.active[m].clone(),
            "is_prior": self.is_prior[m].clone(),
            "ghost_strikes": self.ghost_strikes[m].clone(),
            "surfel_rgb": self.surfel_rgb[m].clone(),
            "surfel_chroma": self.surfel_chroma[m].clone(),
            "surfel_lum": self.surfel_lum[m].clone(),
            "max_rad2": float(self.max_rad2[m].item()),
            "total_surfels_born": int(self.total_surfels_born[m]),
            "masked_since_maint": int(self.masked_since_maint[m]),
            "last_lifecycle_maint": bool(self.last_lifecycle_maint[m]),
        }

    @torch.no_grad()
    def restore_obj_map(self, snap: dict) -> None:
        m = int(snap["m"])
        self.mu[m].copy_(snap["mu"])
        self.n_obj[m].copy_(snap["n_obj"])
        self.scale[m].copy_(snap["scale"])
        self.area[m].copy_(snap["area"])
        self.tau[m].copy_(snap["tau"])
        self.log_odds[m].copy_(snap["log_odds"])
        self.active[m].copy_(snap["active"])
        self.is_prior[m].copy_(snap["is_prior"])
        self.ghost_strikes[m].copy_(snap["ghost_strikes"])
        self.surfel_rgb[m].copy_(snap["surfel_rgb"])
        self.surfel_chroma[m].copy_(snap["surfel_chroma"])
        self.surfel_lum[m].copy_(snap["surfel_lum"])
        self.max_rad2[m] = float(snap["max_rad2"])
        self.total_surfels_born[m] = int(snap["total_surfels_born"])
        self.masked_since_maint[m] = int(snap["masked_since_maint"])
        self.last_lifecycle_maint[m] = bool(snap["last_lifecycle_maint"])

    def _preprocess_rgbd(self, rgb_u8: np.ndarray, depth_m: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        self._rgb_u8_gpu.copy_(torch.from_numpy(rgb_u8), non_blocking=True)
        self._rgb_f_gpu.copy_(self._rgb_u8_gpu).mul_(1.0 / 255.0)
        self._d_raw_gpu.copy_(torch.from_numpy(depth_m), non_blocking=True)
        # P1-7: Sanitize NaN/±Inf depth at ingestion BEFORE any PyTorch or CUDA bilateral filter consumes it (0 syncs)!
        self._d_raw_gpu.copy_(torch.where(torch.isfinite(self._d_raw_gpu), self._d_raw_gpu, 0.0))
        self.chroma_img.copy_(_rgb_to_chroma(self._rgb_f_gpu))
        d_t = self.depth_filt.erode_and_bilateral(self._d_raw_gpu) if (self.filter_depth and self.depth_filt is not None) else self._d_raw_gpu
        return self._rgb_f_gpu, d_t

    @torch.no_grad()
    def initialize_object(
        self,
        m: int,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        mask_u8: np.ndarray,
        geom_plan: Optional[dict] = None,
        d_t_precomputed: Optional[torch.Tensor] = None,
    ) -> Optional[np.ndarray]:
        """Zero-CAD initialization of object m strictly from Frame-0/entry RGB-D + binary mask.
        Returns None (and keeps initialized[m]=False) if the prompt mask has insufficient valid RGB-D geometry.
        """
        m_bin = (mask_u8 > 0).astype(np.uint8)
        if int(cv2.countNonZero(m_bin)) < 16:
            self.active[m].zero_()
            self.initialized[m] = False
            self.lost[m] = True
            self.obj_state[m] = "ABSENT"
            self.gammas[m] = 0.0
            return None

        if d_t_precomputed is not None:
            self._rgb_u8_gpu.copy_(torch.from_numpy(rgb_u8), non_blocking=True)
            self._rgb_f_gpu.copy_(self._rgb_u8_gpu).mul_(1.0 / 255.0)
            rgb_t = self._rgb_f_gpu
            d_t = d_t_precomputed
        else:
            rgb_t, d_t = self._preprocess_rgbd(rgb_u8, depth_m)

        if geom_plan is not None and geom_plan.get("feasible", False):
            m_cl_p = geom_plan["mask_clean"]
            ry0_p = int(geom_plan.get("ry0", 0))
            rx0_p = int(geom_plan.get("rx0", 0))
            if m_cl_p.shape == (self.H, self.W) and ry0_p == 0 and rx0_p == 0:
                mask_clean = m_cl_p
            else:
                mask_clean = torch.zeros((self.H, self.W), device=self.device, dtype=torch.bool)
                hr_p, wr_p = int(m_cl_p.shape[0]), int(m_cl_p.shape[1])
                mask_clean[ry0_p : ry0_p + hr_p, rx0_p : rx0_p + wr_p] = m_cl_p
            m_er = self._erode_mask_fast(m_bin)
            if cv2.countNonZero(m_er) < 120:
                m_er = m_bin
            plan_use = geom_plan
        else:
            ok_p, mask_clean, plan_use, m_er = self.prepare_init_mask_geom_on_device(m_bin, d_t)
            if (not ok_p) or (mask_clean is None) or (plan_use is None):
                self.active[m].zero_()
                self.initialized[m] = False
                self.lost[m] = True
                self.obj_state[m] = "ABSENT"
                self.gammas[m] = 0.0
                return None

        pool = EpistemicSurfelPool(max_surfels=self.N, device=self.device)
        pool.initialize_from_rgbd_mask(rgb_t, d_t, mask_clean, self.K_t, geom_plan=plan_use)
        idx = torch.nonzero(pool.active, as_tuple=False).squeeze(-1)
        geom_ok = (
            idx.numel() >= 12
            and bool(torch.isfinite(pool.R).all().item())
            and bool(torch.isfinite(pool.t).all().item())
            and bool(torch.isfinite(pool.mu[idx]).all().item())
            and bool(torch.isfinite(pool.n[idx]).all().item())
            and bool((torch.linalg.norm(pool.n[idx], dim=-1) > 0.90).all().item())
            and bool(torch.isfinite(pool.area[idx]).all().item())
            and bool((pool.area[idx] > 0.0).all().item())
            and bool(torch.isfinite(pool.scale[idx]).all().item())
            and bool((pool.scale[idx] > 0.0).all().item())
        )
        if not geom_ok:
            self.active[m].zero_()
            self.initialized[m] = False
            self.lost[m] = True
            self.obj_state[m] = "ABSENT"
            self.gammas[m] = 0.0
            return None

        # Never overwrite shared previous-frame gray/depth when incumbents are already initialized!
        if not any(self.initialized):
            self.prev_gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
            self._prev_depth_slot = 0
            self._prev_depth_bufs[0].copy_(d_t)
            self.prev_depth_gpu = self._prev_depth_bufs[0]
            self._has_prev_depth = True

        self.prev_masks_er[m] = m_er
        self.prev_mask_step[m] = self._camera_step
        self.init_mask_px[m] = max(400, int(cv2.countNonZero(m_bin)))

        self.mu[m].copy_(pool.mu)
        self.n_obj[m].copy_(pool.n)
        self.scale[m].copy_(pool.scale)
        self.area[m].copy_(pool.area)
        self.tau[m].copy_(pool.tau.clamp(min=1.5e5))
        self.log_odds[m].copy_(pool.log_odds)
        self.active[m].copy_(pool.active.to(torch.uint8))
        self.is_prior[m].copy_(pool.is_prior.to(torch.uint8))
        self.ghost_strikes[m].zero_()
        self.R_all[m].copy_(pool.R.reshape(9))
        self.t_all[m].copy_(pool.t)
        self.c_obj[m].copy_(pool.centroid_obj)
        self.s_metric[m] = float(pool.s_metric)
        self.hist_obj[m].copy_(pool.hist.reshape(2048))

        r_max = float(torch.linalg.norm(pool.mu[idx], dim=-1).quantile(0.98).item())
        self.obj_rad[m] = float(max(0.02, r_max))
        self.max_rad2[m] = max(0.015, (1.50 * r_max) ** 2)
        q = pool.mu[idx] @ pool.R.T + pool.t
        u = (self.K_params[0] * q[:, 0] / q[:, 2].clamp(min=0.05) + self.K_params[2]).round().long().clamp(0, self.W - 1)
        v = (self.K_params[1] * q[:, 1] / q[:, 2].clamp(min=0.05) + self.K_params[3]).round().long().clamp(0, self.H - 1)
        srgb = rgb_t[v, u]
        self.surfel_rgb[m, idx] = srgb
        self.surfel_chroma[m, idx] = _rgb_to_chroma(srgb)
        self.surfel_lum[m, idx] = 0.299 * srgb[:, 0] + 0.587 * srgb[:, 1] + 0.114 * srgb[:, 2]

        # Immutable Frame-0 Canonical Keyframe (384-D DINOv2 + ~220 GPU XFeat 3D Landmarks!)
        if self.dino is not None:
            self._lift_dino_and_keyframe(m, rgb_t, d_t, mask_clean, force_kf=True)

        if not self._bg_ready:
            bg0 = estimate_bg_halo_stats(rgb_to_lab_approx(rgb_t), d_t, (d_t > 0.1) & (d_t < 3.5), mask_clean)
            self.bg_hist.copy_(bg0["grid_hist"].reshape(16, 256))
            self.bg_z_med.copy_(bg0["z_med"].reshape(16))
            self.bg_z_std.copy_(bg0["z_std"].reshape(16))
            self.bg_z_val = float(self.bg_z_med.median().item())
            self._bg_ready = True

        self.initialized[m] = True
        self.lost[m] = False
        self.obj_state[m] = "VISIBLE"
        self.gammas[m] = 1.0
        self.tentative_reloc[m] = False
        self.last_valid_R[m] = pool.R.clone()
        self.last_valid_t[m] = pool.t.clone()
        self.tracked_frames[m] = 1
        self.masked_since_maint[m] = 4
        return self.get_pose(m)

    @torch.no_grad()
    def _lift_dino_and_keyframe(
        self, m: int, rgb_t: torch.Tensor, d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor], force_kf: bool = False,
    ) -> float:
        """Lift 224x224 Crop-Zoom 384-D DINOv2 + 100%-GPU XFeat 3D Landmarks onto verified Keyframe!"""
        idx = torch.nonzero(self.active[m] > 0, as_tuple=False).squeeze(-1)
        if idx.numel() < 16:
            return -1.0
        R = self.R_all[m].view(3, 3)
        t = self.t_all[m]
        fx, fy, cx, cy = self.K_params
        q = self.mu[m, idx] @ R.T + t
        n_c = self.n_obj[m, idx] @ R.T
        front = ((n_c * q).sum(dim=-1) / (torch.linalg.norm(q, dim=-1) + 1e-6)) < -0.32
        u = fx * q[:, 0] / q[:, 2].clamp(min=0.05) + cx
        v = fy * q[:, 1] / q[:, 2].clamp(min=0.05) + cy
        inb = front & (q[:, 2] > 0.10) & (u >= 2) & (u < self.W - 2) & (v >= 2) & (v < self.H - 2)
        if mask_t is not None:
            inb = inb & mask_t[v.round().long().clamp(0, self.H - 1), u.round().long().clamp(0, self.W - 1)]
        if int(inb.sum().item()) < 16:
            return -1.0
        ui = u[inb].round().long()
        vi = v[inb].round().long()
        z_ok = (d_t[vi, ui] > 0.10) & ((d_t[vi, ui] - q[inb, 2]).abs() < 0.015)
        if int(z_ok.sum().item()) < 12:
            return -1.0
        idx_v = idx[inb][z_ok]
        u_v, v_v = u[inb][z_ok], v[inb][z_ok]

        if mask_t is not None and int(mask_t.sum().item()) > 40:
            ys, xs = torch.nonzero(mask_t, as_tuple=True)
            x0, x1 = max(0, int(xs.min().item()) - 18), min(self.W, int(xs.max().item()) + 18)
            y0, y1 = max(0, int(ys.min().item()) - 18), min(self.H, int(ys.max().item()) + 18)
        else:
            x0, x1 = max(0, int(u_v.min().item()) - 18), min(self.W, int(u_v.max().item()) + 18)
            y0, y1 = max(0, int(v_v.min().item()) - 18), min(self.H, int(v_v.max().item()) + 18)
        if (x1 - x0) < 24 or (y1 - y0) < 24:
            return -1.0

        feat_c, sx_c, sy_c = self.dino.model.forward_patch_tokens(rgb_t[y0:y1, x0:x1], target_h=224, target_w=224)
        f_new = self.dino._sample_feat_bilinear(feat_c, u_v - x0, v_v - y0, sx_c, sy_c)
        prev_ok = self.dino_valid[m, idx_v]
        cos_cur = 1.0
        if int(prev_ok.sum().item()) >= 12:
            f_old = self.dino_feat[m, idx_v[prev_ok]].float()
            cos_cur = float((f_old * f_new[prev_ok]).sum(dim=-1).clamp(-1.0, 1.0).mean().item())
            if (not force_kf) and cos_cur < 0.56:
                return cos_cur
            non_anc = prev_ok & (self.tau[m, idx_v] < 1.4e5)
            if non_anc.any():
                fo = self.dino_feat[m, idx_v[non_anc]].float()
                fb = 0.85 * fo + 0.15 * f_new[non_anc]
                fb = fb / (torch.linalg.norm(fb, dim=-1, keepdim=True) + 1e-6)
                self.dino_feat[m, idx_v[non_anc]] = fb.half()
        if (~prev_ok).any() and (force_kf or cos_cur >= 0.56):
            self.dino_feat[m, idx_v[~prev_ok]] = f_new[~prev_ok].half()
            self.dino_valid[m, idx_v[~prev_ok]] = True

        need_kf = force_kf or (
            cos_cur >= 0.56 and len(self.keyframes[m]) < 14
            and all(_rot_geodesic_deg(R, kf["R"]) >= 24.0 for kf in self.keyframes[m])
        )
        if need_kf:
            fg_desc = f_new.mean(dim=0)
            fg_desc = fg_desc / (torch.linalg.norm(fg_desc) + 1e-6)
            # Extract & lift 100%-GPU Twist-Swing Roll-Normalized Isotropic XFeat landmarks (~1.1 ms)
            roll_kf = 0.0 if len(self.keyframes[m]) == 0 else inplane_twist_rad(R, self.keyframes[m][0]["R"])
            kps_xf, des_xf = self.xfeat.extract_roi(
                rgb_t, (x0, y0, x1, y1), mask_t=mask_t, top_k=280, sz=256, roll_rad=roll_kf
            )
            p3_xf, d3_xf = self.xfeat.lift_to_canonical(
                kps_xf, des_xf, d_t, R, t, self.K_params, self.c_obj[m], float(self.max_rad2[m].item())
            )
            self.keyframes[m].append({
                "R": R.clone(),
                "feat_global": fg_desc.half(),
                "xf_p3": p3_xf,    # (L, 3) GPU float32
                "xf_des": d3_xf,   # (L, 64) GPU float16
            })
        return cos_cur

    @torch.no_grad()
    def _visible_active_mask(self) -> torch.Tensor:
        """Zero out projection of uninitialized or known-ABSENT objects without modifying frozen cuda_kernels.py.
        Visible-held (e.g. sliver) objects keep obj_state[m] == 'VISIBLE' so they still physically occlude!
        """
        vis = torch.tensor(
            [1 if (self.initialized[j] and self.obj_state[j] != "ABSENT") else 0 for j in range(self.K_obj)],
            device=self.device, dtype=torch.uint8,
        )
        return self.active * vis[:, None]

    @torch.no_grad()
    def _project_dedup_cells(
        self, m: int, R: torch.Tensor, t: torch.Tensor, d_t: torch.Tensor, mask_t: Optional[torch.Tensor],
        cell_px: int = 1,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]]:
        """Z-buffer deduplicate front-facing active surfels to 1 closest surfel per (cell_px x cell_px) image cell.
        Returns (cell_v, ui_v, vi_v, zp_v, zo_v, idx_v, n_front_cells) for depth/mask-valid cells, or None if <12 surfels.
        """
        idx = torch.nonzero(self.active[m] > 0, as_tuple=False).squeeze(-1)
        if idx.numel() < 12:
            return None
        fx, fy, cx, cy = self.K_params
        q = self.mu[m, idx] @ R.T + t
        n_c = self.n_obj[m, idx] @ R.T
        front = ((n_c * q).sum(dim=-1) / (torch.linalg.norm(q, dim=-1) + 1e-6)) < -0.22
        u = fx * q[:, 0] / q[:, 2].clamp(min=0.05) + cx
        v = fy * q[:, 1] / q[:, 2].clamp(min=0.05) + cy
        inb = (
            front
            & torch.isfinite(q[:, 2]) & (q[:, 2] > 0.10) & (q[:, 2] < 5.0)
            & torch.isfinite(u) & torch.isfinite(v)
            & (u >= 2) & (u < self.W - 2) & (v >= 2) & (v < self.H - 2)
        )
        n_inb = int(inb.sum().item())
        if n_inb == 0:
            return None
        ui = u[inb].round().long()
        vi = v[inb].round().long()
        zp = q[inb, 2]
        idx_inb = idx[inb]

        # Depth-ordered per-cell deduplication: closest front-facing surfel wins each image cell!
        if cell_px > 1:
            gw = (self.W + cell_px - 1) // cell_px
            pix = (vi // cell_px) * gw + (ui // cell_px)
        else:
            pix = vi * self.W + ui
        order_z = torch.argsort(zp)
        pix_s = pix[order_z]
        uniq_pix, inv_p = torch.unique(pix_s, sorted=True, return_inverse=True)
        n_u = int(uniq_pix.numel())
        first_pos = torch.full((n_u,), pix_s.shape[0], device=self.device, dtype=torch.long)
        ar = torch.arange(pix_s.shape[0], device=self.device, dtype=torch.long)
        first_pos.scatter_reduce_(0, inv_p, ar, reduce="amin", include_self=True)
        sel = order_z[first_pos]

        pix_u = pix[sel]
        ui_u = ui[sel]
        vi_u = vi[sel]
        zp_u = zp[sel]
        idx_u = idx_inb[sel]
        zo_u = d_t[vi_u, ui_u]

        n_oob = int((front & (~inb)).sum().item())
        n_front_cells = max(1, n_u + n_oob)

        valid = torch.isfinite(zo_u) & (zo_u > 0.10) & (zo_u < 5.0)
        if mask_t is not None:
            valid = valid & mask_t[vi_u, ui_u]
        return pix_u[valid], ui_u[valid], vi_u[valid], zp_u[valid], zo_u[valid], idx_u[valid], n_front_cells

    @torch.no_grad()
    def _score_dedup_cells(
        self,
        m: int,
        ui_v: torch.Tensor,
        vi_v: torch.Tensor,
        zp_v: torch.Tensor,
        zo_v: torch.Tensor,
        idx_v: torch.Tensor,
        n_front_cells: int,
        chroma_t: torch.Tensor,
        rgb_t: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float, float, float, int, int]:
        n_valid = int(zo_v.numel())
        if n_valid < 10:
            self._last_zncc_valid = False
            self._last_chroma_valid = False
            return 0.0, 1.0, 1.0, 0.0, 0, n_valid
        derr = (zo_v - zp_v).abs()
        tight = derr < 0.015
        n_tight = int(tight.sum().item())
        med_d = float(torch.median(derr).item())
        inl_r = float(n_tight) / float(max(1, n_front_cells))

        # Appearance scoring STRICTLY excludes unobserved synthetic priors (is_prior != 0) with ZERO unsafe fallback!
        real_obs = self.is_prior[m, idx_v] == 0
        c_gate = (derr < 0.025) & real_obs
        if int(c_gate.sum().item()) >= 8:
            c_obs = chroma_t[vi_v[c_gate], ui_v[c_gate]]
            c_mod = self.surfel_chroma[m, idx_v[c_gate]]
        elif int(real_obs.sum().item()) >= 8:
            c_obs = chroma_t[vi_v[real_obs], ui_v[real_obs]]
            c_mod = self.surfel_chroma[m, idx_v[real_obs]]
        else:
            c_obs = None
            c_mod = None
        chroma_valid = False
        if c_mod is not None:
            c_fin = torch.isfinite(c_obs).all(dim=-1) & torch.isfinite(c_mod).all(dim=-1)
            has_c = c_fin & ((c_mod[:, 0] > 0.01) | (c_mod[:, 1] > 0.01))
            if int(has_c.sum().item()) >= 8:
                cerr = float(torch.linalg.norm(c_obs[has_c] - c_mod[has_c], dim=-1).mean().item())
                chroma_valid = True
            else:
                cerr = 1.0
        else:
            cerr = 1.0
        self._last_chroma_valid = chroma_valid

        zncc = 0.0
        zncc_valid = False
        tight_real = tight & real_obs
        if rgb_t is not None:
            obs_rgb_all = rgb_t[vi_v, ui_v]
            lm_all = self.surfel_lum[m, idx_v]
            tight_real = tight_real & torch.isfinite(obs_rgb_all).all(dim=-1) & torch.isfinite(lm_all)
        n_tr = int(tight_real.sum().item())
        if rgb_t is not None and n_tr >= 12:
            ui_tr = ui_v[tight_real]
            vi_tr = vi_v[tight_real]
            span_tr = int((ui_tr.max() - ui_tr.min()).item() + (vi_tr.max() - vi_tr.min()).item())
            if span_tr >= 8:
                obs_rgb = rgb_t[vi_tr, ui_tr]
                lo = 0.299 * obs_rgb[:, 0] + 0.587 * obs_rgb[:, 1] + 0.114 * obs_rgb[:, 2]
                lm = self.surfel_lum[m, idx_v[tight_real]]
                loc, lmc = lo - lo.mean(), lm - lm.mean()
                n_lo = float(torch.linalg.norm(loc).item())
                n_lm = float(torch.linalg.norm(lmc).item())
                inv_sq = 1.0 / math.sqrt(float(n_tr))
                if (n_lo * inv_sq >= 0.025) and (n_lm * inv_sq >= 0.025):
                    zncc = float(((loc * lmc).sum() / (n_lo * n_lm + 1e-12)).clamp(-1.0, 1.0).item())
                    zncc_valid = True
        self._last_zncc_valid = zncc_valid
        return inl_r, med_d, cerr, zncc, n_tight, n_valid

    @torch.no_grad()
    def _eval_pose_depth_chroma(
        self, m: int, R: torch.Tensor, t: torch.Tensor, d_t: torch.Tensor, chroma_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
    ) -> Tuple[float, float, float, int]:
        inl_r, med_d, cerr, _, n_tight, _ = self.eval_pose_depth_chroma_zncc(
            m, R, t, d_t, chroma_t, mask_t, rgb_t=None
        )
        return inl_r, med_d, cerr, n_tight

    @torch.no_grad()
    def _project_dedup_cells_fixed(
        self, m: int, R: torch.Tensor, t: torch.Tensor, d_t: torch.Tensor, mask_t: Optional[torch.Tensor],
        cell_px: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync fixed-shape (N,) Z-buffer closest front-facing surfel projection per (cell_px x cell_px) cell.
        Bit-exact equivalent to `_project_dedup_cells` with ZERO torch.nonzero / torch.unique / .item() CUDA syncs!
        Returns (pix_s, ui_s, vi_s, zp_s, zo_s, idx_s, valid_u, n_act_t, n_front_cells_t).
        """
        fx, fy, cx, cy = self.K_params
        act = self.active[m] > 0
        q = self.mu[m] @ R.T + t
        n_c = self.n_obj[m] @ R.T
        front = act & (((n_c * q).sum(dim=-1) / (torch.linalg.norm(q, dim=-1) + 1e-6)) < -0.22)
        z_cl = q[:, 2].clamp(min=0.05)
        u = fx * q[:, 0] / z_cl + cx
        v = fy * q[:, 1] / z_cl + cy
        inb = (
            front
            & torch.isfinite(q[:, 2]) & (q[:, 2] > 0.10) & (q[:, 2] < 5.0)
            & torch.isfinite(u) & torch.isfinite(v)
            & (u >= 2) & (u < self.W - 2) & (v >= 2) & (v < self.H - 2)
        )
        ui = torch.where(inb, u, 0.0).round().long().clamp(0, self.W - 1)
        vi = torch.where(inb, v, 0.0).round().long().clamp(0, self.H - 1)
        zp = torch.where(inb, q[:, 2], 100.0)
        if cell_px > 1:
            gw = (self.W + cell_px - 1) // cell_px
            pix = (vi // cell_px) * gw + (ui // cell_px)
        else:
            pix = vi * self.W + ui
        # Positive finite IEEE-754 float32 bit pattern strictly preserves ascending depth order!
        zp_safe = torch.where(inb, zp.clamp(min=0.05, max=100.0), 100.0)
        zp_bits = zp_safe.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sent = 1 << 62
        key = torch.where(inb, (pix << 32) | zp_bits, sent)
        key_s, order = torch.sort(key)
        pix_s = key_s >> 32
        is_inb_s = key_s < sent
        diff_prev = torch.ones_like(is_inb_s)
        diff_prev[1:] = pix_s[1:] != pix_s[:-1]
        is_closest = is_inb_s & diff_prev

        ui_s = ui[order]
        vi_s = vi[order]
        zp_s = zp[order]
        zo_s = d_t[vi_s, ui_s]
        valid_u = is_closest & torch.isfinite(zo_s) & (zo_s > 0.10) & (zo_s < 5.0)
        if mask_t is not None:
            valid_u = valid_u & mask_t[vi_s, ui_s]
        n_act_t = act.sum()
        n_front_cells_t = (is_closest.sum() + (front & (~inb)).sum()).clamp(min=1)
        return pix_s, ui_s, vi_s, zp_s, zo_s, order, valid_u, n_act_t, n_front_cells_t

    @torch.no_grad()
    def _score_dedup_cells_fixed_vec(
        self,
        m: int,
        ui_s: torch.Tensor,
        vi_s: torch.Tensor,
        zp_s: torch.Tensor,
        zo_s: torch.Tensor,
        idx_s: torch.Tensor,
        sel_mask: torch.Tensor,
        n_front_cells_t: torch.Tensor,
        chroma_t: torch.Tensor,
        rgb_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fixed-shape (N,) scoring returning 15 float64 scalar stats on GPU without host sync."""
        sel_f = sel_mask.float()
        n_valid_t = sel_f.sum()
        zo_safe = torch.where(sel_mask, zo_s, zp_s)
        derr = (zo_safe - zp_s).abs()
        tight = sel_mask & (derr < 0.015)
        n_tight_t = tight.float().sum()
        # Exact PyTorch torch.median(derr[sel_mask]) parity (lower median at index (n_valid - 1) // 2)
        derr_pad = torch.where(sel_mask, derr, 1e9)
        derr_sorted = torch.sort(derr_pad).values
        mid_idx = ((n_valid_t.long() - 1) // 2).clamp(min=0, max=derr.shape[0] - 1)
        med_d_t = torch.gather(derr_sorted, 0, mid_idx.reshape(1)).squeeze(0)

        real_obs = sel_mask & (self.is_prior[m, idx_s] == 0)
        c_gate = real_obs & (derr < 0.025)
        c_obs = chroma_t[vi_s, ui_s]
        c_mod = self.surfel_chroma[m, idx_s]
        c_fin = torch.isfinite(c_obs).all(dim=-1) & torch.isfinite(c_mod).all(dim=-1)
        has_c = c_fin & ((c_mod[:, 0] > 0.01) | (c_mod[:, 1] > 0.01))
        cg_hc = c_gate & has_c
        ro_hc = real_obs & has_c
        c_diff_vec = torch.where(c_fin[:, None], c_obs - c_mod, 0.0)
        cdiff_raw = torch.linalg.norm(c_diff_vec, dim=-1)
        cdiff = torch.where(cg_hc | ro_hc, cdiff_raw, 0.0)
        n_cg_t = c_gate.float().sum()
        n_cghc_t = cg_hc.float().sum()
        sum_cg_t = torch.where(cg_hc, cdiff, 0.0).double().sum()
        n_ro_t = real_obs.float().sum()
        n_rohc_t = ro_hc.float().sum()
        sum_ro_t = torch.where(ro_hc, cdiff, 0.0).double().sum()

        if rgb_t is not None:
            obs_rgb = rgb_t[vi_s, ui_s].double()
            lm_raw = self.surfel_lum[m, idx_s].double()
            rgb_ok = torch.isfinite(obs_rgb).all(dim=-1) & torch.isfinite(lm_raw)
            tight_real = tight & (self.is_prior[m, idx_s] == 0) & rgb_ok
            tr_f = tight_real.double()
            n_tr_t = tr_f.sum()
            lo_raw = 0.299 * obs_rgb[:, 0] + 0.587 * obs_rgb[:, 1] + 0.114 * obs_rgb[:, 2]
            lo = torch.where(tight_real, lo_raw, 0.0)
            lm = torch.where(tight_real, lm_raw, 0.0)
            denom_tr = n_tr_t.clamp(min=1.0)
            mean_lo = lo.sum() / denom_tr
            mean_lm = lm.sum() / denom_tr
            loc = (lo - mean_lo) * tr_f
            lmc = (lm - mean_lm) * tr_f
            s_lo2_t = (loc * loc).sum()
            s_lm2_t = (lmc * lmc).sum()
            s_dot_t = (loc * lmc).sum()
            u_min = torch.where(tight_real, ui_s, self.W).amin()
            u_max = torch.where(tight_real, ui_s, -1).amax()
            v_min = torch.where(tight_real, vi_s, self.H).amin()
            v_max = torch.where(tight_real, vi_s, -1).amax()
            span_tr_t = ((u_max - u_min).clamp(min=0) + (v_max - v_min).clamp(min=0)).double()
            tr_pad = torch.where(tight_real, derr, 1e9)
            tr_sorted = torch.sort(tr_pad).values
            tr_mid = ((n_tr_t.long() - 1) // 2).clamp(min=0, max=derr.shape[0] - 1)
            med_tr_t = torch.where(
                n_tr_t > 0,
                torch.gather(tr_sorted, 0, tr_mid.reshape(1)).squeeze(0).double(),
                torch.ones((), device=self.device, dtype=torch.float64),
            )
        else:
            z0 = torch.zeros((), device=self.device, dtype=torch.float64)
            n_tr_t = s_lo2_t = s_lm2_t = s_dot_t = span_tr_t = z0
            med_tr_t = torch.ones((), device=self.device, dtype=torch.float64)

        return torch.stack([
            n_valid_t.double(),
            n_tight_t.double(),
            med_d_t.double(),
            n_front_cells_t.double(),
            n_cg_t.double(),
            n_cghc_t.double(),
            sum_cg_t,
            n_ro_t.double(),
            n_rohc_t.double(),
            sum_ro_t,
            n_tr_t,
            s_lo2_t,
            s_lm2_t,
            s_dot_t,
            span_tr_t,
            med_tr_t,
        ])

    @staticmethod
    def classify_geom_evidence(
        n_valid: int, n_tight: int, med_d: float, max_med: float = 0.025, min_measured: int = 10
    ) -> str:
        """P0-D / P0-5: Explicit 4-state geometric evidence separating:
          - 'UNMEASURED': fewer than `min_measured` valid depth cells,
          - 'SUPPORTED': at least `min_measured` tight cells AND `med_d < max_med`,
          - 'MEASURED_CONTRADICTED': positive geometric contradiction (`med_d >= max_med` OR
            at least `max(min_measured, 60% of valid)` incompatible-depth cells),
          - 'INSUFFICIENT_SUPPORT': measured cells exist with low median residual (`med_d < max_med`)
            but fewer than `min_measured` tight cells — inconclusive, NEVER positive contradiction!
        """
        nv = int(n_valid)
        nt = int(n_tight)
        mm = int(min_measured)
        if nv < mm:
            return "UNMEASURED"
        if (nt >= mm) and (float(med_d) < float(max_med)):
            return "SUPPORTED"
        n_bad = max(0, nv - nt)
        # P0-5: Exact integer cross-multiplication for >=60% incompatible-depth fraction (NO float truncation!).
        if (float(med_d) >= float(max_med)) or ((n_bad >= mm) and (5 * n_bad >= 3 * nv)):
            return "MEASURED_CONTRADICTED"
        return "INSUFFICIENT_SUPPORT"

    @staticmethod
    def _select_pair_coarse_fine(
        nc4: int,
        ra4, zva4: bool, cva4: bool, ntra4: int, mtra4: float,
        rb4, zvb4: bool, cvb4: bool, ntrb4: int, mtrb4: float,
        nc1: int,
        ra1, zva1: bool, cva1: bool, ntra1: int, mtra1: float,
        rb1, zvb1: bool, cvb1: bool, ntrb1: int, mtrb1: float,
    ) -> Optional[Tuple[tuple, tuple, int, Tuple[bool, bool, bool, bool, int, float, int, float]]]:
        """P1-2: Single unified coarse/fine selection rule shared by BOTH `eval_pair_common_cells` and `eval_btc_bundle`!
        Prefers 4x4 when `nc4 >= 16`, EXCEPT preserves valid 1x1 fine appearance whenever:
          (a) 4x4 coarse appearance is invalid while 1x1 fine appearance is valid, OR
          (b) 1x1 fine cells reveal a strong local appearance contradiction (`ntra1>=12, mtra1<=0.015,
              zncc_a>=0.55, zncc_b<=zncc_a-0.45`) that 4x4 coarse conceals!
        Returns `(ra, rb, nc, (zva, zvb, cva, cvb, ntra, mtra, ntrb, mtrb))` or `None` if neither has >=16 common cells.
        """
        if nc4 >= 16:
            if nc1 >= 16:
                fine_app_valid = bool(zva1 and zvb1)
                coarse_app_valid = bool(zva4 and zvb4)
                fine_strong_contra = (
                    fine_app_valid
                    and (int(ntra1) >= 12) and (float(mtra1) <= 0.015)
                    and (float(ra1[3]) >= 0.55) and (float(rb1[3]) <= float(ra1[3]) - 0.45)
                )
                coarse_strong_contra = (
                    coarse_app_valid
                    and (int(ntra4) >= 12) and (float(mtra4) <= 0.015)
                    and (float(ra4[3]) >= 0.55) and (float(rb4[3]) <= float(ra4[3]) - 0.45)
                )
                if ((not coarse_app_valid) and fine_app_valid) or (fine_strong_contra and (not coarse_strong_contra)):
                    return ra1, rb1, int(nc1), (zva1, zvb1, cva1, cvb1, int(ntra1), float(mtra1), int(ntrb1), float(mtrb1))
            return ra4, rb4, int(nc4), (zva4, zvb4, cva4, cvb4, int(ntra4), float(mtra4), int(ntrb4), float(mtrb4))
        if nc1 >= 16:
            return ra1, rb1, int(nc1), (zva1, zvb1, cva1, cvb1, int(ntra1), float(mtra1), int(ntrb1), float(mtrb1))
        return None

    @staticmethod
    def _decode_tr_stats(vals: List[float]) -> Tuple[int, float]:
        """P1-C: Decode exact tight-real appearance population count and depth median from 16-float stats vec."""
        n_tr = int(round(vals[10])) if len(vals) >= 11 else 0
        if (n_tr <= 0) or (len(vals) < 16):
            return n_tr, 1.0
        return n_tr, float(vals[15])

    @staticmethod
    def _decode_score_vec(vals: List[float], has_rgb: bool) -> Tuple[Tuple[float, float, float, float, int, int], bool, bool]:
        """Decode 15-or-16-float GPU stats vector into ((inl_r, med_d, cerr, zncc, n_tight, n_valid), zncc_valid, chroma_valid)."""
        n_valid = int(round(vals[0]))
        if n_valid < 10:
            return (0.0, 1.0, 1.0, 0.0, 0, n_valid), False, False
        n_tight = int(round(vals[1]))
        med_d = float(vals[2])
        n_front_cells = max(1, int(round(vals[3])))
        inl_r = float(n_tight) / float(n_front_cells)

        n_cg = int(round(vals[4]))
        n_cghc = int(round(vals[5]))
        sum_cg = float(vals[6])
        n_ro = int(round(vals[7]))
        n_rohc = int(round(vals[8]))
        sum_ro = float(vals[9])
        chroma_valid = False
        if n_cg >= 8 and n_cghc >= 8:
            cerr = sum_cg / float(n_cghc)
            chroma_valid = True
        elif n_ro >= 8 and n_rohc >= 8:
            # P1-3: Compute raw chroma error for mismatch diagnostics, but NEVER certify `chroma_valid = True`
            # without >=8 real DEPTH-LOCKED (<25mm) surfels (closes mixed-prior + 80mm-wrong chroma bypass!).
            cerr = sum_ro / float(n_rohc)
            chroma_valid = False
        else:
            # Never fabricate a clean chroma error (0.05) when real observed chroma is absent (e.g. prior-only surfels)!
            cerr = 1.0

        zncc = 0.0
        zncc_valid = False
        n_tr = int(round(vals[10]))
        span_tr = float(vals[14]) if len(vals) >= 15 else 16.0
        if has_rgb and n_tr >= 12 and span_tr >= 8.0:
            n_lo = math.sqrt(max(0.0, float(vals[11])))
            n_lm = math.sqrt(max(0.0, float(vals[12])))
            inv_sq = 1.0 / math.sqrt(float(n_tr))
            if (n_lo * inv_sq >= 0.025) and (n_lm * inv_sq >= 0.025):
                zncc = max(-1.0, min(1.0, float(vals[13]) / (n_lo * n_lm + 1e-12)))
                zncc_valid = True
        return (inl_r, med_d, cerr, zncc, n_tight, n_valid), zncc_valid, chroma_valid

    @torch.no_grad()
    def eval_pose_depth_chroma_zncc(
        self, m: int, R: torch.Tensor, t: torch.Tensor, d_t: torch.Tensor, chroma_t: torch.Tensor,
        mask_t: Optional[torch.Tensor], rgb_t: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float, float, float, int, int]:
        """Verify pose against canonical surfels on Z-buffer depth-ordered unique pixel cells.
        Returns (inl_r, med_d, cerr, zncc, n_tight, n_valid) preserving real med_d whenever n_valid >= 10!
        """
        _, ui_s, vi_s, zp_s, zo_s, idx_s, valid_u, n_act_t, n_front_t = self._project_dedup_cells_fixed(
            m, R, t, d_t, mask_t, cell_px=1
        )
        vec = self._score_dedup_cells_fixed_vec(
            m, ui_s, vi_s, zp_s, zo_s, idx_s, valid_u, n_front_t, chroma_t, rgb_t=rgb_t
        )
        raw = torch.cat([n_act_t.reshape(1).double(), vec]).cpu().tolist()
        if int(round(raw[0])) < 12:
            self._last_zncc_valid = False
            self._last_chroma_valid = False
            return 0.0, 1.0, 1.0, 0.0, 0, 0
        res, zv, cv = self._decode_score_vec(raw[1:], rgb_t is not None)
        self._last_zncc_valid = zv
        self._last_chroma_valid = cv
        return res

    @torch.no_grad()
    def eval_pose_depth_chroma_zncc_with_valid(
        self, m: int, R: torch.Tensor, t: torch.Tensor, d_t: torch.Tensor, chroma_t: torch.Tensor,
        mask_t: Optional[torch.Tensor], rgb_t: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float, float, float, int, int, bool]:
        """Same as eval_pose_depth_chroma_zncc, returning zncc_valid explicitly as the 7th element (zero stale flag risk!)."""
        inl_r, med_d, cerr, zncc, n_tight, n_valid = self.eval_pose_depth_chroma_zncc(
            m, R, t, d_t, chroma_t, mask_t, rgb_t=rgb_t
        )
        return inl_r, med_d, cerr, zncc, n_tight, n_valid, bool(self._last_zncc_valid)

    @torch.no_grad()
    def eval_pose_depth_chroma_zncc_with_flags(
        self, m: int, R: torch.Tensor, t: torch.Tensor, d_t: torch.Tensor, chroma_t: torch.Tensor,
        mask_t: Optional[torch.Tensor], rgb_t: Optional[torch.Tensor] = None,
    ) -> Tuple[float, float, float, float, int, int, bool, bool]:
        """Same as eval_pose_depth_chroma_zncc, returning (..., zncc_valid, chroma_valid) explicitly."""
        inl_r, med_d, cerr, zncc, n_tight, n_valid = self.eval_pose_depth_chroma_zncc(
            m, R, t, d_t, chroma_t, mask_t, rgb_t=rgb_t
        )
        return inl_r, med_d, cerr, zncc, n_tight, n_valid, bool(self._last_zncc_valid), bool(self._last_chroma_valid)

    @torch.no_grad()
    @torch.no_grad()
    def _project_dedup_cells_batch_1_and_4(
        self, m: int, R_b: torch.Tensor, t_b: torch.Tensor, d_t: torch.Tensor, mask_t: Optional[torch.Tensor],
    ):
        """Project `(mu_b, n_b)` ONCE and run Z-buffer deduplication at BOTH `1x1` and `4x4` cells (100% bit-exact!)."""
        fx, fy, cx, cy = self.K_params
        B_p = int(R_b.shape[0])
        act = self.active[m] > 0
        mu_b = self.mu[m].unsqueeze(0).expand(B_p, -1, -1)
        n_b = self.n_obj[m].unsqueeze(0).expand(B_p, -1, -1)
        q = torch.bmm(mu_b, R_b.transpose(1, 2)) + t_b[:, None, :]
        n_c = torch.bmm(n_b, R_b.transpose(1, 2))
        cos_v = (n_c * q).sum(dim=-1) / (torch.linalg.norm(q, dim=-1) + 1e-6)
        front = act.unsqueeze(0) & (cos_v < -0.22)
        z_cl = q[:, :, 2].clamp(min=0.05)
        u = fx * q[:, :, 0] / z_cl + cx
        v = fy * q[:, :, 1] / z_cl + cy
        if mask_t is not None:
            fr_cov = act.unsqueeze(0) & (cos_v < -0.20)
            u_cov = u.round().long()
            v_cov = v.round().long()
            inb_cov = fr_cov & (q[:, :, 2] > 0.10) & (u_cov >= 0) & (u_cov < self.W) & (v_cov >= 0) & (v_cov < self.H)
            hit_cov = inb_cov & mask_t[v_cov.clamp(0, self.H - 1), u_cov.clamp(0, self.W - 1)]
            self._last_btc_cov_fr = fr_cov.sum(dim=1)
            self._last_btc_cov_hit = hit_cov.sum(dim=1)
        else:
            self._last_btc_cov_fr = None
            self._last_btc_cov_hit = None
        inb = (
            front
            & torch.isfinite(q[:, :, 2]) & (q[:, :, 2] > 0.10) & (q[:, :, 2] < 5.0)
            & torch.isfinite(u) & torch.isfinite(v)
            & (u >= 2) & (u < self.W - 2) & (v >= 2) & (v < self.H - 2)
        )
        ui = torch.where(inb, u, 0.0).round().long().clamp(0, self.W - 1)
        vi = torch.where(inb, v, 0.0).round().long().clamp(0, self.H - 1)
        zp = torch.where(inb, q[:, :, 2], 100.0)
        zp_safe = torch.where(inb, zp.clamp(min=0.05, max=100.0), 100.0)
        zp_bits = zp_safe.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sent = 1 << 62
        n_act_t = act.sum()
        n_oob_front = (front & (~inb)).sum(dim=1)

        def _dedup(pix_raw: torch.Tensor):
            key = torch.where(inb, (pix_raw << 32) | zp_bits, sent)
            key_s, order = torch.sort(key, dim=1)
            pix_s = key_s >> 32
            is_inb_s = key_s < sent
            diff_prev = torch.ones_like(is_inb_s)
            diff_prev[:, 1:] = pix_s[:, 1:] != pix_s[:, :-1]
            is_closest = is_inb_s & diff_prev
            ui_s = torch.gather(ui, 1, order)
            vi_s = torch.gather(vi, 1, order)
            zp_s = torch.gather(zp, 1, order)
            zo_s = d_t[vi_s, ui_s]
            valid_u = is_closest & torch.isfinite(zo_s) & (zo_s > 0.10) & (zo_s < 5.0)
            if mask_t is not None:
                valid_u = valid_u & mask_t[vi_s, ui_s]
            n_front_t = (is_closest.sum(dim=1) + n_oob_front).clamp(min=1)
            return pix_s, ui_s, vi_s, zp_s, zo_s, order, valid_u, n_act_t, n_front_t

        gw4 = (self.W + 3) // 4
        out1 = _dedup(vi * self.W + ui)
        out4 = _dedup((vi // 4) * gw4 + (ui // 4))
        return out1, out4

    def _project_dedup_cells_batch(
        self, m: int, R_b: torch.Tensor, t_b: torch.Tensor, d_t: torch.Tensor, mask_t: Optional[torch.Tensor],
        cell_px: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched (B, N) Z-buffer closest front-facing surfel projection per (cell_px x cell_px) cell."""
        fx, fy, cx, cy = self.K_params
        B_p = int(R_b.shape[0])
        act = self.active[m] > 0
        mu_b = self.mu[m].unsqueeze(0).expand(B_p, -1, -1)
        n_b = self.n_obj[m].unsqueeze(0).expand(B_p, -1, -1)
        q = torch.bmm(mu_b, R_b.transpose(1, 2)) + t_b[:, None, :]
        n_c = torch.bmm(n_b, R_b.transpose(1, 2))
        front = act.unsqueeze(0) & (((n_c * q).sum(dim=-1) / (torch.linalg.norm(q, dim=-1) + 1e-6)) < -0.22)
        z_cl = q[:, :, 2].clamp(min=0.05)
        u = fx * q[:, :, 0] / z_cl + cx
        v = fy * q[:, :, 1] / z_cl + cy
        inb = (
            front
            & torch.isfinite(q[:, :, 2]) & (q[:, :, 2] > 0.10) & (q[:, :, 2] < 5.0)
            & torch.isfinite(u) & torch.isfinite(v)
            & (u >= 2) & (u < self.W - 2) & (v >= 2) & (v < self.H - 2)
        )
        ui = torch.where(inb, u, 0.0).round().long().clamp(0, self.W - 1)
        vi = torch.where(inb, v, 0.0).round().long().clamp(0, self.H - 1)
        zp = torch.where(inb, q[:, :, 2], 100.0)
        if cell_px > 1:
            gw = (self.W + cell_px - 1) // cell_px
            pix = (vi // cell_px) * gw + (ui // cell_px)
        else:
            pix = vi * self.W + ui
        zp_safe = torch.where(inb, zp.clamp(min=0.05, max=100.0), 100.0)
        zp_bits = zp_safe.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sent = 1 << 62
        key = torch.where(inb, (pix << 32) | zp_bits, sent)
        key_s, order = torch.sort(key, dim=1)
        pix_s = key_s >> 32
        is_inb_s = key_s < sent
        diff_prev = torch.ones_like(is_inb_s)
        diff_prev[:, 1:] = pix_s[:, 1:] != pix_s[:, :-1]
        is_closest = is_inb_s & diff_prev

        ui_s = torch.gather(ui, 1, order)
        vi_s = torch.gather(vi, 1, order)
        zp_s = torch.gather(zp, 1, order)
        zo_s = d_t[vi_s, ui_s]
        valid_u = is_closest & torch.isfinite(zo_s) & (zo_s > 0.10) & (zo_s < 5.0)
        if mask_t is not None:
            valid_u = valid_u & mask_t[vi_s, ui_s]
        n_act_t = act.sum()
        n_front_t = (is_closest.sum(dim=1) + (front & (~inb)).sum(dim=1)).clamp(min=1)
        return pix_s, ui_s, vi_s, zp_s, zo_s, order, valid_u, n_act_t, n_front_t

    @torch.no_grad()
    def _intersect_pair_cells_fast(
        self, pix_a: torch.Tensor, val_a: torch.Tensor, pix_b: torch.Tensor, val_b: torch.Tensor, cell_px: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exception-safe O(N) common-cell intersection using pre-allocated GPU buffers without host sync."""
        if cell_px > 1:
            gh = (self.H + cell_px - 1) // cell_px
            gw = (self.W + cell_px - 1) // cell_px
            sent_p = gh * gw
        else:
            sent_p = self.H * self.W
        occ = self._occ_pair_buf
        ia = torch.where(val_a, pix_a, sent_p)
        ib = torch.where(val_b, pix_b, sent_p)
        n_a = int(ia.shape[0])
        n_b = int(ib.shape[0])
        ones_a = self._occ_ones_u8[:n_a] if n_a <= int(self._occ_ones_u8.shape[0]) else torch.ones((n_a,), device=ia.device, dtype=torch.uint8)
        ones_b = self._occ_ones_u8[:n_b] if n_b <= int(self._occ_ones_u8.shape[0]) else torch.ones((n_b,), device=ib.device, dtype=torch.uint8)
        zeros_a = self._occ_zeros_u8[:n_a] if n_a <= int(self._occ_zeros_u8.shape[0]) else torch.zeros((n_a,), device=ia.device, dtype=torch.uint8)
        zeros_b = self._occ_zeros_u8[:n_b] if n_b <= int(self._occ_zeros_u8.shape[0]) else torch.zeros((n_b,), device=ib.device, dtype=torch.uint8)
        try:
            occ[0].scatter_(0, ia, ones_a)
            occ[1].scatter_(0, ib, ones_b)
            occ[:, sent_p : sent_p + 1].zero_()
            in_ab = val_a & (occ[1].gather(0, ia) > 0)
            in_ba = val_b & (occ[0].gather(0, ib) > 0)
            return in_ab, in_ba
        finally:
            occ[0].scatter_(0, ia, zeros_a)
            occ[1].scatter_(0, ib, zeros_b)
            occ[:, sent_p : sent_p + 1].zero_()

    @torch.no_grad()
    def _pair_joint_common_masks(
        self,
        m: int,
        pix_a: torch.Tensor, ui_a: torch.Tensor, vi_a: torch.Tensor, zp_a: torch.Tensor, zo_a: torch.Tensor, idx_a: torch.Tensor, val_a: torch.Tensor,
        pix_b: torch.Tensor, ui_b: torch.Tensor, vi_b: torch.Tensor, zp_b: torch.Tensor, zo_b: torch.Tensor, idx_b: torch.Tensor, val_b: torch.Tensor,
        chroma_t: torch.Tensor,
        rgb_t: Optional[torch.Tensor],
        cell_px: int,
    ) -> Tuple[
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor,
    ]:
        """Compute geometric common cells AND strictly jointly valid paired appearance cell sets (ZNCC & chroma).

        Packs all 4 boolean channels (`val`, `real&c_ok`, `real&derr<25mm&c_ok`, `real&derr<15mm&rgb_ok`) into a
        single uint8 bitmask so all 4 cell intersections execute in ONE exception-safe O(N) GPU scatter/gather pass
        instead of 4 separate passes (100% bit-exact equivalent!).
        """
        derr_a = (torch.where(val_a, zo_a, zp_a) - zp_a).abs()
        derr_b = (torch.where(val_b, zo_b, zp_b) - zp_b).abs()
        real_a = val_a & (self.is_prior[m][idx_a] == 0)
        real_b = val_b & (self.is_prior[m][idx_b] == 0)

        c_obs_a = chroma_t[vi_a, ui_a]
        c_mod_a = self.surfel_chroma[m][idx_a]
        c_ok_a = torch.isfinite(c_obs_a).all(dim=-1) & torch.isfinite(c_mod_a).all(dim=-1) & ((c_mod_a[:, 0] > 0.01) | (c_mod_a[:, 1] > 0.01))
        c_obs_b = chroma_t[vi_b, ui_b]
        c_mod_b = self.surfel_chroma[m][idx_b]
        c_ok_b = torch.isfinite(c_obs_b).all(dim=-1) & torch.isfinite(c_mod_b).all(dim=-1) & ((c_mod_b[:, 0] > 0.01) | (c_mod_b[:, 1] > 0.01))

        ro_a = real_a & c_ok_a
        ro_b = real_b & c_ok_b
        cg_a = ro_a & (derr_a < 0.025)
        cg_b = ro_b & (derr_b < 0.025)
        bits_a = val_a.to(torch.uint8) | (ro_a.to(torch.uint8) << 1) | (cg_a.to(torch.uint8) << 2)
        bits_b = val_b.to(torch.uint8) | (ro_b.to(torch.uint8) << 1) | (cg_b.to(torch.uint8) << 2)
        if rgb_t is not None:
            rgb_ok_a = torch.isfinite(rgb_t[vi_a, ui_a]).all(dim=-1) & torch.isfinite(self.surfel_lum[m][idx_a])
            rgb_ok_b = torch.isfinite(rgb_t[vi_b, ui_b]).all(dim=-1) & torch.isfinite(self.surfel_lum[m][idx_b])
            tr_a = real_a & (derr_a < 0.015) & rgb_ok_a
            tr_b = real_b & (derr_b < 0.015) & rgb_ok_b
            bits_a = bits_a | (tr_a.to(torch.uint8) << 3)
            bits_b = bits_b | (tr_b.to(torch.uint8) << 3)

        if cell_px > 1:
            gh = (self.H + cell_px - 1) // cell_px
            gw = (self.W + cell_px - 1) // cell_px
            sent_p = gh * gw
        else:
            sent_p = self.H * self.W
        occ = self._occ_pair_buf
        ia = torch.where(val_a, pix_a, sent_p)
        ib = torch.where(val_b, pix_b, sent_p)
        n_a = int(ia.shape[0])
        n_b = int(ib.shape[0])
        zeros_a = self._occ_zeros_u8[:n_a] if n_a <= int(self._occ_zeros_u8.shape[0]) else torch.zeros((n_a,), device=ia.device, dtype=torch.uint8)
        zeros_b = self._occ_zeros_u8[:n_b] if n_b <= int(self._occ_zeros_u8.shape[0]) else torch.zeros((n_b,), device=ib.device, dtype=torch.uint8)
        try:
            occ[0].scatter_(0, ia, bits_a)
            occ[1].scatter_(0, ib, bits_b)
            occ[:, sent_p : sent_p + 1].zero_()
            both_ab = bits_a & occ[1].gather(0, ia)
            both_ba = bits_b & occ[0].gather(0, ib)
        finally:
            occ[0].scatter_(0, ia, zeros_a)
            occ[1].scatter_(0, ib, zeros_b)
            occ[:, sent_p : sent_p + 1].zero_()

        in_ab = (both_ab & 1) != 0
        in_ba = (both_ba & 1) != 0
        jro_ab = (both_ab & 2) != 0
        jro_ba = (both_ba & 2) != 0
        jcg_ab = (both_ab & 4) != 0
        jcg_ba = (both_ba & 4) != 0
        if rgb_t is not None:
            jtr_ab = (both_ab & 8) != 0
            jtr_ba = (both_ba & 8) != 0
        else:
            jtr_ab = torch.zeros_like(in_ab)
            jtr_ba = torch.zeros_like(in_ba)
        return in_ab, in_ba, jcg_ab, jcg_ba, jro_ab, jro_ba, jtr_ab, jtr_ba

    @torch.no_grad()
    def _score_dedup_cells_batch_vec(
        self,
        m: int,
        ui_s: torch.Tensor,
        vi_s: torch.Tensor,
        zp_s: torch.Tensor,
        zo_s: torch.Tensor,
        idx_s: torch.Tensor,
        sel_mask: torch.Tensor,
        n_front_t: torch.Tensor,
        chroma_t: torch.Tensor,
        rgb_t: Optional[torch.Tensor] = None,
        app_cg_mask: Optional[torch.Tensor] = None,
        app_ro_mask: Optional[torch.Tensor] = None,
        app_tr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Batched (B, N) scoring returning (B, 15) float64 stats on GPU without host sync."""
        sel_f = sel_mask.float()
        n_valid_t = sel_f.sum(dim=1)
        zo_safe = torch.where(sel_mask, zo_s, zp_s)
        derr = (zo_safe - zp_s).abs()
        tight = sel_mask & (derr < 0.015)
        n_tight_t = tight.float().sum(dim=1)
        derr_pad = torch.where(sel_mask, derr, 1e9)
        derr_sorted = torch.sort(derr_pad, dim=1).values
        mid_idx = ((n_valid_t.long() - 1) // 2).clamp(min=0, max=derr.shape[1] - 1)
        med_d_t = torch.gather(derr_sorted, 1, mid_idx[:, None]).squeeze(1)

        is_pr = self.is_prior[m][idx_s]
        real_obs = (sel_mask & (is_pr == 0)) if app_ro_mask is None else app_ro_mask
        c_gate = (real_obs & (derr < 0.025)) if app_cg_mask is None else app_cg_mask
        c_obs = chroma_t[vi_s, ui_s]
        c_mod = self.surfel_chroma[m][idx_s]
        c_fin = torch.isfinite(c_obs).all(dim=-1) & torch.isfinite(c_mod).all(dim=-1)
        has_c = c_fin & ((c_mod[:, :, 0] > 0.01) | (c_mod[:, :, 1] > 0.01))
        cg_hc = c_gate & has_c
        ro_hc = real_obs & has_c
        c_diff_vec = torch.where(c_fin[:, :, None], c_obs - c_mod, 0.0)
        cdiff_raw = torch.linalg.norm(c_diff_vec, dim=-1)
        cdiff = torch.where(cg_hc | ro_hc, cdiff_raw, 0.0)
        n_cg_t = c_gate.float().sum(dim=1)
        n_cghc_t = cg_hc.float().sum(dim=1)
        sum_cg_t = torch.where(cg_hc, cdiff, 0.0).double().sum(dim=1)
        n_ro_t = real_obs.float().sum(dim=1)
        n_rohc_t = ro_hc.float().sum(dim=1)
        sum_ro_t = torch.where(ro_hc, cdiff, 0.0).double().sum(dim=1)

        if rgb_t is not None:
            obs_rgb = rgb_t[vi_s, ui_s].double()
            lm_raw = self.surfel_lum[m][idx_s].double()
            rgb_ok = torch.isfinite(obs_rgb).all(dim=-1) & torch.isfinite(lm_raw)
            tight_real = (tight & (is_pr == 0) & rgb_ok) if app_tr_mask is None else (app_tr_mask & rgb_ok)
            tr_f = tight_real.double()
            n_tr_t = tr_f.sum(dim=1)
            lo_raw = 0.299 * obs_rgb[:, :, 0] + 0.587 * obs_rgb[:, :, 1] + 0.114 * obs_rgb[:, :, 2]
            lo = torch.where(tight_real, lo_raw, 0.0)
            lm = torch.where(tight_real, lm_raw, 0.0)
            denom_tr = n_tr_t.clamp(min=1.0)
            mean_lo = (lo.sum(dim=1) / denom_tr)[:, None]
            mean_lm = (lm.sum(dim=1) / denom_tr)[:, None]
            loc = (lo - mean_lo) * tr_f
            lmc = (lm - mean_lm) * tr_f
            s_lo2_t = (loc * loc).sum(dim=1)
            s_lm2_t = (lmc * lmc).sum(dim=1)
            s_dot_t = (loc * lmc).sum(dim=1)
            u_min = torch.where(tight_real, ui_s, self.W).amin(dim=1)
            u_max = torch.where(tight_real, ui_s, -1).amax(dim=1)
            v_min = torch.where(tight_real, vi_s, self.H).amin(dim=1)
            v_max = torch.where(tight_real, vi_s, -1).amax(dim=1)
            span_tr_t = ((u_max - u_min).clamp(min=0) + (v_max - v_min).clamp(min=0)).double()
            tr_pad = torch.where(tight_real, derr, 1e9)
            tr_sorted = torch.sort(tr_pad, dim=1).values
            tr_mid = ((n_tr_t.long() - 1) // 2).clamp(min=0, max=derr.shape[1] - 1)
            med_tr_t = torch.where(
                n_tr_t > 0,
                torch.gather(tr_sorted, 1, tr_mid[:, None]).squeeze(1).double(),
                torch.ones((ui_s.shape[0],), device=self.device, dtype=torch.float64),
            )
        else:
            z0 = torch.zeros((ui_s.shape[0],), device=self.device, dtype=torch.float64)
            n_tr_t = s_lo2_t = s_lm2_t = s_dot_t = span_tr_t = z0
            med_tr_t = torch.ones((ui_s.shape[0],), device=self.device, dtype=torch.float64)

        return torch.stack([
            n_valid_t.double(),
            n_tight_t.double(),
            med_d_t.double(),
            n_front_t.double(),
            n_cg_t.double(),
            n_cghc_t.double(),
            sum_cg_t,
            n_ro_t.double(),
            n_rohc_t.double(),
            sum_ro_t,
            n_tr_t,
            s_lo2_t,
            s_lm2_t,
            s_dot_t,
            span_tr_t,
            med_tr_t,
        ], dim=1)

    @torch.no_grad()
    def eval_pair_common_cells(
        self,
        m: int,
        R_a: torch.Tensor, t_a: torch.Tensor,
        R_b: torch.Tensor, t_b: torch.Tensor,
        d_t: torch.Tensor, chroma_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        rgb_t: Optional[torch.Tensor] = None,
    ) -> Tuple[Tuple[float, float, float, float, int, int], Tuple[float, float, float, float, int, int], int]:
        """Compare two poses on their common depth-ordered 4x4 & 1x1 cells using the unified `_select_pair_coarse_fine` rule (1 sync!)."""
        empty = (0.0, 1.0, 1.0, 0.0, 0, 0)
        has_rgb = rgb_t is not None
        R_2 = torch.stack([R_a, R_b], dim=0)
        t_2 = torch.stack([t_a, t_b], dim=0)
        pix_4, ui_4, vi_4, zp_4, zo_4, idx_4, val_4, n_act_t, _ = self._project_dedup_cells_batch(
            m, R_2, t_2, d_t, mask_t, cell_px=4
        )
        in_ab4, in_ba4, jcg_ab4, jcg_ba4, jro_ab4, jro_ba4, jtr_ab4, jtr_ba4 = self._pair_joint_common_masks(
            m,
            pix_4[0], ui_4[0], vi_4[0], zp_4[0], zo_4[0], idx_4[0], val_4[0],
            pix_4[1], ui_4[1], vi_4[1], zp_4[1], zo_4[1], idx_4[1], val_4[1],
            chroma_t, rgb_t, cell_px=4,
        )
        pix_1, ui_1, vi_1, zp_1, zo_1, idx_1, val_1, _, nf_1 = self._project_dedup_cells_batch(
            m, R_2, t_2, d_t, mask_t, cell_px=1
        )
        in_ab1, in_ba1, jcg_ab1, jcg_ba1, jro_ab1, jro_ba1, jtr_ab1, jtr_ba1 = self._pair_joint_common_masks(
            m,
            pix_1[0], ui_1[0], vi_1[0], zp_1[0], zo_1[0], idx_1[0], val_1[0],
            pix_1[1], ui_1[1], vi_1[1], zp_1[1], zo_1[1], idx_1[1], val_1[1],
            chroma_t, rgb_t, cell_px=1,
        )
        n_comm4_t = in_ab4.sum()
        n_comm1_t = in_ab1.sum()
        derr_1 = (torch.where(val_1, zo_1, zp_1) - zp_1).abs()
        real_1 = val_1 & (self.is_prior[m][idx_1] == 0)
        ind_cg_1 = real_1 & (derr_1 < 0.025)
        ind_tr_1 = real_1 & (derr_1 < 0.015)

        # Single batched B=6 pass: [4x4 A, 4x4 B, 1x1 A, 1x1 B, indep A, indep B] -> ONE GPU->CPU transfer!
        ui_6 = torch.cat([ui_4, ui_1, ui_1], dim=0)
        vi_6 = torch.cat([vi_4, vi_1, vi_1], dim=0)
        zp_6 = torch.cat([zp_4, zp_1, zp_1], dim=0)
        zo_6 = torch.cat([zo_4, zo_1, zo_1], dim=0)
        idx_6 = torch.cat([idx_4, idx_1, idx_1], dim=0)
        sel_6 = torch.stack([in_ab4, in_ba4, in_ab1, in_ba1, val_1[0], val_1[1]], dim=0)
        nf_6 = torch.cat([
            n_comm4_t.clamp(min=1).expand(2),
            n_comm1_t.clamp(min=1).expand(2),
            nf_1,
        ], dim=0)
        app_cg_6 = torch.stack([jcg_ab4, jcg_ba4, jcg_ab1, jcg_ba1, ind_cg_1[0], ind_cg_1[1]], dim=0)
        app_ro_6 = torch.stack([jro_ab4, jro_ba4, jro_ab1, jro_ba1, real_1[0], real_1[1]], dim=0)
        app_tr_6 = torch.stack([jtr_ab4, jtr_ba4, jtr_ab1, jtr_ba1, ind_tr_1[0], ind_tr_1[1]], dim=0)
        vecs_6 = self._score_dedup_cells_batch_vec(
            m, ui_6, vi_6, zp_6, zo_6, idx_6, sel_6, nf_6, chroma_t, rgb_t=rgb_t,
            app_cg_mask=app_cg_6, app_ro_mask=app_ro_6, app_tr_mask=app_tr_6,
        )
        raw = torch.cat([
            torch.stack([n_act_t, n_comm4_t, n_comm1_t]).double(),
            vecs_6.reshape(-1),
        ]).cpu().tolist()
        if int(round(raw[0])) < 12:
            self._last_zncc_valid = False
            self._last_chroma_valid = False
            self._last_pair_zncc_valid = (False, False)
            self._last_pair_chroma_valid = (False, False)
            self._last_pair_comparable = False
            self._last_pair_tr_stats = (0, 1.0, 0, 1.0)
            return empty, empty, 0

        def _dec6(slot: int):
            sl = raw[3 + slot * 16 : 3 + (slot + 1) * 16]
            r_s, zv_s, cv_s = self._decode_score_vec(sl, has_rgb)
            ntr_s, mtr_s = self._decode_tr_stats(sl)
            return r_s, zv_s, cv_s, ntr_s, mtr_s

        n_common4 = int(round(raw[1]))
        n_common1 = int(round(raw[2]))
        ra4, zva4, cva4, ntra4, mtra4 = _dec6(0)
        rb4, zvb4, cvb4, ntrb4, mtrb4 = _dec6(1)
        ra1, zva1, cva1, ntra1, mtra1 = _dec6(2)
        rb1, zvb1, cvb1, ntrb1, mtrb1 = _dec6(3)
        chosen = self._select_pair_coarse_fine(
            n_common4, ra4, zva4, cva4, ntra4, mtra4, rb4, zvb4, cvb4, ntrb4, mtrb4,
            n_common1, ra1, zva1, cva1, ntra1, mtra1, rb1, zvb1, cvb1, ntrb1, mtrb1,
        )
        if chosen is not None:
            res_a, res_b, nc_sel, (zv_a, zv_b, cv_a, cv_b, ntra, mtra, ntrb, mtrb) = chosen
            self._last_zncc_valid = zv_b
            self._last_chroma_valid = cv_b
            self._last_pair_zncc_valid = (zv_a, zv_b)
            self._last_pair_chroma_valid = (cv_a, cv_b)
            self._last_pair_comparable = True
            self._last_pair_tr_stats = (ntra, mtra, ntrb, mtrb)
            return res_a, res_b, nc_sel

        res_a, zv_a, cv_a, ntra, mtra = _dec6(4)
        res_b, zv_b, cv_b, ntrb, mtrb = _dec6(5)
        if res_a[5] == 0:
            res_a = empty
            zv_a = cv_a = False
            ntra, mtra = 0, 1.0
        if res_b[5] == 0:
            res_b = empty
            zv_b = cv_b = False
            ntrb, mtrb = 0, 1.0
        self._last_zncc_valid = zv_b if res_b[5] > 0 else zv_a
        self._last_chroma_valid = cv_b if res_b[5] > 0 else cv_a
        self._last_pair_zncc_valid = (zv_a, zv_b)
        self._last_pair_chroma_valid = (cv_a, cv_b)
        self._last_pair_comparable = False
        self._last_pair_tr_stats = (ntra, mtra, ntrb, mtrb)
        return res_a, res_b, (n_common1 if (res_a[5] > 0 and res_b[5] > 0) else 0)

    @torch.no_grad()
    def eval_btc_bundle(
        self,
        m: int,
        R_b: torch.Tensor, t_b: torch.Tensor,
        t_t: torch.Tensor,
        R_c: torch.Tensor, t_c: torch.Tensor,
        d_t: torch.Tensor, chroma_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        rgb_t: Optional[torch.Tensor] = None,
    ) -> Tuple[
        Tuple[float, float, float, float, int, int, bool, bool],
        Tuple[float, float, float, float, int, int, bool, bool],
        Tuple[float, float, float, float, int, int, bool, bool],
        Tuple[Tuple[float, float, float, float, int, int, bool], Tuple[float, float, float, float, int, int, bool], int, Tuple[bool, bool, int, bool, bool, bool]],
        Tuple[Tuple[float, float, float, float, int, int, bool], Tuple[float, float, float, float, int, int, bool], int, Tuple[bool, bool, int, bool, bool, bool]],
    ]:
        """Evaluate B, T, C independent 1x1 metrics (with explicit zv & cv) AND jointly valid paired (T vs C), (B vs C) metrics."""
        empty8 = (0.0, 1.0, 1.0, 0.0, 0, 0, False, False)
        empty7 = (0.0, 1.0, 1.0, 0.0, 0, 0, False)
        empty_meta = (False, False, 0, False, False, False, 0, 1.0, 0, 1.0)
        has_rgb = rgb_t is not None
        R_3 = torch.stack([R_b, R_b, R_c], dim=0)
        t_3 = torch.stack([t_b, t_t, t_c], dim=0)

        # 1. Project B, T, C ONCE and deduplicate at 1x1 AND 4x4 (100% bit-exact!)
        (pix_1, ui_1, vi_1, zp_1, zo_1, idx_1, val_1, n_act_t, nf_1), (
            pix_4, ui_4, vi_4, zp_4, zo_4, idx_4, val_4, _, _
        ) = self._project_dedup_cells_batch_1_and_4(m, R_3, t_3, d_t, mask_t)
        # 2. Compute 4-bit joint appearance bitmasks ONCE for all 6 views [B1, T1, C1, B4, T4, C4] (100% bit-exact!)
        ui_6 = torch.cat([ui_1, ui_4], dim=0)
        vi_6 = torch.cat([vi_1, vi_4], dim=0)
        zp_6 = torch.cat([zp_1, zp_4], dim=0)
        zo_6 = torch.cat([zo_1, zo_4], dim=0)
        idx_6 = torch.cat([idx_1, idx_4], dim=0)
        val_6 = torch.cat([val_1, val_4], dim=0)
        derr_6 = (torch.where(val_6, zo_6, zp_6) - zp_6).abs()
        real_6 = val_6 & (self.is_prior[m][idx_6] == 0)
        c_obs_6 = chroma_t[vi_6, ui_6]
        c_mod_6 = self.surfel_chroma[m][idx_6]
        c_ok_6 = torch.isfinite(c_obs_6).all(dim=-1) & torch.isfinite(c_mod_6).all(dim=-1) & ((c_mod_6[:, :, 0] > 0.01) | (c_mod_6[:, :, 1] > 0.01))
        ro_6 = real_6 & c_ok_6
        cg_6 = ro_6 & (derr_6 < 0.025)
        bits_6 = val_6.to(torch.uint8) | (ro_6.to(torch.uint8) << 1) | (cg_6.to(torch.uint8) << 2)
        if has_rgb:
            rgb_ok_6 = torch.isfinite(rgb_t[vi_6, ui_6]).all(dim=-1) & torch.isfinite(self.surfel_lum[m][idx_6])
            tr_6 = real_6 & (derr_6 < 0.015) & rgb_ok_6
            bits_6 = bits_6 | (tr_6.to(torch.uint8) << 3)
        ind_cg_1 = real_6[:3] & (derr_6[:3] < 0.025)
        ind_tr_1 = real_6[:3] & (derr_6[:3] < 0.015)

        # Intersect (T vs C) and (B vs C) at 4x4 and 1x1 sharing C in occ[0] (exception-safe, 100% bit-exact!)
        occ = self._occ_pair_buf
        gh4 = (self.H + 3) // 4
        gw4 = (self.W + 3) // 4
        sent4 = gh4 * gw4
        sent1 = self.H * self.W
        ib4 = torch.where(val_4[0], pix_4[0], sent4)
        it4 = torch.where(val_4[1], pix_4[1], sent4)
        ic4 = torch.where(val_4[2], pix_4[2], sent4)
        ib1 = torch.where(val_1[0], pix_1[0], sent1)
        it1 = torch.where(val_1[1], pix_1[1], sent1)
        ic1 = torch.where(val_1[2], pix_1[2], sent1)
        n_s = int(ib4.shape[0])
        z_s = self._occ_zeros_u8[:n_s] if n_s <= int(self._occ_zeros_u8.shape[0]) else torch.zeros((n_s,), device=ib4.device, dtype=torch.uint8)
        b_b1, b_t1, b_c1, b_b4, b_t4, b_c4 = bits_6[0], bits_6[1], bits_6[2], bits_6[3], bits_6[4], bits_6[5]
        try:
            # 4x4 pass: scatter C4 once into occ[0], intersect with T4 then B4 via occ[1]
            occ[0].scatter_(0, ic4, b_c4)
            occ[0, sent4 : sent4 + 1].zero_()
            occ[1].scatter_(0, it4, b_t4)
            occ[1, sent4 : sent4 + 1].zero_()
            both_tc4 = b_t4 & occ[0].gather(0, it4)
            both_ct4 = b_c4 & occ[1].gather(0, ic4)
            occ[1].scatter_(0, it4, z_s)
            occ[1].scatter_(0, ib4, b_b4)
            occ[1, sent4 : sent4 + 1].zero_()
            both_bc4 = b_b4 & occ[0].gather(0, ib4)
            both_cb4 = b_c4 & occ[1].gather(0, ic4)
        finally:
            occ[0].scatter_(0, ic4, z_s)
            occ[1].scatter_(0, it4, z_s)
            occ[1].scatter_(0, ib4, z_s)
            occ[:, sent4 : sent4 + 1].zero_()
        try:
            # 1x1 pass: scatter C1 once into occ[0], intersect with T1 then B1 via occ[1]
            occ[0].scatter_(0, ic1, b_c1)
            occ[0, sent1 : sent1 + 1].zero_()
            occ[1].scatter_(0, it1, b_t1)
            occ[1, sent1 : sent1 + 1].zero_()
            both_tc1 = b_t1 & occ[0].gather(0, it1)
            both_ct1 = b_c1 & occ[1].gather(0, ic1)
            occ[1].scatter_(0, it1, z_s)
            occ[1].scatter_(0, ib1, b_b1)
            occ[1, sent1 : sent1 + 1].zero_()
            both_bc1 = b_b1 & occ[0].gather(0, ib1)
            both_cb1 = b_c1 & occ[1].gather(0, ic1)
        finally:
            occ[0].scatter_(0, ic1, z_s)
            occ[1].scatter_(0, it1, z_s)
            occ[1].scatter_(0, ib1, z_s)
            occ[:, sent1 : sent1 + 1].zero_()

        both_8 = torch.stack([both_tc4, both_ct4, both_bc4, both_cb4, both_tc1, both_ct1, both_bc1, both_cb1], dim=0)
        in_8 = (both_8 & 1) != 0
        jro_8 = (both_8 & 2) != 0
        jcg_8 = (both_8 & 4) != 0
        jtr_8 = ((both_8 & 8) != 0) if has_rgb else torch.zeros_like(in_8)
        nc_tc4 = in_8[0].sum()
        nc_bc4 = in_8[2].sum()
        nc_tc1 = in_8[4].sum()
        nc_bc1 = in_8[6].sum()

        # 3. Score ALL 11 views in ONE batched (11, N) scoring pass & ONE GPU->CPU transfer!
        # [0:B_1x1, 1:T_1x1, 2:C_1x1, 3:T_tc4, 4:C_tc4, 5:B_bc4, 6:C_bc4, 7:T_tc1, 8:C_tc1, 9:B_bc1, 10:C_bc1]
        i4 = self._btc_i4
        ui_all = torch.cat([ui_1, ui_4.index_select(0, i4), ui_1.index_select(0, i4)], dim=0)
        vi_all = torch.cat([vi_1, vi_4.index_select(0, i4), vi_1.index_select(0, i4)], dim=0)
        zp_all = torch.cat([zp_1, zp_4.index_select(0, i4), zp_1.index_select(0, i4)], dim=0)
        zo_all = torch.cat([zo_1, zo_4.index_select(0, i4), zo_1.index_select(0, i4)], dim=0)
        idx_all = torch.cat([idx_1, idx_4.index_select(0, i4), idx_1.index_select(0, i4)], dim=0)
        sel_all = torch.cat([val_1, in_8], dim=0)
        app_cg_all = torch.cat([ind_cg_1, jcg_8], dim=0)
        app_ro_all = torch.cat([real_6[:3], jro_8], dim=0)
        app_tr_all = torch.cat([ind_tr_1, jtr_8], dim=0)
        nf_all = torch.cat([
            nf_1,
            torch.stack([
                nc_tc4.clamp(min=1), nc_tc4.clamp(min=1),
                nc_bc4.clamp(min=1), nc_bc4.clamp(min=1),
                nc_tc1.clamp(min=1), nc_tc1.clamp(min=1),
                nc_bc1.clamp(min=1), nc_bc1.clamp(min=1),
            ]),
        ], dim=0)
        vecs_11 = self._score_dedup_cells_batch_vec(
            m, ui_all, vi_all, zp_all, zo_all, idx_all, sel_all, nf_all, chroma_t, rgb_t=rgb_t,
            app_cg_mask=app_cg_all, app_ro_mask=app_ro_all, app_tr_mask=app_tr_all,
        )
        cov_tail = (
            torch.cat([self._last_btc_cov_fr.double(), self._last_btc_cov_hit.double()])
            if (self._last_btc_cov_fr is not None and self._last_btc_cov_hit is not None)
            else torch.zeros((6,), device=self.device, dtype=torch.float64)
        )
        raw = torch.cat([
            torch.stack([n_act_t, nc_tc4, nc_bc4, nc_tc1, nc_bc1]).double(),
            vecs_11.reshape(-1),
            cov_tail,
        ]).cpu().tolist()
        n_act = int(round(raw[0]))
        if mask_t is not None:
            if n_act < 12:
                self._last_btc_covs = (0.0, 0.0, 0.0)
            else:
                cb_off = 5 + 11 * 16
                self._last_btc_covs = tuple(
                    (float(raw[cb_off + 3 + i]) / float(raw[cb_off + i])) if int(round(raw[cb_off + i])) >= 10 else 0.0
                    for i in range(3)
                )
        else:
            self._last_btc_covs = (1.0, 1.0, 1.0)
        if n_act < 12:
            return empty8, empty8, empty8, (empty7, empty7, 0, empty_meta), (empty7, empty7, 0, empty_meta)

        def _dec(slot: int):
            base = 5 + slot * 16
            sl = raw[base : base + 16]
            res, zv, cv = self._decode_score_vec(sl, has_rgb)
            ntr, mtr = self._decode_tr_stats(sl)
            return res, zv, cv, ntr, mtr

        rb_i, zvb_i, cvb_i, ntrb_i, mtrb_i = _dec(0)
        rt_i, zvt_i, cvt_i, ntrt_i, mtrt_i = _dec(1)
        rc_i, zvc_i, cvc_i, ntrc_i, mtrc_i = _dec(2)
        ind_b = (*rb_i, zvb_i, cvb_i)
        ind_t = (*rt_i, zvt_i, cvt_i)
        ind_c = (*rc_i, zvc_i, cvc_i)

        def _resolve_pair(
            nc4: int, s4a: int, s4b: int, nc1: int, s1a: int, s1b: int,
            ia, zva_i, cva_i, ntra_i, mtra_i,
            ib, zvb_i2, cvb_i2, ntrb_i2, mtrb_i2,
        ):
            ra4, zva4, cva4, ntra4, mtra4 = _dec(s4a) if nc4 >= 16 else ((0.0, 1.0, 1.0, 0.0, 0, 0), False, False, 0, 1.0)
            rb4, zvb4, cvb4, ntrb4, mtrb4 = _dec(s4b) if nc4 >= 16 else ((0.0, 1.0, 1.0, 0.0, 0, 0), False, False, 0, 1.0)
            ra1, zva1, cva1, ntra1, mtra1 = _dec(s1a) if nc1 >= 16 else ((0.0, 1.0, 1.0, 0.0, 0, 0), False, False, 0, 1.0)
            rb1, zvb1, cvb1, ntrb1, mtrb1 = _dec(s1b) if nc1 >= 16 else ((0.0, 1.0, 1.0, 0.0, 0, 0), False, False, 0, 1.0)
            chosen = self._select_pair_coarse_fine(
                nc4, ra4, zva4, cva4, ntra4, mtra4, rb4, zvb4, cvb4, ntrb4, mtrb4,
                nc1, ra1, zva1, cva1, ntra1, mtra1, rb1, zvb1, cvb1, ntrb1, mtrb1,
            )
            if chosen is not None:
                ra_c, rb_c, nc_c, (zva_c, zvb_c, cva_c, cvb_c, ntra_c, mtra_c, ntrb_c, mtrb_c) = chosen
                return (*ra_c, zva_c), (*rb_c, zvb_c), nc_c, (zva_c, zvb_c, nc_c, cva_c, cvb_c, True, ntra_c, mtra_c, ntrb_c, mtrb_c)
            ra_out = ia if ia[5] > 0 else (0.0, 1.0, 1.0, 0.0, 0, 0)
            rb_out = ib if ib[5] > 0 else (0.0, 1.0, 1.0, 0.0, 0, 0)
            zva_o = zva_i if ia[5] > 0 else False
            cva_o = cva_i if ia[5] > 0 else False
            ntra_o = ntra_i if ia[5] > 0 else 0
            mtra_o = mtra_i if ia[5] > 0 else 1.0
            zvb_o = zvb_i2 if ib[5] > 0 else False
            cvb_o = cvb_i2 if ib[5] > 0 else False
            ntrb_o = ntrb_i2 if ib[5] > 0 else 0
            mtrb_o = mtrb_i2 if ib[5] > 0 else 1.0
            nc_o = nc1 if (ia[5] > 0 and ib[5] > 0) else 0
            return (*ra_out, zva_o), (*rb_out, zvb_o), nc_o, (zva_o, zvb_o, nc_o, cva_o, cvb_o, False, ntra_o, mtra_o, ntrb_o, mtrb_o)

        tc_pack = _resolve_pair(
            int(round(raw[1])), 3, 4, int(round(raw[3])), 7, 8,
            rt_i, zvt_i, cvt_i, ntrt_i, mtrt_i,
            rc_i, zvc_i, cvc_i, ntrc_i, mtrc_i,
        )
        bc_pack = _resolve_pair(
            int(round(raw[2])), 5, 6, int(round(raw[4])), 9, 10,
            rb_i, zvb_i, cvb_i, ntrb_i, mtrb_i,
            rc_i, zvc_i, cvc_i, ntrc_i, mtrc_i,
        )
        return ind_b, ind_t, ind_c, tc_pack, bc_pack

    @torch.no_grad()
    def eval_pair_common_cells_with_valid(
        self,
        m: int,
        R_a: torch.Tensor, t_a: torch.Tensor,
        R_b: torch.Tensor, t_b: torch.Tensor,
        d_t: torch.Tensor, chroma_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        rgb_t: Optional[torch.Tensor] = None,
    ) -> Tuple[Tuple[float, float, float, float, int, int, bool], Tuple[float, float, float, float, int, int, bool], int]:
        """Same as eval_pair_common_cells, returning explicit per-pose zncc_valid booleans."""
        ra, rb, nc = self.eval_pair_common_cells(m, R_a, t_a, R_b, t_b, d_t, chroma_t, mask_t, rgb_t=rgb_t)
        zv_a, zv_b = getattr(self, "_last_pair_zncc_valid", (False, False))
        return (*ra, bool(zv_a)), (*rb, bool(zv_b)), int(nc)

    @torch.no_grad()
    def _prep_flow_and_sdf_batch(
        self, active_ms: List[int], cur_gray: np.ndarray, d_t: torch.Tensor, mask_u8s: List[Optional[np.ndarray]],
    ) -> None:
        """Zero-sync fixed-shape GPU topk K-object flow + batched SDF prep (ONE D2H transfer for ALL K objects!)."""
        for m in active_ms:
            self.flow_cnt[m] = 0
        fx, fy, cx, cy = self.K_params
        H_im, W_im = self.H, self.W
        max_pts = 72
        lk_win = (11, 11)
        lk_lvl = 2

        if self.prev_gray is not None and (self.w_reproj > 0.0 or self.w_pt3d > 0.0) and active_ms:
            # Stage 1 (Pure fixed-shape GPU, ZERO torch.nonzero / .numel() / .any() syncs!):
            m_idx = torch.tensor(active_ms, device=self.device, dtype=torch.long)
            B_a = len(active_ms)
            R_b = self.R_all[m_idx].view(B_a, 3, 3)            # (B, 3, 3)
            t_b = self.t_all[m_idx]                             # (B, 3)
            mu_b = self.mu[m_idx]                               # (B, N, 3)
            n_b = self.n_obj[m_idx]                             # (B, N, 3)
            act_b = self.active[m_idx] > 0                      # (B, N)

            q0 = torch.bmm(mu_b, R_b.transpose(1, 2)) + t_b[:, None, :]   # (B, N, 3)
            n0 = torch.bmm(n_b, R_b.transpose(1, 2))                      # (B, N, 3)
            front = ((n0 * q0).sum(dim=-1) / (torch.linalg.norm(q0, dim=-1) + 1e-6)) < -0.25
            z_cl = q0[:, :, 2].clamp(min=0.05)
            u0 = fx * q0[:, :, 0] / z_cl + cx
            v0 = fy * q0[:, :, 1] / z_cl + cy
            inb = act_b & front & (q0[:, :, 2] > 0.12) & (u0 >= 4) & (u0 < W_im - 4) & (v0 >= 4) & (v0 < H_im - 4)
            if self._has_prev_depth:
                u0i = u0.round().long().clamp(0, W_im - 1)
                v0i = v0.round().long().clamp(0, H_im - 1)
                zp0 = self.prev_depth_gpu[v0i, u0i]
                inb = inb & (zp0 > 0.10) & ((zp0 - q0[:, :, 2]).abs() < 0.014)

            k_sel = min(max_pts, self.N)
            hash_b = self._flow_hash.unsqueeze(0).expand(B_a, -1)
            sc = torch.where(inb, hash_b, torch.zeros_like(hash_b))
            top_v, top_idx = torch.topk(sc, k=k_sel, dim=1, sorted=False)  # (B, k_sel)
            u_sel = torch.gather(u0, 1, top_idx)
            v_sel = torch.gather(v0, 1, top_idx)
            z_sel = torch.gather(q0[:, :, 2], 1, top_idx)
            # ONE single D2H transfer for ALL K objects combined!
            pack_cpu = torch.stack([u_sel, v_sel, top_v], dim=-1).cpu().numpy().astype(np.float32)  # (B, k_sel, 3)

            # Stage 2: Fast CPU PyrLK per object + single H2D upload per valid object
            for bi, m in enumerate(active_ms):
                row = pack_cpu[bi]
                vm = row[:, 2] > 0.0
                if int(vm.sum()) < 8:
                    continue
                valid_pos = np.where(vm)[0]
                p0 = row[valid_pos, :2]
                pm_er = self.prev_masks_er[m] if (self.prev_mask_step[m] == self._camera_step - 1) else None
                if self.use_masks_after_init and pm_er is not None:
                    ui0 = np.clip(np.round(p0[:, 0]).astype(int), 0, W_im - 1)
                    vi0 = np.clip(np.round(p0[:, 1]).astype(int), 0, H_im - 1)
                    keep0 = pm_er[vi0, ui0] > 0
                    if int(keep0.sum()) < 6:
                        continue
                    valid_pos = valid_pos[keep0]
                    p0 = p0[keep0]
                rx0 = max(0, int(p0[:, 0].min()) - 36); rx1 = min(W_im, int(p0[:, 0].max()) + 36)
                ry0 = max(0, int(p0[:, 1].min()) - 36); ry1 = min(H_im, int(p0[:, 1].max()) + 36)
                if (rx1 - rx0) < 24 or (ry1 - ry0) < 24:
                    continue
                p0_loc = p0 - np.array([[rx0, ry0]], dtype=np.float32)
                g0_c = self.prev_gray[ry0:ry1, rx0:rx1]
                g1_c = cur_gray[ry0:ry1, rx0:rx1]
                p1_loc, st1, _ = cv2.calcOpticalFlowPyrLK(g0_c, g1_c, p0_loc, None, winSize=lk_win, maxLevel=lk_lvl)
                p0_b, st2, _ = cv2.calcOpticalFlowPyrLK(g1_c, g0_c, p1_loc, None, winSize=lk_win, maxLevel=lk_lvl)
                p1 = p1_loc + np.array([[rx0, ry0]], dtype=np.float32)
                fb_err = np.linalg.norm(p0_loc - p0_b, axis=-1)
                ok = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < 0.85)
                ok &= (p1[:, 0] >= 3) & (p1[:, 0] < W_im - 3) & (p1[:, 1] >= 3) & (p1[:, 1] < H_im - 3)
                if self.use_masks_after_init and self._cur_masks_er[m] is not None:
                    m_chk = self._cur_masks_er[m]
                    ui1 = np.clip(np.round(p1[:, 0]).astype(int), 0, W_im - 1)
                    vi1 = np.clip(np.round(p1[:, 1]).astype(int), 0, H_im - 1)
                    ok &= (m_chk[vi1, ui1] > 0)
                ok &= (np.linalg.norm(p1 - p0, axis=-1) < 32.0)
                if int(ok.sum()) >= 6:
                    df = p1[ok] - p0[ok]
                    med_df = np.median(df, axis=0)
                    mad = np.linalg.norm(df - med_df[None], axis=-1)
                    ok_local = np.where(ok)[0][mad < max(3.0, 2.2 * np.median(mad) + 1.0)]
                    cnt = min(256, len(ok_local))
                    if cnt >= 6:
                        sel_k = torch.as_tensor(valid_pos[ok_local[:cnt]], device=self.device, dtype=torch.long)
                        surf_ids = top_idx[bi, sel_k]
                        self.flow_mu[m, :cnt] = self.mu[m, surf_ids]
                        uv_t = torch.as_tensor(p1[ok_local[:cnt]], device=self.device, dtype=torch.float32)
                        self.flow_uv[m, :cnt] = uv_t
                        ui_t = uv_t[:, 0].round().long().clamp(0, W_im - 1)
                        vi_t = uv_t[:, 1].round().long().clamp(0, H_im - 1)
                        zt = d_t[vi_t, ui_t]
                        z_pf = z_sel[bi, sel_k]
                        p3ok = (zt > 0.12) & ((zt - z_pf).abs() < 0.025)
                        self.flow_p3ok[m, :cnt] = p3ok.to(torch.uint8)
                        self.flow_p3d[m, :cnt, 0] = (uv_t[:, 0] - cx) * zt / fx
                        self.flow_p3d[m, :cnt, 1] = (uv_t[:, 1] - cy) * zt / fy
                        self.flow_p3d[m, :cnt, 2] = zt
                        self.flow_cnt[m] = cnt

        # Stage 3: Batched SDF interpolation across ALL masked active objects in ONE GPU op!
        sdf_ms: List[int] = []
        sdf_q_list: List[np.ndarray] = []
        for m in active_ms:
            if self.w_sil > 0.0 and self.use_masks_after_init and mask_u8s[m] is not None:
                m_q = cv2.resize(mask_u8s[m], (W_im // 4, H_im // 4), interpolation=cv2.INTER_NEAREST)
                sdf_q_list.append(cv2.distanceTransform((m_q == 0).astype(np.uint8), cv2.DIST_L2, 3) * 4.0)
                sdf_ms.append(m)
            else:
                self.sdf_d[m].zero_()
        if sdf_ms:
            dq_b = torch.from_numpy(np.stack(sdf_q_list, axis=0)).to(self.device, non_blocking=True)[:, None]
            df_b = F.interpolate(dq_b, size=(H_im, W_im), mode="bilinear", align_corners=False)[:, 0]
            for bi, m in enumerate(sdf_ms):
                df = df_b[bi]
                self.sdf_d[m].copy_(df)
                self.sdf_gx[m, :, 1:-1] = 0.5 * (df[:, 2:] - df[:, :-2])
                self.sdf_gy[m, 1:-1, :] = 0.5 * (df[2:, :] - df[:-2, :])

    @torch.no_grad()
    def _prep_flow_and_sdf(
        self, m: int, cur_gray: np.ndarray, d_t: torch.Tensor, mask_u8: Optional[np.ndarray],
    ) -> None:
        mask_arr: List[Optional[np.ndarray]] = [None] * self.K_obj
        mask_arr[m] = mask_u8
        self._prep_flow_and_sdf_batch([m], cur_gray, d_t, mask_arr)

    @torch.no_grad()
    def _run_cuda_4ch_solver(
        self, rgb_t: torch.Tensor, d_t: torch.Tensor, n_iters: int = 8,
        use_flow: bool = True, use_sil: bool = True, use_anchor: bool = False,
        lam_rot_floor: Optional[float] = None, lam_trans_floor: Optional[float] = None,
        use_frame_mask: Optional[bool] = None,
        skip_prep: bool = False,
        active_objs: Optional[List[int]] = None,
    ) -> None:
        stream = torch.cuda.current_stream().cuda_stream
        H_im, W_im = self.H, self.W
        tiles_x, tiles_y = (W_im + 15) // 16, (H_im + 15) // 16
        fx, fy, cx, cy = self.K_params

        saved_R = self.R_all.clone() if active_objs is not None else None
        saved_t = self.t_all.clone() if active_objs is not None else None
        self.R_prev.copy_(self.R_all)
        self.t_prev.copy_(self.t_all)

        if not skip_prep:
            self.real_cuda.launch(
                self.real_cuda.k_prep_real, (tiles_x, tiles_y, 1), (16, 16, 1),
                [rgb_t, d_t, self.bufs["lab"], self.chroma_img, self.bufs["pts"], self.bufs["norm"], self.bufs["good_n"],
                 H_im, W_im, fx, fy, cx, cy, 0.015], stream,
            )
            self._last_prep_done = True

        # Per-object mask validity: an unmasked/entering object NEVER strips masking/silhouette from incumbents!
        any_mask_valid = self.use_masks_after_init and any(self._mask_valid_py)
        if use_frame_mask is False:
            obs_m = None
            m_valid_arg = None
        elif use_frame_mask is True:
            obs_m = self.obs_mask_buf
            m_valid_arg = self.mask_valid_buf if any_mask_valid else None
        else:
            obs_m = self.obs_mask_buf if any_mask_valid else None
            m_valid_arg = self.mask_valid_buf if any_mask_valid else None

        min_robj = 0.0 if (obs_m is not None or self.disable_em_weights) else 0.30
        wr = self.w_reproj if use_flow else 0.0
        wp = self.w_pt3d if use_flow else 0.0
        ws = self.w_sil if (use_sil and obs_m is not None) else 0.0
        wc = self.w_chroma
        lrf = self.lam_rot_floor if lam_rot_floor is None else lam_rot_floor
        ltf = self.lam_trans_floor if lam_trans_floor is None else lam_trans_floor
        R_anc = self.R_anc if use_anchor else None
        t_anc = self.t_anc if use_anchor else None
        w_anc = self.w_anc if use_anchor else None

        if self.disable_em_weights:
            self.bufs["r_obj"].fill_(1.0)
            self.bufs["r_occ"].zero_()
        active_proj = self._visible_active_mask() if (not self.disable_em_weights) else None

        for it in range(n_iters):
            if (not self.disable_em_weights) and (it == 0 or it == 4):
                self.bufs["tile_counts"].zero_()
                self.engine._launch(
                    self.engine.k_proj, ((self.N + 255) // 256, self.K_obj, 1), (256, 1, 1),
                    [self.mu, self.n_obj, self.scale, self.area, self.log_odds, active_proj,
                     self.R_all, self.t_all, self.bufs["proj_buf"], self.bufs["tile_counts"], self.bufs["tile_lists"],
                     self.K_obj, self.N, H_im, W_im, tiles_x, tiles_y, fx, fy, cx, cy, 0.0012, 0.25], stream,
                )
                self.engine._launch(
                    self.engine.k_estep, (tiles_x, tiles_y, 1), (16, 16, 1),
                    [self.bufs["lab"], d_t, self.bufs["proj_buf"], self.hist_obj, self.bg_hist,
                     self.bg_z_med, self.bg_z_std, self.gammas, self.bufs["tile_counts"], self.bufs["tile_lists"],
                     self.bufs["r_obj"], self.bufs["r_occ"], self.bufs["alpha"],
                     self.K_obj, self.N, H_im, W_im, tiles_x, tiles_y, 0.10], stream,
                )
            dist_gate = 0.028 if it < 3 else 0.016
            self.real_cuda.launch(
                self.real_cuda.k_mstep_4ch, (self.K_obj, 1, 1), (256, 1, 1),
                [self.mu, self.n_obj, self.tau, self.log_odds, self.active, self.surfel_chroma,
                 self.R_all, self.t_all, self.c_obj, self.gammas,
                 self.bufs["pts"], self.bufs["norm"], d_t, self.chroma_img, self.bufs["good_n"],
                 self.bufs["r_obj"], self.bufs["r_occ"], obs_m,
                 self.flow_mu, self.flow_uv, self.flow_p3d, self.flow_p3ok, self.flow_cnt,
                 self.sdf_d if ws > 0.0 else None, self.sdf_gx if ws > 0.0 else None, self.sdf_gy if ws > 0.0 else None,
                 self.bufs["gH"], self.K_obj, self.N, H_im, W_im, fx, fy, cx, cy,
                 0.0012, 0.0045, dist_gate, min_robj, wr, wp, ws, wc, self.chroma_gate_sig, m_valid_arg, self.is_prior], stream,
            )
            self.real_cuda.launch(
                self.real_cuda.k_solve_prox, (1, 1, 1), (32, 1, 1),
                [self.bufs["gH"], self.c_obj, self.R_prev, self.t_prev, R_anc, t_anc, w_anc,
                 self.R_all, self.t_all,
                 self.K_obj, 0.015, self.lam_rot_min, lrf, self.lam_trans_min, ltf], stream,
            )
            if active_objs is not None:
                for j in range(self.K_obj):
                    if j not in active_objs:
                        self.R_all[j].copy_(saved_R[j])
                        self.t_all[j].copy_(saved_t[j])

    @torch.no_grad()
    def _polish_and_score_reloc(
        self, m: int, R_init: torch.Tensor, t_init: torch.Tensor,
        rgb_t: torch.Tensor, d_t: torch.Tensor,
        feat_crop: torch.Tensor, crop_box: Tuple[int, int, int, int, float, float],
        cand_mask: Optional[torch.Tensor],
        xf_matches: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[float, torch.Tensor, torch.Tensor, int]:
        stream = torch.cuda.current_stream().cuda_stream
        H_im, W_im = self.H, self.W
        tiles_x, tiles_y = (W_im + 15) // 16, (H_im + 15) // 16
        fx, fy, cx, cy = self.K_params

        R_1 = R_init.reshape(1, 9).contiguous()
        t_1 = t_init.reshape(1, 3).contiguous()
        R_p1 = R_1.clone(); t_p1 = t_1.clone()
        gm_1 = torch.ones((1,), device=self.device, dtype=torch.float32)
        om_1 = cand_mask.to(torch.uint8).unsqueeze(0).contiguous() if cand_mask is not None else None

        for it in range(8):
            if it == 0 or it == 4:
                self.reloc_bufs["tile_counts"].zero_()
                self.engine._launch(
                    self.engine.k_proj, ((self.N + 255) // 256, 1, 1), (256, 1, 1),
                    [self.mu[m : m + 1], self.n_obj[m : m + 1], self.scale[m : m + 1], self.area[m : m + 1],
                     self.log_odds[m : m + 1], self.active[m : m + 1], R_1, t_1,
                     self.reloc_bufs["proj_buf"], self.reloc_bufs["tile_counts"], self.reloc_bufs["tile_lists"],
                     1, self.N, H_im, W_im, tiles_x, tiles_y, fx, fy, cx, cy, 0.0012, 0.25], stream,
                )
                self.engine._launch(
                    self.engine.k_estep, (tiles_x, tiles_y, 1), (16, 16, 1),
                    [self.reloc_bufs["lab"], d_t, self.reloc_bufs["proj_buf"], self.hist_obj[m : m + 1], self.bg_hist,
                     self.bg_z_med, self.bg_z_std, gm_1, self.reloc_bufs["tile_counts"], self.reloc_bufs["tile_lists"],
                     self.reloc_bufs["r_obj"], self.reloc_bufs["r_occ"], self.reloc_bufs["alpha"],
                     1, self.N, H_im, W_im, tiles_x, tiles_y, 0.10], stream,
                )
            dg = 0.045 if it < 3 else 0.020
            self.real_cuda.launch(
                self.real_cuda.k_mstep_4ch, (1, 1, 1), (256, 1, 1),
                [self.mu[m : m + 1], self.n_obj[m : m + 1], self.tau[m : m + 1], self.log_odds[m : m + 1],
                 self.active[m : m + 1], self.surfel_chroma[m : m + 1], R_1, t_1, self.c_obj[m : m + 1], gm_1,
                 self.reloc_bufs["pts"], self.reloc_bufs["norm"], d_t, self.reloc_chroma_img, self.reloc_bufs["good_n"],
                 self.reloc_bufs["r_obj"], self.reloc_bufs["r_occ"], om_1,
                 None, None, None, None, None, None, None, None,
                 self.reloc_bufs["gH"], 1, self.N, H_im, W_im, fx, fy, cx, cy,
                 0.0012, 0.0045, dg, 0.0 if om_1 is not None else 0.25, 0.0, 0.0, 0.0, 0.0, self.chroma_gate_sig, None, self.is_prior[m : m + 1]], stream,
            )
            self.real_cuda.launch(
                self.real_cuda.k_solve_prox, (1, 1, 1), (32, 1, 1),
                [self.reloc_bufs["gH"], self.c_obj[m : m + 1], R_p1, t_p1, None, None, None, R_1, t_1,
                 1, 0.02, 150.0, 800.0, 500.0, 3000.0], stream,
            )

        R_ref = R_1[0].view(3, 3)
        t_ref = t_1[0]
        inl_cnt = int(self.reloc_bufs["gH"][0, 27].item())
        idx = torch.nonzero(self.active[m] > 0, as_tuple=False).squeeze(-1)
        if idx.numel() < 12:
            return -1e9, R_ref, t_ref, 0

        q = self.mu[m, idx] @ R_ref.T + t_ref
        n_c = self.n_obj[m, idx] @ R_ref.T
        front = ((n_c * q).sum(dim=-1) / (torch.linalg.norm(q, dim=-1) + 1e-6)) < -0.22
        u = fx * q[:, 0] / q[:, 2].clamp(min=0.05) + cx
        v = fy * q[:, 1] / q[:, 2].clamp(min=0.05) + cy
        inb = front & (q[:, 2] > 0.10) & (u >= 1) & (u < W_im - 1) & (v >= 1) & (v < H_im - 1)
        n_front = max(1, int(front.sum().item()))
        if int(inb.sum().item()) < 10:
            return -1e9, R_ref, t_ref, 0

        ui = u[inb].round().long()
        vi = v[inb].round().long()
        z_obs = d_t[vi, ui]
        z_pred = q[inb, 2]
        d_err = (z_obs - z_pred).abs()
        geo_ok = (z_obs > 0.10) & (d_err < 0.015)
        if cand_mask is not None:
            geo_ok = geo_ok & cand_mask[vi, ui]
        geom_inl = float(geo_ok.float().sum().item()) / float(n_front)

        # 1. Coverage-weighted 384-D DINOv2 cosine
        x0, y0, cw, ch, sx_c, sy_c = crop_box
        u_loc = u[inb] - x0
        v_loc = v[inb] - y0
        in_crop = (u_loc >= 0) & (u_loc < cw) & (v_loc >= 0) & (v_loc < ch)
        dv = self.dino_valid[m, idx[inb]] & geo_ok & in_crop
        n_dv = int(dv.sum().item())
        dino_sc = 0.0
        if n_dv >= 8:
            f_obs = self.dino._sample_feat_bilinear(feat_crop, u_loc[dv], v_loc[dv], sx_c, sy_c)
            f_mod = self.dino_feat[m, idx[inb][dv]].float()
            mean_cos = float((f_obs * f_mod).sum(dim=-1).clamp(-1.0, 1.0).mean().item())
            cov = min(1.0, float(n_dv) / max(30.0, 0.25 * float(n_front)))
            dino_sc = 1.50 * mean_cos * (0.4 + 0.6 * cov)

        # 2. Dense Canonical Chromaticity Score
        chroma_sc = 0.0
        if geo_ok.any():
            c_obs = self.reloc_chroma_img[vi[geo_ok], ui[geo_ok]]
            c_mod = self.surfel_chroma[m, idx[inb][geo_ok]]
            has_c = (c_mod[:, 0] > 0.01) | (c_mod[:, 1] > 0.01)
            if has_c.any():
                cdiff = torch.linalg.norm(c_obs[has_c] - c_mod[has_c], dim=-1)
                chroma_sc = 1.00 * float(torch.exp(-cdiff * 10.0).mean().item()) * min(1.0, geom_inl * 2.2)

        # 3. 100%-GPU XFeat 3D->2D Landmark Reprojection Inlier Score (100% orientation-unambiguous!)
        xf_sc = 0.0
        if xf_matches is not None and xf_matches[0].shape[0] >= 4:
            p3m, p2m = xf_matches
            qm = p3m @ R_ref.T + t_ref[None, :]
            z_ok_m = qm[:, 2] > 0.10
            if z_ok_m.any():
                um = fx * qm[z_ok_m, 0] / qm[z_ok_m, 2] + cx
                vm = fy * qm[z_ok_m, 1] / qm[z_ok_m, 2] + cy
                reproj = torch.hypot(um - p2m[z_ok_m, 0], vm - p2m[z_ok_m, 1])
                n_xf_in = int((reproj < 4.5).sum().item())
                xf_sc = 2.25 * min(1.0, float(n_xf_in) / 14.0)

        mask_sc = 0.35 * cand_mask[vi, ui].float().mean().item() if cand_mask is not None else 0.0
        return geom_inl + mask_sc + dino_sc + chroma_sc + xf_sc, R_ref, t_ref, inl_cnt

    @torch.no_grad()
    def relocalize_multi_hypo(
        self, m: int, rgb_t: torch.Tensor, d_t: torch.Tensor,
        cand_mask: Optional[torch.Tensor] = None,
        min_margin_over_cur: float = -1e9,
    ) -> Tuple[bool, torch.Tensor, torch.Tensor]:
        """Anti-Flip Multi-Cue Relocalization: 4-Roll GPU XFeat Kabsch + Top-3 KF x 8 rolls + DINOv2 Kabsch."""
        fx, fy, cx, cy = self.K_params
        if cand_mask is not None:
            fg_full = cand_mask & (d_t > 0.12) & (d_t < 2.8)
        else:
            idx_proto = torch.nonzero((self.active[m] > 0) & self.dino_valid[m], as_tuple=False).squeeze(-1)
            if idx_proto.numel() >= 12:
                if idx_proto.numel() > 256:
                    idx_proto = idx_proto[:: max(1, idx_proto.numel() // 256)][:256]
                f_full, _, _ = self.dino.extract_sync(rgb_t, hi_res=True)
                Hp_f, Wp_f, _ = f_full.shape
                f_mod_p = self.dino_feat[m, idx_proto].float()
                sim_hw = (f_full.float().reshape(-1, 384) @ f_mod_p.T).max(dim=-1).values.reshape(1, 1, Hp_f, Wp_f)
                sim_up = F.interpolate(sim_hw, size=(self.H, self.W), mode="bilinear", align_corners=False)[0, 0]
                thr = max(0.52, float(sim_up.quantile(0.97).item()) - 0.06)
                z_cap = min(1.6, self.bg_z_val - 0.04) if (self._bg_ready and self.bg_z_val > 0.45) else 1.6
                fg_full = (sim_up > thr) & (d_t > 0.15) & (d_t < z_cap)
                if int(fg_full.sum().item()) < 80:
                    fg_full = (sim_up > thr) & (d_t > 0.15) & (d_t < 1.6)
                cand_mask = fg_full
            else:
                fg_full = (d_t > 0.15) & (d_t < self.bg_z_val - 0.04)
        if int(fg_full.sum().item()) < 80:
            return False, self.R_all[m].view(3, 3), self.t_all[m]

        ys_all, xs_all = torch.nonzero(fg_full, as_tuple=True)
        z_all = d_t[ys_all, xs_all]
        z_med = torch.median(z_all)
        in_z = (z_all - z_med).abs() < 0.15
        if int(in_z.sum().item()) < 50:
            return False, self.R_all[m].view(3, 3), self.t_all[m]
        t_center = torch.stack([
            (torch.median(xs_all[in_z].float()) - cx) * z_med / fx,
            (torch.median(ys_all[in_z].float()) - cy) * z_med / fy,
            z_med,
        ])

        x0 = max(0, int(xs_all[in_z].min().item()) - 18)
        x1 = min(self.W, int(xs_all[in_z].max().item()) + 18)
        y0 = max(0, int(ys_all[in_z].min().item()) - 18)
        y1 = min(self.H, int(ys_all[in_z].max().item()) + 18)
        if (x1 - x0) < 20 or (y1 - y0) < 20:
            return False, self.R_all[m].view(3, 3), self.t_all[m]

        feat_crop, sx_c, sy_c = self.dino.model.forward_patch_tokens(rgb_t[y0:y1, x0:x1], target_h=224, target_w=224)
        Hp, Wp, _ = feat_crop.shape
        ys = (y0 + (torch.arange(Hp, device=self.device, dtype=torch.float32) + 0.5) / sy_c).round().long().clamp(0, self.H - 1)
        xs = (x0 + (torch.arange(Wp, device=self.device, dtype=torch.float32) + 0.5) / sx_c).round().long().clamp(0, self.W - 1)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        fg_p = fg_full[gy, gx] & ((d_t[gy, gx] - z_med).abs() < 0.15)

        stream = torch.cuda.current_stream().cuda_stream
        tiles_x, tiles_y = (self.W + 15) // 16, (self.H + 15) // 16
        self.real_cuda.launch(
            self.real_cuda.k_prep_real, (tiles_x, tiles_y, 1), (16, 16, 1),
            [rgb_t, d_t, self.reloc_bufs["lab"], self.reloc_chroma_img, self.reloc_bufs["pts"],
             self.reloc_bufs["norm"], self.reloc_bufs["good_n"],
             self.H, self.W, fx, fy, cx, cy, 0.015], stream,
        )

        # 0. 100%-GPU Batched 4-Roll XFeat [0, 90, 180, 270 deg] against Top-4 DINOv2-Matched Keyframes + KF 0!
        hypos: List[Tuple[torch.Tensor, torch.Tensor]] = []
        xf_p3_list, xf_p2_list = [], []
        top_kf: List[int] = []
        if len(self.keyframes[m]) > 0 and int(fg_p.sum().item()) >= 4:
            cur_g = feat_crop[fg_p].float().mean(dim=0)
            cur_g = cur_g / (torch.linalg.norm(cur_g) + 1e-6)
            kf_feats = torch.stack([kf["feat_global"].float() for kf in self.keyframes[m]], dim=0)
            kf_sims = kf_feats @ cur_g
            top_kf = torch.argsort(kf_sims, descending=True)[:4].tolist()
            if 0 not in top_kf:
                top_kf.append(0)
        elif len(self.keyframes[m]) > 0:
            top_kf = list(range(min(5, len(self.keyframes[m]))))

        max_xf_inl = 0
        if top_kf:
            # 1.5 ms Zero-Sync 6-Roll [0,60,120,180,240,300 deg] Isotropic GPU XFeat!
            rolls = self.xfeat.extract_roi_multiroll(rgb_t, (x0, y0, x1, y1), mask_t=fg_full, top_k=220, sz=224, n_rolls=6)
            pair_ranks = []
            for ri, (kps_r, des_r) in enumerate(rolls):
                for ki in top_kf:
                    kf = self.keyframes[m][ki]
                    if kf["xf_p3"].shape[0] < 8:
                        continue
                    cnt_m = self.xfeat.count_mnn_gpu(des_r, kf["xf_des"], sim_thresh=0.72)
                    if cnt_m >= 8:
                        pair_ranks.append((cnt_m, ri, ki))
            pair_ranks.sort(key=lambda x: x[0], reverse=True)
            best_xf_cands = []
            for _, ri, ki in pair_ranks[:5]:
                kps_r, des_r = rolls[ri]
                kf = self.keyframes[m][ki]
                Rx, tx, nx, pm = self.xfeat.match_and_solve_gpu(
                    kps_r, des_r, d_t, kf["xf_p3"], kf["xf_des"], self.K_params, self.K_f64,
                    sim_thresh=0.72, inl_thresh_m=0.016, allow_pnp_fallback=True,
                )
                if Rx is not None and nx >= 8:
                    best_xf_cands.append((nx, Rx, tx))
                    max_xf_inl = max(max_xf_inl, nx)
                    if pm is not None:
                        xf_p3_list.append(pm[0]); xf_p2_list.append(pm[1])
            best_xf_cands.sort(key=lambda x: x[0], reverse=True)
            for nx, Rx, tx in best_xf_cands[:6]:
                if all(_rot_geodesic_deg(Rx, hR) > 15.0 for hR, _ in hypos):
                    hypos.append((Rx, tx))
                    if len(hypos) >= 4:
                        break
        xf_matches = (torch.cat(xf_p3_list, dim=0), torch.cat(xf_p2_list, dim=0)) if xf_p3_list else None

        crop_box = (x0, y0, x1 - x0, y1 - y0, sx_c, sy_c)
        cur_score = -1e9
        if min_margin_over_cur > -1e8:
            cur_score, _, _, _ = self._polish_and_score_reloc(
                m, self.R_all[m].view(3, 3), self.t_all[m], rgb_t, d_t, feat_crop, crop_box, cand_mask, xf_matches=xf_matches
            )

        # FAST EARLY-EXIT: polish top-4 XFeat hypotheses FIRST (~4 ms)! If unambiguously locked, skip 16 blind rolls!
        best_score = -1e9
        best_R, best_t, best_inl = self.R_all[m].view(3, 3).clone(), self.t_all[m].clone(), 0
        if hypos:
            for hR, ht in hypos:
                sc, rR, rt, inl = self._polish_and_score_reloc(
                    m, hR, ht, rgb_t, d_t, feat_crop, crop_box, cand_mask, xf_matches=xf_matches
                )
                if sc > best_score:
                    best_score, best_R, best_t, best_inl = sc, rR, rt, inl
            if max_xf_inl >= 15 and best_inl >= 18 and best_score > max(2.40, cur_score + min_margin_over_cur):
                self.R_all[m].copy_(best_R.reshape(9))
                self.t_all[m].copy_(best_t)
                self.last_valid_R[m] = best_R.clone()
                self.last_valid_t[m] = best_t.clone()
                self.lost[m] = False
                self.reloc_count[m] += 1
                return True, best_R, best_t

        # Fallback only if XFeat did not reach decisive early-exit lock: Top-2 KFs x 8 rolls + DINOv2 Kabsch
        fb_hypos: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for ki in top_kf[:2]:
            Rk0 = self.keyframes[m][ki]["R"]
            for deg in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
                a = math.radians(deg)
                ca, sa = math.cos(a), math.sin(a)
                Rz = torch.tensor([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], device=self.device, dtype=torch.float32)
                Rk = Rz @ Rk0
                tk = t_center - Rk @ self.c_obj[m]
                if all(_rot_geodesic_deg(Rk, hR) > 25.0 for hR, _ in hypos) and all(_rot_geodesic_deg(Rk, hR) > 25.0 for hR, _ in fb_hypos):
                    fb_hypos.append((Rk, tk))
                    if len(fb_hypos) >= 16:
                        break

        # 2. Strict Mutual-NN 384-D DINOv2 3D-3D Kabsch-RANSAC (top-4 distinct poses)
        idx_d = torch.nonzero((self.active[m] > 0) & self.dino_valid[m], as_tuple=False).squeeze(-1)
        if idx_d.numel() >= 16 and int(fg_p.sum().item()) >= 8:
            if idx_d.numel() > 640:
                idx_d = idx_d[:: max(1, idx_d.numel() // 640)][:640]
            f_obs = feat_crop[fg_p].float()
            z_fg = d_t[gy, gx][fg_p]
            P_obs = torch.stack([(gx[fg_p].float() - cx) * z_fg / fx, (gy[fg_p].float() - cy) * z_fg / fy, z_fg], dim=-1)
            P_mod = self.mu[m, idx_d]
            f_mod = self.dino_feat[m, idx_d].float()

            sim = f_obs @ f_mod.T
            best_sim_p, best_mi = sim.max(dim=-1)
            best_pi = sim.argmax(dim=0)
            p_arange = torch.arange(P_obs.shape[0], device=self.device)
            mutual = (best_pi[best_mi] == p_arange) & (best_sim_p > 0.45)
            if int(mutual.sum().item()) >= 8:
                sel = torch.nonzero(mutual, as_tuple=False).squeeze(-1)
                src = P_mod[best_mi[sel]]; dst = P_obs[sel]
            else:
                top_k = min(80, int(P_obs.shape[0]))
                top_vals, top_p = torch.topk(best_sim_p, k=top_k)
                good = top_vals > 0.48
                src = P_mod[best_mi[top_p[good]]] if int(good.sum().item()) >= 6 else P_mod[:0]
                dst = P_obs[top_p[good]] if int(good.sum().item()) >= 6 else P_obs[:0]

            if src.shape[0] >= 6:
                C = src.shape[0]
                triplets = torch.randint(0, C, (1024, 3), device=self.device)
                A = src[triplets]; B = dst[triplets]
                ma = A.mean(dim=1, keepdim=True); mb = B.mean(dim=1, keepdim=True)
                U, _, Vt = torch.linalg.svd((A - ma).transpose(-1, -2) @ (B - mb))
                R_c = Vt.transpose(-1, -2) @ U.transpose(-1, -2)
                det = torch.linalg.det(R_c)
                Vt_f = Vt.clone(); Vt_f[det < 0, -1, :] *= -1.0
                R_c = Vt_f.transpose(-1, -2) @ U.transpose(-1, -2)
                t_c = mb.squeeze(1) - (R_c @ ma.transpose(-1, -2)).squeeze(-1)

                pred = torch.einsum("bij,cj->bci", R_c, src) + t_c[:, None, :]
                inl_m = torch.linalg.norm(pred - dst[None, :, :], dim=-1) < 0.016
                inl_cnt = inl_m.sum(dim=-1)
                order = torch.argsort(inl_cnt, descending=True)
                added = 0
                for b_idx in order[:50].tolist():
                    if int(inl_cnt[b_idx].item()) < 5:
                        break
                    im = inl_m[b_idx]
                    a_in, b_in = src[im], dst[im]
                    ma_f, mb_f = a_in.mean(0), b_in.mean(0)
                    Uf, _, Vtf = torch.linalg.svd((a_in - ma_f).T @ (b_in - mb_f))
                    R_ref = Vtf.T @ Uf.T
                    if torch.linalg.det(R_ref) < 0:
                        Vtf[-1] *= -1.0; R_ref = Vtf.T @ Uf.T
                    t_ref = mb_f - R_ref @ ma_f
                    if all(_rot_geodesic_deg(R_ref, hR) > 20.0 for hR, _ in hypos) and all(_rot_geodesic_deg(R_ref, hR) > 20.0 for hR, _ in fb_hypos):
                        fb_hypos.append((R_ref, t_ref))
                        added += 1
                        if added >= 4:
                            break

        for hR, ht in fb_hypos:
            sc, rR, rt, inl = self._polish_and_score_reloc(
                m, hR, ht, rgb_t, d_t, feat_crop, crop_box, cand_mask, xf_matches=xf_matches
            )
            if sc > best_score:
                best_score, best_R, best_t, best_inl = sc, rR, rt, inl

        if best_score > max(0.80, cur_score + min_margin_over_cur) and best_inl >= 12:
            self.R_all[m].copy_(best_R.reshape(9))
            self.t_all[m].copy_(best_t)
            self.last_valid_R[m] = best_R.clone()
            self.last_valid_t[m] = best_t.clone()
            self.lost[m] = False
            self.reloc_count[m] += 1
            return True, best_R, best_t
        return False, self.R_all[m].view(3, 3), self.t_all[m]

    @torch.no_grad()
    def _query_canonical_anchor(
        self, m: int, rgb_t: torch.Tensor, d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor], bbox_u8: Optional[Tuple[int, int, int, int]],
    ) -> Tuple[bool, bool]:
        """100%-GPU XFeat Canonical Anchor Factor (KF 0 Priority + Nearest-4 KFs + Periodic 4-Roll Rescue)."""
        if len(self.keyframes[m]) == 0:
            return False, False
        R_cur = self.R_all[m].view(3, 3)
        t_cur = self.t_all[m]

        if bbox_u8 is not None:
            x, y, bw, bh = bbox_u8
            bbox = (max(0, x - 14), max(0, y - 14), min(self.W, x + bw + 14), min(self.H, y + bh + 14))
            m_xf = mask_t
        else:
            # Zero-Mask Mode: use E-step finger-free object mask!
            idx = torch.nonzero(self.active[m] > 0, as_tuple=False).squeeze(-1)
            if idx.numel() < 12:
                return False, False
            q = self.mu[m, idx] @ R_cur.T + t_cur
            fx, fy, cx, cy = self.K_params
            u = fx * q[:, 0] / q[:, 2].clamp(min=0.05) + cx
            v = fy * q[:, 1] / q[:, 2].clamp(min=0.05) + cy
            x0 = max(0, int(u.min().item()) - 24); x1 = min(self.W, int(u.max().item()) + 24)
            y0 = max(0, int(v.min().item()) - 24); y1 = min(self.H, int(v.max().item()) + 24)
            bbox = (x0, y0, x1, y1)
            m_xf = (self.bufs["r_obj"][:, :, m] > 0.30) & (self.bufs["r_occ"] < 0.25) & (d_t > 0.12)

        # Continuous 360-deg Twist-Swing Roll-Normalized Isotropic GPU XFeat (~1.1 ms)!
        kf0 = self.keyframes[m][0]
        roll_cur = inplane_twist_rad(R_cur, kf0["R"])
        kps_q, des_q = self.xfeat.extract_roi(rgb_t, bbox, mask_t=m_xf, top_k=260, sz=256, roll_rad=roll_cur)
        if kps_q.shape[0] < 8:
            return False, False

        inl_c, med_c, cerr_c, _ = self._eval_pose_depth_chroma(m, R_cur, t_cur, d_t, self.chroma_img, mask_t)
        # Require BOTH tight depth AND canonical chromaticity consistency to declare pose healthy!
        cur_healthy = (med_c < 0.009) and (inl_c >= 0.30) and (cerr_c < 0.088)

        # Priority 1: IMMUTABLE Frame-0 Anchor FIRST (zero-drift canonical anchor!)
        R_a, t_a, n_inl = None, None, 0
        from_kf0 = False
        if kf0["xf_p3"].shape[0] >= 8 and self.xfeat.count_mnn_gpu(des_q, kf0["xf_des"], 0.72) >= 10:
            R_a, t_a, n_inl, _ = self.xfeat.match_and_solve_gpu(
                kps_q, des_q, d_t, kf0["xf_p3"], kf0["xf_des"], self.K_params, self.K_f64,
                sim_thresh=0.72, inl_thresh_m=0.015, allow_pnp_fallback=False,
            )
            if R_a is not None:
                from_kf0 = True

        # Priority 2: Best single keyframe among top-4 nearest by pose (all roll-normalized to KF 0!)
        if R_a is None or n_inl < 16:
            dists = sorted([(_rot_geodesic_deg(R_cur, kf["R"]), i) for i, kf in enumerate(self.keyframes[m])])
            best_ki, best_cnt = -1, 9
            for _, ki in dists[:4]:
                if ki == 0:
                    continue
                kfi = self.keyframes[m][ki]
                if kfi["xf_p3"].shape[0] >= 8:
                    c_m = self.xfeat.count_mnn_gpu(des_q, kfi["xf_des"], 0.72)
                    if c_m > best_cnt:
                        best_cnt, best_ki = c_m, ki
            if best_ki >= 0:
                kfi = self.keyframes[m][best_ki]
                Rk, tk, nk, _ = self.xfeat.match_and_solve_gpu(
                    kps_q, des_q, d_t, kfi["xf_p3"], kfi["xf_des"], self.K_params, self.K_f64,
                    sim_thresh=0.72, inl_thresh_m=0.015, allow_pnp_fallback=False,
                )
                if Rk is not None and nk > n_inl:
                    R_a, t_a, n_inl, from_kf0 = Rk, tk, nk, False

        # Priority 3: Ultra-Fast 1.5 ms 6-Roll Rescue when Twist-Swing roll disagrees with true roll (e.g. spun cylinder!)
        if (R_a is None or n_inl < 12) and ((not cur_healthy) or (self.tracked_frames[m] % 30 == 0)):
            rolls = self.xfeat.extract_roi_multiroll(rgb_t, bbox, mask_t=m_xf, top_k=200, sz=224, n_rolls=6)
            dists = sorted([(_rot_geodesic_deg(R_cur, kf["R"]), i) for i, kf in enumerate(self.keyframes[m])])
            cand_kfs = [0] + [i for _, i in dists[:3] if i != 0]
            best_pair = (9, -1, -1)
            for ri, (_, dr) in enumerate(rolls):
                for ki in cand_kfs:
                    kfi = self.keyframes[m][ki]
                    if kfi["xf_p3"].shape[0] >= 8:
                        c_m = self.xfeat.count_mnn_gpu(dr, kfi["xf_des"], 0.73)
                        if c_m > best_pair[0]:
                            best_pair = (c_m, ri, ki)
            if best_pair[1] >= 0:
                kr, dr = rolls[best_pair[1]]
                kfi = self.keyframes[m][best_pair[2]]
                Rk, tk, nk, _ = self.xfeat.match_and_solve_gpu(
                    kr, dr, d_t, kfi["xf_p3"], kfi["xf_des"], self.K_params, self.K_f64,
                    sim_thresh=0.73, inl_thresh_m=0.015, allow_pnp_fallback=False,
                )
                if Rk is not None and nk > n_inl:
                    R_a, t_a, n_inl, from_kf0 = Rk, tk, nk, (best_pair[2] == 0)

        if R_a is None or n_inl < 10:
            return False, False

        inl_a, med_a, cerr_a, nt_a = self._eval_pose_depth_chroma(m, R_a, t_a, d_t, self.chroma_img, mask_t)
        if nt_a < 14 or med_a > 0.018 or cerr_a > 0.24:
            return False, False

        d_rot = _rot_geodesic_deg(R_cur, R_a)
        d_tr = float(torch.linalg.norm(t_cur - t_a).item())
        sc_a = inl_a - 14.0 * med_a - 2.0 * cerr_a
        sc_c = inl_c - 14.0 * med_c - 2.0 * cerr_c

        # SMART ANTI-180-SELF-FLIP GUARD:
        # Blocks noisy 180-deg front<->back box flips when current track is depth+chroma healthy,
        # while allowing decisive KF0 recovery if spun (cerr_c >= 0.088 or >=24 inliers & clear score win)!
        if cur_healthy and d_rot > 55.0:
            if not (from_kf0 and n_inl >= 24 and sc_a > sc_c + 0.04):
                return False, False

        if d_rot > 14.0 or d_tr > 0.020:
            if (n_inl >= 20 and med_a < 0.016) or (n_inl >= 14 and sc_a >= sc_c - 0.10) or (sc_a > sc_c + 0.03):
                self.R_all[m].copy_(R_a.reshape(9))
                self.t_all[m].copy_(t_a)
                self.R_anc[m].copy_(R_a.reshape(9))
                self.t_anc[m].copy_(t_a)
                self.w_anc[m, 0] = 7500.0
                self.w_anc[m, 1] = 28000.0
                self.anchor_hits[m] += 1
                return True, True
            return False, False

        # Smooth micro-drift (<= 14 deg): calibrated Canonical Anchor Prior fused jointly in 6x6 Cholesky!
        if (n_inl >= 16) or (sc_a >= sc_c - 0.12):
            conf = min(1.0, float(n_inl) / 18.0)
            self.R_anc[m].copy_(R_a.reshape(9))
            self.t_anc[m].copy_(t_a)
            self.w_anc[m, 0] = 6500.0 * conf
            self.w_anc[m, 1] = 25000.0 * conf
            self.anchor_hits[m] += 1
            return True, False
        return False, False

    def is_lifecycle_due(self, m: int, is_rv: bool = False) -> bool:
        """Stride-invariant masked-observation lifecycle cadence (eliminates K=2/K=3 modulo parity starvation!)."""
        if not self.enable_surfel_growth:
            return False
        if is_rv:
            return True
        n_act = int(self.active[m].sum().item())
        grow_every = 2 if ((not self.use_masks_after_init) or n_act < 1200) else 4
        return int(self.masked_since_maint[m]) >= grow_every

    @torch.no_grad()
    def run_deferred_lifecycle(
        self,
        eligible_objs: Optional[List[int]] = None,
        roma_verified_objs: Optional[List[int]] = None,
        force_due_objs: Optional[List[int]] = None,
    ) -> List[int]:
        """Race-Free Two-Pass Surfel Lifecycle executed strictly AFTER final pose commitment!
        Pass 1: CUDA `k_hit_carve` (per-object gated by carve_gammas, valid_n-gated, withheld on <10-cell weak evidence!).
        Pass 2: Immutable-snapshot GPU birth (checks spacing against surviving surfels + voxel dedup, initializes ALL 11 fields,
                supports bounded replacement for RoMa-verified novel faces at capacity).
        P0-4: Unconditionally vetoes ALL maintenance whenever >=10 unique cells contradict live depth (med_err >= 25 mm)!
        """
        ctx = self._pending_life_ctx
        self._pending_life_ctx = None
        if ctx is None:
            return [0] * self.K_obj
        rgb_t = ctx["rgb_t"]
        d_t = ctx["d_t"]
        mask_ts = ctx["mask_ts"]
        mask_u8s = ctx["mask_u8s"]
        border_clear = ctx["border_clear"]
        full_vis = ctx["full_vis"]
        reentered = ctx["reentered"]
        cur_masks_er = ctx["cur_masks_er"]
        roma_ver_set = set(roma_verified_objs) if roma_verified_objs is not None else set()
        force_due_set = set(force_due_objs) if force_due_objs is not None else None

        carve_gammas = torch.zeros((self.K_obj,), device=self.device, dtype=torch.float32)
        birth_flags = [False] * self.K_obj
        evict_flags = [False] * self.K_obj
        need_kf_check = [False] * self.K_obj
        born_counts = [0] * self.K_obj
        self.last_lifecycle_maint = [False] * self.K_obj

        for m in range(self.K_obj):
            if not self.initialized[m] or self.obj_state[m] == "ABSENT" or self.gammas[m].item() < 0.5:
                continue
            if eligible_objs is not None and m not in eligible_objs:
                continue
            R_cur = self.R_all[m].view(3, 3)
            t_cur = self.t_all[m]

            n_act = int(self.active[m].sum().item())
            is_rv = m in roma_ver_set
            grow_every = 1 if is_rv else (2 if ((not self.use_masks_after_init) or n_act < 1200) else 4)
            grow_mask_ok = (not self.use_masks_after_init) or (mask_ts[m] is not None)
            cadence_ok = (m in force_due_set) if force_due_set is not None else (is_rv or (self.tracked_frames[m] % grow_every == 0))
            # Decouple Pass 1 maintenance/carving from the 1500 birth ceiling so capacity maps can still carve & refine!
            want_maint = self.enable_surfel_growth and grow_mask_ok and cadence_ok
            want_kf = (
                (not self.disable_internal_reloc)
                and (self.dino is not None)
                and (len(self.keyframes[m]) < 14)
                and all(_rot_geodesic_deg(R_cur, kf["R"]) >= 24.0 for kf in self.keyframes[m])
            )
            if (
                (want_maint or want_kf)
                and (not reentered[m]) and (not self.tentative_reloc[m])
                and border_clear[m] and full_vis[m]
            ):
                # Validate depth, hand bleed, chromaticity, & tight support at FINAL committed pose in ONE GPU sync!
                _, uc_s, vc_s, zp_s, zo_s, idx_s, val_u, n_act_lc, _ = self._project_dedup_cells_fixed(
                    m, R_cur, t_cur, d_t, mask_ts[m], cell_px=1
                )
                zo_safe = torch.where(val_u, zo_s, zp_s)
                dz_signed = zo_safe - zp_s
                dabs = dz_signed.abs()
                n_ok_t = val_u.float().sum()
                n_tight_t = (val_u & (dabs < 0.015)).float().sum()
                n_bleed_t = (val_u & (dz_signed < -0.015)).float().sum()
                dabs_pad = torch.where(val_u, dabs, 1e9)
                dabs_sorted = torch.sort(dabs_pad).values
                mid_lc = ((n_ok_t.long() - 1) // 2).clamp(min=0, max=dabs.shape[0] - 1)
                med_lc_t = dabs_sorted[mid_lc]
                real_obs = val_u & (self.is_prior[m, idx_s] == 0)
                c_gate = real_obs & (dabs < 0.025)
                c_obs = self.chroma_img[vc_s, uc_s]
                c_mod = self.surfel_chroma[m, idx_s]
                has_c = (c_mod[:, 0] > 0.01) | (c_mod[:, 1] > 0.01)
                cg_hc = c_gate & has_c
                ro_hc = real_obs & has_c
                cd_raw = torch.linalg.norm(c_obs - c_mod, dim=-1)
                cd_safe = torch.where(cg_hc | ro_hc, cd_raw, 0.0)
                lc_vals = torch.stack([
                    n_act_lc.double(), n_ok_t.double(), n_tight_t.double(), n_bleed_t.double(), med_lc_t.double(),
                    c_gate.float().sum().double(), cg_hc.float().sum().double(),
                    torch.where(cg_hc, cd_safe, 0.0).double().sum(),
                    real_obs.float().sum().double(), ro_hc.float().sum().double(),
                    torch.where(ro_hc, cd_safe, 0.0).double().sum(),
                ]).cpu().tolist()
                n_ok_c = int(round(lc_vals[1])) if int(round(lc_vals[0])) >= 12 else 0
                if n_ok_c >= 10:
                    n_tight_final = int(round(lc_vals[2]))
                    hand_bleed = float(lc_vals[3]) / float(max(1, n_ok_c))
                    med_err = float(lc_vals[4])
                    # P0-4 UNCONDITIONAL CONTRADICTION VETO BEFORE ANY SPARSE-FACE EXCEPTION (covers 10-19 cells too!)
                    if med_err >= 0.025 or hand_bleed >= 0.20:
                        continue
                    if n_ok_c >= 20:
                        n_cg_lc, n_cghc_lc, sum_cg_lc = int(round(lc_vals[5])), int(round(lc_vals[6])), float(lc_vals[7])
                        n_ro_lc, n_rohc_lc, sum_ro_lc = int(round(lc_vals[8])), int(round(lc_vals[9])), float(lc_vals[10])
                        if n_cg_lc >= 8:
                            cerr = (sum_cg_lc / float(n_cghc_lc)) if n_cghc_lc > 0 else 0.05
                        elif n_ro_lc >= 8:
                            cerr = (sum_ro_lc / float(n_rohc_lc)) if n_rohc_lc > 0 else 0.05
                        else:
                            cerr = 0.05
                        sparse_face = (n_ok_c < 40) or (n_tight_final < 28)
                        if want_maint and (
                            (n_tight_final >= 20 and med_err < 0.0065 and hand_bleed < 0.05 and cerr < 0.14)
                            or (is_rv and sparse_face and med_err < 0.015 and hand_bleed < 0.10)
                        ):
                            carve_gammas[m] = 1.0
                            birth_flags[m] = True
                            evict_flags[m] = bool(is_rv)
                            self.last_lifecycle_maint[m] = True
                        kf_vis_ok = (mask_u8s[m] is None) or (int(cv2.countNonZero(mask_u8s[m])) >= max(1400, int(0.36 * self.init_mask_px[m])))
                        if want_kf and kf_vis_ok and n_tight_final >= 55 and med_err < 0.0055 and hand_bleed < 0.04 and cerr < 0.20:
                            need_kf_check[m] = True
                    elif want_maint and is_rv and med_err < 0.015 and hand_bleed < 0.10:
                        # 10-19 consistent cells verified by fresh view-compatible RoMa
                        carve_gammas[m] = 1.0
                        birth_flags[m] = True
                        evict_flags[m] = True
                        self.last_lifecycle_maint[m] = True
                elif want_maint and is_rv:
                    # Brand-new unmodeled face (<10 projected cells) verified by fresh view-compatible RoMa:
                    # WITHHOLD BOTH destructive carving (carve_gammas=0) AND destructive slot eviction (evict_flags=False);
                    # allocate ONLY genuinely free slots within the 1,500 cap!
                    live_d_ok = (
                        mask_ts[m] is not None
                        and int((mask_ts[m] & (d_t > 0.10) & (d_t < 2.8)).sum().item()) >= 32
                    )
                    if live_d_ok:
                        birth_flags[m] = True
                        evict_flags[m] = False
                        self.last_lifecycle_maint[m] = True

        any_carve = bool((carve_gammas > 0.5).any().item())
        any_birth = any(birth_flags)
        if any_carve or any_birth:
            stream = torch.cuda.current_stream().cuda_stream
            H_im, W_im = self.H, self.W
            tiles_x, tiles_y = (W_im + 15) // 16, (H_im + 15) // 16
            fx, fy, cx, cy = self.K_params

            # Recompute E-step responsibilities at FINAL accepted poses excluding known-ABSENT objects!
            if not self.disable_em_weights:
                active_proj = self._visible_active_mask()
                self.bufs["tile_counts"].zero_()
                self.engine._launch(
                    self.engine.k_proj, ((self.N + 255) // 256, self.K_obj, 1), (256, 1, 1),
                    [self.mu, self.n_obj, self.scale, self.area, self.log_odds, active_proj,
                     self.R_all, self.t_all, self.bufs["proj_buf"], self.bufs["tile_counts"], self.bufs["tile_lists"],
                     self.K_obj, self.N, H_im, W_im, tiles_x, tiles_y, fx, fy, cx, cy, 0.0012, 0.25], stream,
                )
                self.engine._launch(
                    self.engine.k_estep, (tiles_x, tiles_y, 1), (16, 16, 1),
                    [self.bufs["lab"], d_t, self.bufs["proj_buf"], self.hist_obj, self.bg_hist,
                     self.bg_z_med, self.bg_z_std, self.gammas, self.bufs["tile_counts"], self.bufs["tile_lists"],
                     self.bufs["r_obj"], self.bufs["r_occ"], self.bufs["alpha"],
                     self.K_obj, self.N, H_im, W_im, tiles_x, tiles_y, 0.10], stream,
                )

            if self.use_masks_after_init:
                om = self.obs_mask_buf.clone()
                for m in range(self.K_obj):
                    if (carve_gammas[m].item() > 0.5 or birth_flags[m]) and cur_masks_er[m] is not None:
                        om[m].copy_(torch.from_numpy(cur_masks_er[m]).to(self.device, non_blocking=True))
            else:
                om = None

            # Pass 1: Race-free per-object-gated hit fusion + ray carving + buried-ghost decay (strictly good_n gated!)
            if any_carve:
                self.real_cuda.launch(
                    self.real_cuda.k_hit_carve, ((self.N + 255) // 256, self.K_obj, 1), (256, 1, 1),
                    [self.mu, self.n_obj, self.tau, self.log_odds, self.active, self.is_prior, self.ghost_strikes,
                     self.surfel_rgb, self.surfel_chroma, self.surfel_lum,
                     self.R_all, self.t_all, carve_gammas,
                     self.bufs["pts"], self.bufs["norm"], d_t, rgb_t,
                     self.bufs["r_obj"], self.bufs["r_occ"], self.bufs["alpha"], om,
                     self.K_obj, self.N, H_im, W_im, fx, fy, cx, cy, 0.0045, self.bufs["good_n"]], stream,
                )

            # Pass 2: Race-free immutable-snapshot GPU birth initializing ALL 11 fields atomically!
            pts_c = self.bufs["pts"]
            norm_c = self.bufs["norm"]
            good_n = self.bufs["good_n"]
            r_obj = self.bufs["r_obj"]
            ys_g = torch.arange(4, H_im - 4, 4, device=self.device)
            xs_g = torch.arange(4, W_im - 4, 4, device=self.device)
            gy_g, gx_g = torch.meshgrid(ys_g, xs_g, indexing="ij")
            gy_f = gy_g.reshape(-1)
            gx_f = gx_g.reshape(-1)

            for m in range(self.K_obj):
                if not birth_flags[m]:
                    continue
                act_m = self.active[m] > 0
                n_act_post = int(act_m.sum().item())
                free_slots = torch.nonzero(~act_m, as_tuple=False).squeeze(-1)
                is_rv_m = m in roma_ver_set
                cap_headroom = max(0, 1500 - n_act_post)
                replace_slots = None
                if cap_headroom > 0:
                    max_new = min(48 if is_rv_m else 24, cap_headroom, int(free_slots.numel()))
                elif is_rv_m and evict_flags[m]:
                    # Bounded replacement at capacity ONLY when destructive maintenance (evict_flags[m]) is explicitly authorized!
                    evict_cand = torch.nonzero(act_m & (self.tau[m] < 1.4e5), as_tuple=False).squeeze(-1)
                    if evict_cand.numel() > 0:
                        lo_order = torch.argsort(self.log_odds[m, evict_cand])
                        replace_slots = evict_cand[lo_order[:24]]
                        max_new = int(replace_slots.numel())
                    else:
                        max_new = 0
                else:
                    max_new = 0
                if max_new <= 0:
                    continue

                z_g = d_t[gy_f, gx_f]
                ok = (z_g > 0.10) & (z_g < 2.8) & (good_n[gy_f, gx_f] > 0)
                if om is not None:
                    ok = ok & (om[m, gy_f, gx_f] > 0)
                else:
                    ok = ok & ((r_obj[gy_f, gx_f, m] > 0.30) | (z_g < self.bg_z_val - 0.04))
                if self.K_obj > 1:
                    for j in range(self.K_obj):
                        if j != m:
                            ok = ok & (r_obj[gy_f, gx_f, j] < 0.25)
                if not ok.any():
                    continue

                yv = gy_f[ok]
                xv = gx_f[ok]
                pc = pts_c[yv, xv]
                nc = norm_c[yv, xv]
                R_m = self.R_all[m].view(3, 3)
                t_m = self.t_all[m]
                po = (pc - t_m[None, :]) @ R_m
                no = nc @ R_m
                no = no / (torch.linalg.norm(no, dim=-1, keepdim=True) + 1e-8)

                rad_ok = ((po - self.c_obj[m][None, :]) ** 2).sum(dim=-1) <= float(self.max_rad2[m].item())
                if not rad_ok.any():
                    continue
                po = po[rad_ok]
                no = no[rad_ok]
                yv = yv[rad_ok]
                xv = xv[rad_ok]
                zv = z_g[ok][rad_ok]

                s_val = float(self.s_metric[m].item())
                min_sep = max(0.0025, 0.72 * s_val)
                max_conn = max(0.032, 5.0 * s_val) if is_rv_m else max(0.018, 3.8 * s_val)
                mu_surv = self.mu[m, act_m]
                if mu_surv.shape[0] > 0:
                    dmin = torch.cdist(po, mu_surv).min(dim=-1).values
                    band_ok = (dmin > min_sep) & (dmin < max_conn)
                    if not band_ok.any():
                        continue
                    po = po[band_ok]
                    no = no[band_ok]
                    yv = yv[band_ok]
                    xv = xv[band_ok]
                    zv = zv[band_ok]

                vox = torch.floor(po / min_sep).long()
                vox_key = vox[:, 0] * 1000003 + vox[:, 1] * 1009 + vox[:, 2]
                _, inv_idx = torch.unique(vox_key, sorted=True, return_inverse=True)
                n_u = int(inv_idx.max().item()) + 1
                first_pos = torch.full((n_u,), po.shape[0], device=self.device, dtype=torch.long)
                ar = torch.arange(po.shape[0], device=self.device, dtype=torch.long)
                first_pos.scatter_reduce_(0, inv_idx, ar, reduce="amin", include_self=True)
                sel_props = torch.sort(first_pos).values[:max_new]
                k_born = int(sel_props.numel())
                if k_born <= 0:
                    continue

                slots = replace_slots[:k_born] if replace_slots is not None else free_slots[:k_born]
                p_new = po[sel_props]
                n_new = no[sel_props]
                z_new = zv[sel_props]
                rgb_new = rgb_t[yv[sel_props], xv[sel_props]]
                sig_z = (0.0045 * z_new * z_new).clamp(0.0015, 0.025)
                tau_new = (1.0 / (sig_z * sig_z + 2e-6)).clamp(1.0e3, 1.2e5)
                eff_s = 4.0 * z_new / fx
                eff_rad = (0.65 * eff_s).clamp(max=1.15 * s_val)

                self.mu[m, slots] = p_new
                self.n_obj[m, slots] = n_new
                self.scale[m, slots, 0] = eff_rad
                self.scale[m, slots, 1] = eff_rad
                self.area[m, slots] = eff_s * eff_s
                self.tau[m, slots] = tau_new
                self.log_odds[m, slots] = 1.2
                self.active[m, slots] = 1
                self.is_prior[m, slots] = 0
                self.ghost_strikes[m, slots] = 0
                self.surfel_rgb[m, slots] = rgb_new
                self.surfel_chroma[m, slots] = _rgb_to_chroma(rgb_new)
                self.surfel_lum[m, slots] = 0.299 * rgb_new[:, 0] + 0.587 * rgb_new[:, 1] + 0.114 * rgb_new[:, 2]
                self.total_surfels_born[m] += k_born
                born_counts[m] = k_born

        if any(need_kf_check):
            for m in range(self.K_obj):
                if need_kf_check[m]:
                    km_t = mask_ts[m]
                    if km_t is None:
                        km_t = (self.bufs["r_obj"][:, :, m] > 0.45) & (self.bufs["r_occ"] < 0.20) & (d_t > 0.12)
                    self._lift_dino_and_keyframe(m, rgb_t, d_t, km_t, force_kf=False)
        return born_counts

    @torch.no_grad()
    def step(
        self,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        masks_u8: Optional[List[Optional[np.ndarray]]] = None,
        skip_obj_ids: Optional[List[int]] = None,
        defer_lifecycle: bool = False,
        min_track_px_list: Optional[List[int]] = None,
    ) -> Tuple[List[np.ndarray], dict]:
        """Track all K_obj objects on one real RGB-D frame with Zero-Drift GPU XFeat Canonical-Anchored EM."""
        t0 = time.perf_counter()
        self._camera_step += 1
        cur_gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        rgb_t, d_t = self._preprocess_rgbd(rgb_u8, depth_m)

        mask_ts: List[Optional[torch.Tensor]] = [None] * self.K_obj
        mask_u8s: List[Optional[np.ndarray]] = [None] * self.K_obj
        bboxes: List[Optional[Tuple[int, int, int, int]]] = [None] * self.K_obj
        border_clear = [True] * self.K_obj
        full_vis = [True] * self.K_obj
        self.obs_mask_buf.zero_()
        self.mask_valid_buf.zero_()
        self._mask_valid_py = [False] * self.K_obj
        self.w_anc.zero_()
        # Zero solver & flow stats rows at frame start so skipped/absent objects NEVER report stale prior counts!
        self.bufs["gH"].zero_()
        self.flow_cnt.zero_()
        skip_set = set(skip_obj_ids) if skip_obj_ids is not None else set()

        any_tracking = False
        reentered = [False] * self.K_obj
        flow_batch_ms: List[int] = []
        for m in range(self.K_obj):
            self._cur_masks_er[m] = None
            if not self.initialized[m]:
                self.gammas[m] = 0.0
                self.lost[m] = True
                self.obj_state[m] = "ABSENT"
                continue
            if m in skip_set:
                # Newly initialized entrant on this exact frame: preserve its init pose untouched!
                self.gammas[m] = 0.0
                continue
            if self.use_masks_after_init and masks_u8 is not None and masks_u8[m] is not None:
                m_u8 = (masks_u8[m] > 0).astype(np.uint8)
                n_px = int(cv2.countNonZero(m_u8))
                if min_track_px_list is not None and m < len(min_track_px_list):
                    min_abs_px = int(min_track_px_list[m])
                else:
                    min_abs_px = 75 if self.init_mask_px[m] < 1500 else 180
                if n_px < min_abs_px:
                    self.obj_state[m] = "ABSENT"
                    self.lost[m] = True
                    self.tentative_reloc[m] = False
                    self.gammas[m] = 0.0
                    continue
                self.obj_state[m] = "VISIBLE"
                x, y, bw, bh = cv2.boundingRect(m_u8)
                bboxes[m] = (x, y, bw, bh)
                border_clear[m] = (x > 6) and (x + bw < self.W - 7) and (y > 6) and (y + bh < self.H - 7)
                full_vis[m] = n_px >= max(900, int(0.26 * self.init_mask_px[m]))

                mt = torch.from_numpy(m_u8).to(self.device, non_blocking=True)
                self.obs_mask_buf[m].copy_(mt)
                self.mask_valid_buf[m] = 1
                self._mask_valid_py[m] = True
                mask_ts[m] = mt > 0
                mask_u8s[m] = m_u8
                mer = self._erode_mask_fast(m_u8, (x, y, bw, bh))
                self._cur_masks_er[m] = mer if cv2.countNonZero(mer) >= 120 else m_u8
            elif self.use_masks_after_init and self.obj_state[m] == "ABSENT":
                # Unsamped (bridged) frame while observed absent: PRESERVE ABSENCE (gamma=0), never wake up blindly!
                self.gammas[m] = 0.0
                continue

            need_mature_reloc = self.tentative_reloc[m] and border_clear[m] and full_vis[m]
            if (not self.disable_internal_reloc) and (self.lost[m] or need_mature_reloc):
                if self.lost[m] and (self._reloc_cd[m] > 0) and (not need_mature_reloc):
                    self._reloc_cd[m] -= 1
                    self.gammas[m] = 0.0
                    continue
                ok, _, _ = self.relocalize_multi_hypo(m, rgb_t, d_t, cand_mask=mask_ts[m])
                self.gammas[m] = 1.0 if ok else 0.0
                if ok:
                    reentered[m] = True
                    self.tentative_reloc[m] = not (border_clear[m] and full_vis[m])
                    self._reloc_cd[m] = 0
                    any_tracking = True
                else:
                    self._reloc_cd[m] = 3
            else:
                self.gammas[m] = 1.0
                any_tracking = True
                flow_batch_ms.append(m)

        if flow_batch_ms:
            self._prep_flow_and_sdf_batch(flow_batch_ms, cur_gray, d_t, mask_u8s)

        prev_R = self.R_all.clone()
        prev_t = self.t_all.clone()

        has_any_mask = self.use_masks_after_init and any_tracking and any(self._mask_valid_py)
        self._last_has_frame_mask = has_any_mask
        self._last_prep_done = False

        if any_tracking:
            self._run_cuda_4ch_solver(
                rgb_t, d_t, n_iters=8, use_flow=True, use_sil=has_any_mask, use_anchor=False,
                use_frame_mask=None,
            )

            # Periodic 100%-GPU XFeat Canonical Anchor Factor (gate before per-object .item() syncs when disabled!)
            if self.anchor_interval > 0:
                anchor_objs = []
                for m in range(self.K_obj):
                    if self.gammas[m].item() < 0.5 or reentered[m]:
                        continue
                    if self.tracked_frames[m] % self.anchor_interval == 0:
                        has_a, _ = self._query_canonical_anchor(m, rgb_t, d_t, mask_ts[m], bboxes[m])
                        if has_a:
                            anchor_objs.append(m)
                if anchor_objs:
                    self._run_cuda_4ch_solver(
                        rgb_t, d_t, n_iters=4, use_flow=False, use_sil=False, use_anchor=True,
                        use_frame_mask=None, skip_prep=True, active_objs=anchor_objs,
                    )

        gammas_py = self.gammas.cpu().tolist()
        raw_inliers = self.bufs["gH"][:, 27].cpu().tolist() if any_tracking else [0.0] * self.K_obj
        inliers_out = [float(raw_inliers[m]) if gammas_py[m] >= 0.5 else 0.0 for m in range(self.K_obj)]
        flow_cnt_out = self.flow_cnt.cpu().tolist()
        flow_cnt_out = [int(flow_cnt_out[m]) if gammas_py[m] >= 0.5 else 0 for m in range(self.K_obj)]
        for m in range(self.K_obj):
            if gammas_py[m] < 0.5:
                continue
            inl = float(inliers_out[m])
            R_cur = self.R_all[m].view(3, 3)
            t_cur = self.t_all[m]

            if not self.disable_internal_reloc:
                if self.use_masks_after_init:
                    drifted = inl < 14.0
                else:
                    n_act_now = int(self.active[m].sum().item())
                    drifted = inl < max(16.0, min(32.0, 0.065 * float(n_act_now)))
                    if drifted and inl >= 10.0:
                        _, med_chk, _, nt_chk = self._eval_pose_depth_chroma(m, R_cur, t_cur, d_t, self.chroma_img, None)
                        if nt_chk >= 12 and med_chk < 0.014:
                            drifted = False
                if (not drifted) and (mask_ts[m] is not None):
                    idx = torch.nonzero(self.active[m] > 0, as_tuple=False).squeeze(-1)
                    q = self.mu[m, idx] @ R_cur.T + t_cur
                    u = (self.K_params[0] * q[:, 0] / q[:, 2].clamp(min=0.05) + self.K_params[2]).round().long().clamp(0, self.W - 1)
                    v = (self.K_params[1] * q[:, 1] / q[:, 2].clamp(min=0.05) + self.K_params[3]).round().long().clamp(0, self.H - 1)
                    if float(mask_ts[m][v, u].float().mean().item()) < 0.14:
                        drifted = True

                if drifted and not reentered[m]:
                    self.R_all[m].copy_(prev_R[m])
                    self.t_all[m].copy_(prev_t[m])
                    ok, _, _ = self.relocalize_multi_hypo(m, rgb_t, d_t, cand_mask=mask_ts[m])
                    if not ok:
                        self.lost[m] = True
                    else:
                        self.tentative_reloc[m] = not (border_clear[m] and full_vis[m])
                    continue

            self.last_valid_R[m] = R_cur.clone()
            self.last_valid_t[m] = t_cur.clone()
            self.tracked_frames[m] += 1

        self._pending_life_ctx = {
            "rgb_t": rgb_t,
            "d_t": d_t,
            "mask_ts": mask_ts,
            "mask_u8s": mask_u8s,
            "border_clear": border_clear,
            "full_vis": full_vis,
            "reentered": reentered,
            "inliers_out": inliers_out,
            "cur_masks_er": list(self._cur_masks_er),
        }
        if not defer_lifecycle:
            self.run_deferred_lifecycle()

        # Commit shared previous-frame state ONCE per camera frame using double-buffered depth (zero rollback aliasing!).
        self.prev_gray = cur_gray
        next_d_slot = 1 - self._prev_depth_slot
        self._prev_depth_bufs[next_d_slot].copy_(d_t)
        self._prev_depth_slot = next_d_slot
        self.prev_depth_gpu = self._prev_depth_bufs[next_d_slot]
        self._has_prev_depth = True
        for m in range(self.K_obj):
            if self._cur_masks_er[m] is not None:
                self.prev_masks_er[m] = self._cur_masks_er[m]
                self.prev_mask_step[m] = self._camera_step
        if defer_lifecycle:
            # Outer PGO tracker will synchronize & materialize final poses/surfel counts ONCE after refinement & lifecycle!
            info = {
                "ms": (time.perf_counter() - t0) * 1000.0,
                "inliers": inliers_out,
                "flow_cnt": flow_cnt_out,
                "lost": list(self.lost),
                "relocs": list(self.reloc_count),
                "anchors": list(self.anchor_hits),
                "kfs": [len(self.keyframes[m]) for m in range(self.K_obj)],
                "surfels": None,
                "surfels_born": list(self.total_surfels_born),
                "channel_stats": {
                    "has_frame_mask": bool(has_any_mask),
                    "flow_cnt": flow_cnt_out,
                    "use_sil": bool(has_any_mask and self.w_sil > 0.0),
                    "w_chroma": float(self.w_chroma),
                    "disable_em_weights": bool(self.disable_em_weights),
                },
            }
            return [], info
        torch.cuda.current_stream().synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        poses = self.get_all_poses()
        info = {
            "ms": ms,
            "inliers": inliers_out,
            "flow_cnt": flow_cnt_out,
            "lost": list(self.lost),
            "relocs": list(self.reloc_count),
            "anchors": list(self.anchor_hits),
            "kfs": [len(self.keyframes[m]) for m in range(self.K_obj)],
            "surfels": self.active.sum(dim=1).cpu().tolist(),
            "surfels_born": list(self.total_surfels_born),
            "channel_stats": {
                "has_frame_mask": bool(has_any_mask),
                "flow_cnt": flow_cnt_out,
                "use_sil": bool(has_any_mask and self.w_sil > 0.0),
                "w_chroma": float(self.w_chroma),
                "disable_em_weights": bool(self.disable_em_weights),
            },
        }
        return poses, info

    def get_all_poses(self) -> List[np.ndarray]:
        Rs = self.R_all.view(self.K_obj, 3, 3).cpu().numpy()
        ts = self.t_all.cpu().numpy()
        out = []
        for m in range(self.K_obj):
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = Rs[m]
            T[:3, 3] = ts[m]
            out.append(T)
        return out

    def get_pose(self, m: int) -> np.ndarray:
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = self.R_all[m].view(3, 3).cpu().numpy()
        T[:3, 3] = self.t_all[m].cpu().numpy()
        return T
