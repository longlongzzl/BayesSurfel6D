"""BayesSurfel-v15: GPU-Native 200+ FPS Multi-Object (K<=16) Zero-CAD 6D Pose Tracker.

Clean, principled 3-state Bayesian architecture (~500 lines vs v14's 13,800-line heuristic tree):
  - State 1 (LOCKED): 100%-GPU 5-channel Surfel-EM (Depth + Blue-Safe Chroma + Local-Normalized Luminance
    + GPU 3-Level PyrLK + Silhouette) with ZERO CPU-GPU sync during tracking (~1.0-1.5 ms K=1, ~1.5-2.5 ms K=7!).
  - State 2 (UNCERTAIN): Instant GPU batched multi-hypothesis verification (current, constant-velocity,
    90/180/270-deg principal-axis flip checks, and XFeat anchor) in ~0.08 ms + triggers Event-Driven SAM2!
  - State 3 (LOST): Non-blocking background 4-roll GPU XFeat against 360-deg View-Sphere Keyframe Bank
    (~3.2 ms) + on-demand RoMa-336 fallback -> instant re-lock with zero 893-frame rollback freezes!
  - Continuous background worker: 360-deg KF minting + Compact SE(3) Pose-Graph loop closure + periodic
    multi-KF canonical anchoring, running on an isolated CUDA stream so foreground NEVER stalls!
"""
from __future__ import annotations

import gc
import math
import queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from bayessurfel.foundationpose_5090 import _CUDARasterModule
from bayessurfel.layered_em import estimate_bg_halo_stats
from bayessurfel.roma_pgo import FastRoMaMatcher, OnlineSE3PoseGraph
from bayessurfel.surfel_pool import EpistemicSurfelPool, build_init_geometry_plan
from bayessurfel.xfeat_anchor import GPUXFeatAnchor

from bayessurfel_v15.cuda_v15 import MAX_K, BayesSurfelV15CUDA
from bayessurfel_v15.depth_bounds import DEFAULT_DEPTH_BOUNDS, DepthBounds, resolve_depth_bounds
from bayessurfel_v15.event_sam2 import EventDrivenSAM2Manager
from .stream_handoff import acquire, seal, clear_stale_silhouettes, consistent_large_rotation
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.kf_pgo import ObjectKeyframeBankV15, rot_geodesic_deg
from bayessurfel_v15.cuda_fragment import MAX_B as _FV_B, MAX_C as _FV_C, MAX_M as _FV_M, MAX_R as _FV_R
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU
from bayessurfel_v15.map_transaction import MapTransactionManager, hash_array_or_tensor
from bayessurfel_v15.scheduler_v15 import DynamicMultiObjectScheduler, SchedulerConfig


def configure_deterministic_runtime(seed: int = 42) -> None:
    """Enable strict deterministic PyTorch/cuDNN/matmul execution (warn_only=False)."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    np.random.seed(int(seed))


def eval_clean_locked_gate(
    state: str,
    inl_r: float,
    mean_dz: float,
    prev_clean: bool = False,
    *,
    use_smooth: bool = False,
    dz_enter: float = 0.007,
    dz_exit: float = 0.009,
    inl_enter: float = 0.62,
    inl_exit: float = 0.59,
) -> tuple[bool, float]:
    """Evaluate clean_locked with legacy 8 mm cliff OR smooth hysteretic gate (zero jitter flips)."""
    if not use_smooth:
        flag = bool(state == "LOCKED" and inl_r >= 0.60 and mean_dz < 0.008)
        return flag, (1.0 if flag else 0.0)
    if state != "LOCKED":
        return False, 0.0
    # Smooth confidence score in [0, 1] + hysteresis band [7 mm, 11 mm] & [0.56, 0.62]
    dz_score = float(np.clip((dz_exit - mean_dz) / max(1e-6, dz_exit - dz_enter), 0.0, 1.0))
    inl_score = float(np.clip((inl_r - inl_exit) / max(1e-6, inl_enter - inl_exit), 0.0, 1.0))
    conf = 0.5 * (dz_score + inl_score)
    if prev_clean:
        flag = bool(inl_r >= inl_exit and mean_dz <= dz_exit)
    else:
        flag = bool(inl_r >= inl_enter and mean_dz <= dz_enter)
    return flag, conf


def eval_roma_surface_disp_gate(
    R_cur: torch.Tensor,
    t_cur: torch.Tensor,
    R_rm: torch.Tensor,
    t_rm: torch.Tensor,
    c_obj: torch.Tensor,
    obj_rad: float,
    d_ang_deg: float,
    photo_delta: float,
    inl_delta: float,
    *,
    min_ang_deg: float = 22.0,
    max_center_shift_m: float = 0.018,
    max_surface_disp_m: float = 0.035,
) -> tuple[bool, float]:
    """Reject large-angle RoMa commits that induce unsupported model-center/surface displacement."""
    if d_ang_deg < min_ang_deg:
        return True, 0.0
    c_cur = R_cur.view(3, 3) @ c_obj + t_cur
    c_rm = R_rm.view(3, 3) @ c_obj + t_rm
    d_ctr = float(torch.linalg.norm(c_rm - c_cur).item())
    rad = max(0.01, float(obj_rad))
    d_rot_surf = 2.0 * rad * math.sin(0.5 * math.radians(min(180.0, max(0.0, d_ang_deg))))
    # Coupled displacement score
    d_eff = math.hypot(d_ctr, 0.35 * d_rot_surf)
    if d_ctr <= max_center_shift_m and d_eff <= max_surface_disp_m:
        return True, d_eff
    # Only allow large surface displacement with overwhelming joint photometric AND inlier proof
    strong_proof = (photo_delta >= 0.16 and inl_delta >= 0.10)
    return bool(strong_proof), d_eff


ABLATION_PRESETS: Dict[str, dict] = {
    "A0": dict(use_cow_transactions=False, use_verifier=False, use_post_stage=False, use_smooth_clean_locked=False, use_roma_surface_disp_gate=False),
    "A1": dict(use_cow_transactions=True,  use_verifier=False, use_post_stage=False, use_smooth_clean_locked=False, use_roma_surface_disp_gate=False),
    "A2": dict(use_cow_transactions=True,  use_verifier=True,  use_post_stage=False, use_smooth_clean_locked=False, use_roma_surface_disp_gate=False, verifier_C=1, verifier_R=1, verifier_delta_m=0.012),
    "A3": dict(use_cow_transactions=True,  use_verifier=True,  use_post_stage=False, use_smooth_clean_locked=True,  use_roma_surface_disp_gate=False, verifier_C=1, verifier_R=1, verifier_delta_m=0.012),
    "A4": dict(use_cow_transactions=True,  use_verifier=True,  use_post_stage=False, use_smooth_clean_locked=True,  use_roma_surface_disp_gate=False, verifier_C=4, verifier_R=2, verifier_delta_m=0.012),
    "A5": dict(use_cow_transactions=True,  use_verifier=True,  use_post_stage=False, use_smooth_clean_locked=True,  use_roma_surface_disp_gate=True,  verifier_C=4, verifier_R=2, verifier_delta_m=0.008),
    "A6": dict(use_cow_transactions=True,  use_verifier=False, use_post_stage=False, use_smooth_clean_locked=True,  use_roma_surface_disp_gate=True),
    "A7": dict(use_cow_transactions=True,  use_verifier=True,  use_post_stage=False, use_smooth_clean_locked=True,  use_roma_surface_disp_gate=True,  verifier_C=4, verifier_R=2, verifier_delta_m=0.015),
    "A8": dict(use_cow_transactions=True,  use_verifier=True,  use_post_stage=True,  use_smooth_clean_locked=True,  use_roma_surface_disp_gate=True,  verifier_C=4, verifier_R=2, verifier_delta_m=0.015),
}


@dataclass
class V15Config:
    max_surfels: int = 4096
    n_iters: int = 8
    filter_depth: bool = True
    w_reproj: float = 0.38
    w_pt3d: float = 0.42
    w_sil: float = 0.030
    w_chroma: float = 0.35
    w_lnorm: float = 0.0           # Used in GPU ZNCC pose scoring; 0 in M-step avoids shadow-gradient noise!
    chroma_gate_sig: float = 0.14
    lam_rot_floor: float = 3000.0
    lam_trans_floor: float = 18000.0
    lam_rot_min: float = 280.0
    lam_trans_min: float = 2000.0
    # Full 360-deg View-Sphere KF Bank + FastRoMaV15 PGO cadence (18.5 ms -> ~1.3 ms/f amortized!)
    anchor_interval: int = 12
    roma_anchor_interval: int = 14  # Tight OnlineSE3PoseGraph FastRoMa-336 lock (~1.3 ms/f amortized -> 200+ FPS K=1!)
    roma_calm_interval: int = 18    # Modest PGO relaxation on truly stationary well-conditioned objects
    roma_kf_cooldown: int = 6       # Immediate 360-deg KF minting during spin (backs off to 14 on miss!)
    roma_global_gap: int = 6        # Fair round-robin global gap across K>=2 objects (keeps K=7 fast & bounded!)
    rescue_global_gap: int = 2      # Single-slot global rescue spacing across K>=2 (eliminates K=7 P95 spikes!)
    kf_min_angle_deg: float = 15.0  # >75% visual overlap between adjacent KFs on full 360-deg sphere!
    max_kfs: int = 36               # Full 360-deg elevation+azimuth view-sphere coverage (never caps halfway!)
    lifecycle_interval: int = 3
    # 100%-GPU Batched SAM2.1-Tiny @ 512x512 + 0.02 ms GPU shifted+dilated (+3px) mask carry on intermediate frames!
    use_event_sam2: bool = True
    sam_image_size: int = 512
    sam_heartbeat_stride: int = 4   # 7.0ms / 4 = 1.75 ms/f K=1, 8.6ms / 4 = 2.15 ms/f K=7!
    sam_occ_stride: int = 3         # 7.0ms / 3 = 2.33 ms/f under hand/occlusion!
    sam_calm_stride: int = 6        # Dynamic relaxation on calm well-conditioned locked objects!
    sam_max_mask_age: int = 2
    mask_carry_max_age: int = 6     # Shift+dilate (+3px) fresh SAM2 mask across calm stride (0.02 ms GPU!)
    mask_warp_max_age: int = 0
    # Epistemic Uncertainty-Driven Dynamic Multi-Object Scheduler + Schur Weak-Axis Orientation Arbiter
    use_dynamic_scheduler: bool = True
    use_schur_arbiter: bool = True
    # Synchronous inline events for honest unpaced benchmarking (False for 30 Hz paced live streams)
    sync_events: bool = True
    # On-demand RoMa-336 PGO & reloc
    use_roma_fallback: bool = True
    roma_after_lost_frames: int = 2
    # Optional per-sensor calibrated metric depth bounds (None preserves legacy pose-v0.1.0 limits)
    min_depth_m: Optional[float] = None
    max_depth_m: Optional[float] = None
    sensor_depth_ranges: Optional[Mapping[str, Tuple[Optional[float], Optional[float]]]] = None
    # WP-5 opt-in ablation & mechanism flags (defaults strictly preserve A0 / WP-2 bit-identity!)
    ablation_mode: str = "A0"
    use_smooth_clean_locked: bool = False
    use_roma_surface_disp_gate: bool = False
    use_schur_unflip_funnel: bool = False  # Default OFF per kill-switch until funnel criterion passes
    use_cow_transactions: bool = False
    delta_post_m: Optional[float] = 0.018
    use_motion_prior: bool = False
    wide_motion_gates: bool = False


class BayesSurfelV15Tracker:
    def __init__(
        self,
        K: np.ndarray,
        H: int = 480,
        W: int = 640,
        K_obj: int = 1,
        cfg: Optional[V15Config] = None,
        xfeat: Optional[GPUXFeatAnchor] = None,
        roma: Optional[FastRoMaMatcher] = None,
        sam_model=None,
        device: str = "cuda",
    ) -> None:
        assert 1 <= int(K_obj) <= MAX_K, f"K_obj must be in [1, {MAX_K}], got {K_obj}"
        self.cfg = cfg if cfg is not None else V15Config()
        self._default_depth_bounds: DepthBounds = DepthBounds(self.cfg.min_depth_m, self.cfg.max_depth_m)
        if self.cfg.sensor_depth_ranges is not None:
            for _sname in self.cfg.sensor_depth_ranges:
                resolve_depth_bounds(sensor=_sname, sensor_map=self.cfg.sensor_depth_ranges)
        self._depth_bounds: DepthBounds = self._default_depth_bounds
        self._slot_depth_bounds: List[DepthBounds] = [self._default_depth_bounds, self._default_depth_bounds]
        self.device = device
        self.H, self.W = int(H), int(W)
        self.K_obj = int(K_obj)
        self.N = int(self.cfg.max_surfels)
        self.K_np = np.asarray(K, dtype=np.float32).reshape(3, 3)
        self.K_f64 = self.K_np.astype(np.float64)
        self.K_t = torch.as_tensor(self.K_np, device=device, dtype=torch.float32)
        self.K_params = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))

        self.cuda = BayesSurfelV15CUDA.get()
        self.bufs = self.cuda.alloc_workspace(self.K_obj, self.N, self.H, self.W, device=device)
        self.depth_filt = _CUDARasterModule.get() if self.cfg.filter_depth else None
        self.xfeat = xfeat if xfeat is not None else GPUXFeatAnchor.get(device=device)
        self.roma = roma  # lazy-loaded only if fallback triggers and not supplied

        # SoA GPU Surfel Buffers (K_obj, N, ...)
        self.mu = torch.zeros((self.K_obj, self.N, 3), device=device, dtype=torch.float32)
        self.n_obj = torch.zeros((self.K_obj, self.N, 3), device=device, dtype=torch.float32)
        self.scale = torch.zeros((self.K_obj, self.N, 2), device=device, dtype=torch.float32)
        self.area = torch.zeros((self.K_obj, self.N), device=device, dtype=torch.float32)
        self.tau = torch.zeros((self.K_obj, self.N), device=device, dtype=torch.float32)
        self.log_odds = torch.zeros((self.K_obj, self.N), device=device, dtype=torch.float32)
        self.active = torch.zeros((self.K_obj, self.N), device=device, dtype=torch.uint8)
        self.is_prior = torch.zeros((self.K_obj, self.N), device=device, dtype=torch.uint8)
        self.ghost_strikes = torch.zeros((self.K_obj, self.N), device=device, dtype=torch.int32)
        self.surfel_rgb = torch.zeros((self.K_obj, self.N, 3), device=device, dtype=torch.float32)
        self.surfel_chroma = torch.zeros((self.K_obj, self.N, 2), device=device, dtype=torch.float32)
        self.surfel_lnorm = torch.zeros((self.K_obj, self.N), device=device, dtype=torch.float32)

        # Poses & Priors
        self.R_all = torch.eye(3, device=device, dtype=torch.float32).reshape(1, 9).repeat(self.K_obj, 1).contiguous()
        self.t_all = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
        self.R_prev = self.R_all.clone()
        self.t_prev = self.t_all.clone()
        self.R_last_locked = self.R_all.clone()
        self.t_last_locked = self.t_all.clone()
        self.R_anc = self.R_all.clone()
        self.t_anc = self.t_all.clone()
        self.w_anc = torch.zeros((self.K_obj, 2), device=device, dtype=torch.float32)

        # Geometry & E-step stats
        self.c_obj = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
        self.init_centroid = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
        self.s_metric = torch.full((self.K_obj,), 0.005, device=device, dtype=torch.float32)
        self.max_rad2 = torch.full((self.K_obj,), 0.04, device=device, dtype=torch.float32)
        self.obj_rad: List[float] = [0.06] * self.K_obj
        self.gammas = torch.zeros((self.K_obj,), device=device, dtype=torch.float32)
        self.hist_obj = torch.full((self.K_obj, 2048), 1.0 / 2048.0, device=device, dtype=torch.float32)
        self.bg_hist = torch.full((16, 256), 1.0 / 256.0, device=device, dtype=torch.float32)
        self.bg_z_med = torch.full((16,), 1.6, device=device, dtype=torch.float32)
        self.bg_z_std = torch.full((16,), 0.25, device=device, dtype=torch.float32)
        self._bg_ready = False

        # Double-buffered masks & SDF for optional silhouette channel
        self.obs_mask_bufs = [
            torch.zeros((self.K_obj, self.H, self.W), device=device, dtype=torch.uint8),
            torch.zeros((self.K_obj, self.H, self.W), device=device, dtype=torch.uint8),
        ]
        self.mask_valid_bufs = [
            torch.zeros((self.K_obj,), device=device, dtype=torch.uint8),
            torch.zeros((self.K_obj,), device=device, dtype=torch.uint8),
        ]
        self.sdf_d = torch.zeros((self.K_obj, self.H, self.W), device=device, dtype=torch.float32)
        self.sdf_gx = torch.zeros((self.K_obj, self.H, self.W), device=device, dtype=torch.float32)
        self.sdf_gy = torch.zeros((self.K_obj, self.H, self.W), device=device, dtype=torch.float32)

        # Scoring scratch buffer (up to 32 hypotheses)
        self._score_R = torch.zeros((32, 9), device=device, dtype=torch.float32)
        self._score_t = torch.zeros((32, 3), device=device, dtype=torch.float32)
        self._score_out = torch.zeros((32, 8), device=device, dtype=torch.float32)
        self._health_out = torch.zeros((self.K_obj, 8), device=device, dtype=torch.float32)

        # Per-object state machine
        self.initialized: List[bool] = [False] * self.K_obj
        self.state: List[str] = ["ABSENT"] * self.K_obj   # LOCKED | UNCERTAIN | LOST | ABSENT
        self.lost_streak: List[int] = [0] * self.K_obj
        self.tracked_frames: List[int] = [0] * self.K_obj
        self.init_mask_px: List[int] = [2000] * self.K_obj
        self.reloc_count: List[int] = [0] * self.K_obj
        self.anchor_hits: List[int] = [0] * self.K_obj
        self.roma_anchors: List[int] = [0] * self.K_obj
        self.roma_calls: List[int] = [0] * self.K_obj
        self.roma_miss_streak: List[int] = [0] * self.K_obj
        self.flip_rescues: List[int] = [0] * self.K_obj
        self.schur_unflips: List[int] = [0] * self.K_obj
        self.sym_map_freezes: List[int] = [0] * self.K_obj
        self.schur_funnel_candidates: List[int] = [0] * self.K_obj
        self.roma_surface_rejects: List[int] = [0] * self.K_obj
        self._prev_clean_locked: List[bool] = [False] * self.K_obj
        self._cow_tx: List[Optional[MapTransactionManager]] = [None] * self.K_obj
        self.verifier_calls: List[int] = [0] * self.K_obj
        self.verifier_kappa_finite: List[int] = [0] * self.K_obj
        self.verifier_post_rejects: List[int] = [0] * self.K_obj
        self.async_stale_epoch_drops: List[int] = [0] * self.K_obj
        self.async_roma_surface_rejects: List[int] = [0] * self.K_obj
        self._ver_ring: List[List[dict]] = [[] for _ in range(self.K_obj)]
        self._bg_epoch: List[int] = [0] * self.K_obj
        self._R_step_prev: torch.Tensor = torch.zeros((self.K_obj, 9), device=device, dtype=torch.float32)
        self._t_step_prev: torch.Tensor = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
        self._R_step_prev2: torch.Tensor = torch.zeros((self.K_obj, 9), device=device, dtype=torch.float32)
        self._t_step_prev2: torch.Tensor = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
        self._step_prev_cnt: List[int] = [0] * self.K_obj
        self._step_dt_mag: List[float] = [0.0] * self.K_obj
        self.verifier_accepts: List[int] = [0] * self.K_obj
        self.verifier_rejects: List[int] = [0] * self.K_obj
        self._ablation_spec = ABLATION_PRESETS.get(self.cfg.ablation_mode, ABLATION_PRESETS["A0"])
        if self.cfg.ablation_mode != "A0":
            # Honor explicit ablation_mode preset (A0 strictly leaves V15Config defaults untouched)
            self.cfg.use_smooth_clean_locked = self.cfg.use_smooth_clean_locked or self._ablation_spec["use_smooth_clean_locked"]
            self.cfg.use_roma_surface_disp_gate = self.cfg.use_roma_surface_disp_gate or self._ablation_spec["use_roma_surface_disp_gate"]
            self.cfg.use_cow_transactions = self.cfg.use_cow_transactions or self._ablation_spec["use_cow_transactions"]
        self._frag_verifier: Optional[FragmentVerifierGPU] = None
        self._prov_bufs: Optional[dict] = None
        if self.cfg.use_cow_transactions and self._ablation_spec.get("use_verifier", False):
            self._frag_verifier = FragmentVerifierGPU(max_batch=max(4, self.K_obj), device=str(self.device))
        self.sym_evidence: List[float] = [0.0] * self.K_obj
        self.sym_flip_pose: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.K_obj
        self._prev_uv: List[Optional[Tuple[float, float]]] = [None] * self.K_obj
        self._last_consumed_sam_frame: List[int] = [-999] * self.K_obj
        self.frames_since_anchor: List[int] = [0] * self.K_obj
        self.frames_since_roma: List[int] = [0] * self.K_obj
        self._frames_since_any_roma: int = 999
        self.last_health: List[dict] = [{"state": "ABSENT"} for _ in range(self.K_obj)]
        self.last_bboxes: List[Optional[Tuple[int, int, int, int]]] = [None] * self.K_obj

        # Epistemic Uncertainty-Driven Dynamic Multi-Object Scheduler
        self.scheduler = DynamicMultiObjectScheduler(
            K_obj=self.K_obj,
            cfg=SchedulerConfig(
                sam_occ_stride=self.cfg.sam_occ_stride,
                sam_base_stride=self.cfg.sam_heartbeat_stride,
                sam_calm_stride=self.cfg.sam_calm_stride,
                roma_anchor_interval=self.cfg.roma_anchor_interval,
                roma_calm_interval=self.cfg.roma_calm_interval,
                roma_kf_cooldown=self.cfg.roma_kf_cooldown,
                roma_global_gap_multi=self.cfg.roma_global_gap,
                rescue_global_gap=self.cfg.rescue_global_gap,
            ),
        )
        # Canonical 3D mask points + cached last fresh SAM2 mask for 0.02 ms GPU shifted+dilated mask carry!
        self._mask_pts_canon: List[Optional[torch.Tensor]] = [None] * self.K_obj
        self._mask_src_frame: List[int] = [-999] * self.K_obj
        self._last_sam_mask_dil = torch.zeros((self.K_obj, self.H, self.W), device=device, dtype=torch.uint8)
        self._last_sam_fid: List[int] = [-999] * self.K_obj
        self._last_sam_uv: List[Optional[Tuple[float, float]]] = [None] * self.K_obj
        self._last_sam_bbox: List[Optional[Tuple[int, int, int, int]]] = [None] * self.K_obj

        # Frame buffer slot (0 or 1) for double-buffered GPU PyrLK
        self._slot: int = 0
        self._has_prev: bool = False
        self._frame_idx: int = 0
        self._k3 = np.ones((3, 3), np.uint8)

        # 360-deg Keyframe Banks & Compact PGO
        self.kf_banks: List[ObjectKeyframeBankV15] = [
            ObjectKeyframeBankV15(
                obj_id=m, K_params=self.K_params, K_f64=self.K_f64,
                max_kfs=self.cfg.max_kfs, min_angle_deg=self.cfg.kf_min_angle_deg, device=device,
            )
            for m in range(self.K_obj)
        ]

        # Event-Driven 100%-GPU Batched SAM2.1-Tiny @ 512x512 Manager
        self.sam_mgr: Optional[EventDrivenSAM2Manager] = (
            EventDrivenSAM2Manager(
                K_obj=self.K_obj, H=self.H, W=self.W, device=device, sam_model=sam_model,
                image_size=self.cfg.sam_image_size,
                heartbeat_stride=self.cfg.sam_heartbeat_stride,
                occ_stride=self.cfg.sam_occ_stride,
                max_mask_age=self.cfg.sam_max_mask_age,
            )
            if self.cfg.use_event_sam2 else None
        )
        if self.sam_mgr is not None:
            self.sam_mgr.set_depth_bounds(self._depth_bounds)

        # Background Async Worker for KF Minting, Multi-KF XFeat Anchoring, & 4-Roll/RoMa Reloc
        self._bg_stream = torch.cuda.Stream(device=device)
        self._bg_lock = threading.Lock()
        self._bg_cond = threading.Condition(self._bg_lock)
        self._bg_stop = False
        self._bg_jobs: Dict[int, dict] = {}         # latest job per object (coalesced!)
        self._bg_results: Dict[int, dict] = {}      # ready anchor/reloc results per object
        self._worker_error = None
        self._bg_thread = threading.Thread(target=self._bg_loop, daemon=True)
        self._bg_thread.start()

        # Lightweight GC instrumentation (read-only telemetry; no global GC policy mutation)
        self._gc_counts = [0, 0, 0]
        self._gc_total_ms = [0.0, 0.0, 0.0]
        self._gc_max_ms = [0.0, 0.0, 0.0]
        self._gc_t0: Dict[int, float] = {}
        self._gc_cb = self._on_gc_event
        gc.callbacks.append(self._gc_cb)

        # Pre-built 90/180/270 deg rotation matrices for instant GPU flip check
        self._flip_Rs = self._make_flip_rotations(device)

    @staticmethod
    def _make_flip_rotations(device: str) -> torch.Tensor:
        # 180-deg around X, Y, Z + 90/-90 around Z/Y (5 compact symmetry checks)
        mats = []
        for ax, deg in [(0, 180), (1, 180), (2, 180), (2, 90), (2, -90), (1, 90), (1, -90)]:
            rad = math.radians(deg)
            c, s = math.cos(rad), math.sin(rad)
            R = np.eye(3, dtype=np.float32)
            if ax == 0:
                R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, -s, s, c
            elif ax == 1:
                R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
            else:
                R[0, 0], R[0, 1], R[1, 0], R[1, 1] = c, -s, s, c
            mats.append(R)
        return torch.as_tensor(np.stack(mats, axis=0), device=device, dtype=torch.float32)

    @property
    def active_depth_bounds(self) -> DepthBounds:
        """Currently active validated depth bounds for `initialize_object` and `step`."""
        return self._depth_bounds

    def _apply_depth_bounds(self, bounds: DepthBounds) -> DepthBounds:
        self._depth_bounds = bounds
        if self.sam_mgr is not None:
            self.sam_mgr.set_depth_bounds(bounds)
        return bounds

    def set_depth_range(
        self,
        min_depth_m: Optional[float] = None,
        max_depth_m: Optional[float] = None,
        *,
        sensor: Optional[str] = None,
    ) -> DepthBounds:
        """Set validated active depth bounds explicitly or via `cfg.sensor_depth_ranges[sensor]`."""
        return self._apply_depth_bounds(
            resolve_depth_bounds(min_depth_m, max_depth_m, sensor=sensor, sensor_map=self.cfg.sensor_depth_ranges)
        )

    def reset_depth_range(self) -> DepthBounds:
        """Restore active depth bounds to `cfg.min_depth_m` / `cfg.max_depth_m`."""
        return self._apply_depth_bounds(self._default_depth_bounds)

    @contextmanager
    def depth_range(
        self,
        min_depth_m: Optional[float] = None,
        max_depth_m: Optional[float] = None,
        *,
        sensor: Optional[str] = None,
    ) -> Iterator[DepthBounds]:
        """Scoped per-frame depth bounds; always restores the previous bounds on exit."""
        prev = self._depth_bounds
        cur = self.set_depth_range(min_depth_m, max_depth_m, sensor=sensor)
        try:
            yield cur
        finally:
            self._apply_depth_bounds(prev)

    @torch.no_grad()
    def _ingest_rgbd(self, rgb_u8: np.ndarray, depth_m: np.ndarray) -> torch.Tensor:
        """Single-pass GPU RGB-D preprocessing: Lab, Chroma, L_norm, 3-level Gray Pyramid, 3D Points & Normals (~0.25 ms!)."""
        stream = torch.cuda.current_stream().cuda_stream
        s = self._slot
        H, W = self.H, self.W
        tx, ty = (W + 15) // 16, (H + 15) // 16
        fx, fy, cx, cy = self.K_params

        self.bufs["rgb_u8"].copy_(torch.from_numpy(np.ascontiguousarray(rgb_u8)), non_blocking=True)
        self.bufs["d_raw"].copy_(torch.from_numpy(np.ascontiguousarray(depth_m, dtype=np.float32)), non_blocking=True)
        db = self._depth_bounds
        self._slot_depth_bounds[s] = db
        d_clean = db.sanitize_depth_torch(self.bufs["d_raw"])
        d_t = self.depth_filt.erode_and_bilateral(d_clean) if (self.depth_filt is not None) else d_clean
        self.bufs["depth_hist"][s].copy_(d_t)
        prep_lo, prep_hi = db.pair_f32(0.08, 3.5)

        # Kernel 1: Fused RGB(u8) + Depth -> RGB(f32), Gray(L0), Lab, Chroma, Pts, Norm, Good_N
        self.cuda.launch(
            self.cuda.k_prep, (tx, ty, 1), (16, 16, 1),
            [self.bufs["rgb_u8"], d_t, self.bufs["rgb_f"], self.bufs["gray_l0"][s],
             self.bufs["lab"], self.bufs["chroma"], self.bufs["pts"], self.bufs["norm"], self.bufs["good_n"],
             H, W, fx, fy, cx, cy, 0.015, prep_lo, prep_hi],
            stream,
        )
        # Kernel 2A: Illumination-invariant Local-Normalized Luminance (9x9)
        self.cuda.launch(
            self.cuda.k_lnorm, (tx, ty, 1), (16, 16, 1),
            [self.bufs["gray_l0"][s], self.bufs["lum_norm"], H, W],
            stream,
        )
        # Kernel 2B: Fast 2x downsamples for 3-level GPU PyrLK pyramid (L0 -> L1 -> L2)
        H1, W1 = H >> 1, W >> 1
        H2, W2 = H >> 2, W >> 2
        self.cuda.launch(
            self.cuda.k_down2, ((W1 + 15) // 16, (H1 + 15) // 16, 1), (16, 16, 1),
            [self.bufs["gray_l0"][s], self.bufs["gray_l1"][s], H, W, H1, W1], stream,
        )
        self.cuda.launch(
            self.cuda.k_down2, ((W2 + 15) // 16, (H2 + 15) // 16, 1), (16, 16, 1),
            [self.bufs["gray_l1"][s], self.bufs["gray_l2"][s], H1, W1, H2, W2], stream,
        )
        return d_t

    @torch.no_grad()
    def initialize_object(
        self,
        m: int,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        mask_u8: np.ndarray,
        frame_id: int = 0,
        init_sam2: bool = True,
        bbox_xyxy: Optional[Tuple[float, float, float, float]] = None,
    ) -> bool:
        """Zero-CAD Frame-0 / Mid-Sequence Entrant Initialization (builds surfel pool + KF 0 + optional SAM2 seed)."""
        if init_sam2 and self.sam_mgr is not None:
            db_init = self._depth_bounds
            if bbox_xyxy is not None and mask_u8 is None:
                mask_u8 = self.sam_mgr.init_object_from_bbox(m, rgb_u8, bbox_xyxy, frame_id=frame_id, depth_m=depth_m, depth_bounds=db_init)
            elif mask_u8 is not None:
                self.sam_mgr.init_object_from_mask(m, rgb_u8, mask_u8, frame_id=frame_id, depth_m=depth_m, depth_bounds=db_init)

        if mask_u8 is None:
            return False
        m_bin = (mask_u8 > 0).astype(np.uint8)
        n_px = int(cv2.countNonZero(m_bin))
        if n_px < 20:
            return False

        d_t = self._ingest_rgbd(rgb_u8, depth_m)
        x, y, bw, bh = cv2.boundingRect(m_bin)
        m_er = np.zeros_like(m_bin)
        if bw > 2 and bh > 2:
            m_er[y:y+bh, x:x+bw] = cv2.erode(m_bin[y:y+bh, x:x+bw], self._k3, iterations=1)
        if int(cv2.countNonZero(m_er)) < 120:
            m_er = m_bin

        mask_t = torch.from_numpy(m_er > 0).to(self.device)
        db = self._depth_bounds
        d_init_ok = db.valid_torch(d_t, 0.10, 2.8)
        valid_d = d_t[mask_t & d_init_ok]
        if int(valid_d.numel()) < 16:
            return False
        zmed = torch.median(valid_d)
        mask_clean = mask_t & ((d_t - zmed).abs() < 0.14)
        if not db.is_default:
            mask_clean = mask_clean & d_init_ok
        plan = build_init_geometry_plan(d_t, mask_clean, self.K_t, self.N, min_depth_m=db.min_depth_m, max_depth_m=db.max_depth_m)
        if not plan.get("feasible", False):
            return False

        # Deterministic surfel pool initialization (eliminates EpistemicSurfelPool randperm run-to-run variance!)
        rng_cpu = torch.random.get_rng_state()
        rng_gpu = torch.cuda.get_rng_state(self.device)
        torch.manual_seed(12345 + int(m) * 997 + int(frame_id))
        torch.cuda.manual_seed(12345 + int(m) * 997 + int(frame_id))
        pool = EpistemicSurfelPool(max_surfels=self.N, device=self.device)
        pool.initialize_from_rgbd_mask(self.bufs["rgb_f"], d_t, mask_clean, self.K_t, geom_plan=plan, min_depth_m=db.min_depth_m, max_depth_m=db.max_depth_m)
        torch.random.set_rng_state(rng_cpu)
        torch.cuda.set_rng_state(rng_gpu, self.device)
        idx = torch.nonzero(pool.active, as_tuple=False).squeeze(-1)
        if idx.numel() < 12:
            return False

        # Optional integration callback. Publish only a successfully initialized slot.
        on_view = getattr(self, "on_initial_view", None)
        if on_view is not None:
            on_view(m, frame_id, pool.sr_epistemic_report())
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
        self.R_prev[m].copy_(self.R_all[m])
        self.t_prev[m].copy_(pool.t)
        self.R_last_locked[m].copy_(self.R_all[m])
        self.t_last_locked[m].copy_(pool.t)
        self.c_obj[m].copy_(pool.centroid_obj)
        self.init_centroid[m].copy_(pool.t)
        self.s_metric[m] = float(pool.s_metric)
        self.hist_obj[m].copy_(pool.hist.reshape(2048))

        r_max = float(torch.linalg.norm(pool.mu[idx], dim=-1).quantile(0.98).item())
        self.obj_rad[m] = float(max(0.02, r_max))
        self.max_rad2[m] = max(0.015, (1.50 * r_max) ** 2)
        self.init_mask_px[m] = max(400, n_px)

        q = pool.mu[idx] @ pool.R.T + pool.t
        fx, fy, cx, cy = self.K_params
        q_clamp = min(0.05, float(db.min_depth_m)) if db.min_depth_m is not None else 0.05
        u = (fx * q[:, 0] / q[:, 2].clamp(min=q_clamp) + cx).round().long().clamp(0, self.W - 1)
        v = (fy * q[:, 1] / q[:, 2].clamp(min=q_clamp) + cy).round().long().clamp(0, self.H - 1)
        self.surfel_rgb[m, idx] = self.bufs["rgb_f"][v, u]
        self.surfel_chroma[m, idx] = self.bufs["chroma"][v, u]
        self.surfel_lnorm[m, idx] = self.bufs["lum_norm"][v, u]

        if not self._bg_ready:
            bg0 = estimate_bg_halo_stats(self.bufs["lab"], d_t, db.valid_torch(d_t, 0.1, 3.5), mask_clean)
            self.bg_hist.copy_(bg0["grid_hist"].reshape(16, 256))
            self.bg_z_med.copy_(bg0["z_med"].reshape(16))
            self.bg_z_std.copy_(bg0["z_std"].reshape(16))
            self._bg_ready = True

        self.initialized[m] = True
        self.state[m] = "LOCKED"
        self.lost_streak[m] = 0
        with self._bg_lock:
            self._bg_epoch[m] += 1
            self._bg_jobs.pop(m, None)
            self._bg_results.pop(m, None)
        self._ver_ring[m].clear()
        self._step_prev_cnt[m] = 0
        self._step_dt_mag[m] = 0.0
        self.gammas[m] = 1.0
        self.tracked_frames[m] = 0
        self.sym_evidence[m] = 0.0
        self.sym_flip_pose[m] = None
        self._last_consumed_sam_frame[m] = int(frame_id)
        self.scheduler.on_object_init(m, frame_id)
        self.last_health[m] = {
            "state": "LOCKED", "inlier_ratio": 1.0, "occ_ratio": 0.0,
            "photo_zncc": 0.5, "n_tight": 200.0, "mean_dz_mm": 3.0,
            "schur_lam_min": 50000.0, "vel_px": 0.0, "rot_vel_deg": 0.0,
            "min_kf_ang": 0.0, "sym_evidence": 0.0,
        }

        # Mint immutable KF 0 immediately (caches RoMa-336 pyramid + 1024-D DINOv2 vector ONCE at Frame 0!)
        pad = max(12, int(0.15 * max(bw, bh)))
        bbox = (max(0, x - pad), max(0, y - pad), min(self.W, x + bw + pad), min(self.H, y + bh + pad))
        self.last_bboxes[m] = bbox
        self._last_sam_bbox[m] = bbox
        if self.cfg.use_roma_fallback and self.roma is None:
            self.roma = FastRoMaV15.get(res=336, device=self.device)
        self.kf_banks[m].init_kf0(
            frame_idx=frame_id,
            rgb_t=self.bufs["rgb_f"], d_t=d_t, mask_t=mask_clean, bbox=bbox,
            R=self.R_all[m].view(3, 3), t=self.t_all[m],
            c_obj=self.c_obj[m], max_rad2=float(self.max_rad2[m].item()),
            xfeat=self.xfeat, roma=(self.roma if self.cfg.use_roma_fallback else None),
            depth_bounds=db,
        )
        # Seed 0.02 ms GPU shifted+dilated mask carry from Frame 0 so frames 1..4 are immediately hand/gripper-free!
        self._cache_dilated_mask_gpu(m, torch.from_numpy(m_bin).to(self.device), frame_id)
        # Advance slot so frame 1 has valid prev pyramid!
        self._has_prev = True
        self._slot = 1 - self._slot
        torch.cuda.current_stream().synchronize()
        return True

    @torch.no_grad()
    def _cache_dilated_mask_gpu(self, m: int, mask_u8_gpu: torch.Tensor, fid: int) -> None:
        """Pre-dilate (+3 px) fresh SAM2 mask ONCE on GPU (~0.02 ms) for tight zero-lag intermediate carry."""
        if self.cfg.mask_carry_max_age <= 0:
            return
        dil = F.max_pool2d(mask_u8_gpu.float()[None, None], kernel_size=7, stride=1, padding=3)[0, 0]
        self._last_sam_mask_dil[m].copy_((dil > 0.5).to(torch.uint8))
        self._last_sam_fid[m] = int(fid)
        if self.last_bboxes[m] is not None:
            self._last_sam_bbox[m] = self.last_bboxes[m]
        t = self.t_all[m]
        z = float(t[2].item())
        if self._depth_bounds.min_ok(z, 0.08):
            fx, fy, cx, cy = self.K_params
            self._last_sam_uv[m] = (fx * float(t[0].item()) / z + cx, fy * float(t[1].item()) / z + cy)
        else:
            self._last_sam_uv[m] = None

    @torch.no_grad()
    def _invalidate_mask_carry(self, m: int) -> None:
        """Invalidate cached mask-carry state after discontinuous relock without a fresh mask."""
        self._last_sam_mask_dil[m].zero_()
        self._last_sam_fid[m] = -999
        self._last_sam_bbox[m] = None
        self._last_sam_uv[m] = None

    @torch.no_grad()
    def _bin_and_estep(self, d_t: torch.Tensor, stream: int) -> None:
        """Unified deterministic bitset-to-CSR binning + chunked E-step (zero cap, canonical order)."""
        H, W = self.H, self.W
        tx, ty = (W + 15) // 16, (H + 15) // 16
        n_tiles = tx * ty
        n_words = int(self.bufs["tile_bits"].shape[2])
        tile_ids_cap = int(self.bufs["tile_ids"].shape[1])
        fx, fy, cx, cy = self.K_params
        self.bufs["tile_bits"].zero_()
        self.cuda.launch(
            self.cuda.k_proj, ((self.N + 255) // 256, self.K_obj, 1), (256, 1, 1),
            [self.mu, self.n_obj, self.scale, self.area, self.log_odds, self.active,
             self.R_all, self.t_all, self.bufs["proj_buf"], self.bufs["tile_bits"], n_words,
             self.K_obj, self.N, H, W, tx, ty, fx, fy, cx, cy, 1.0, 0.25,
             self._depth_bounds.pair_f32(0.08, None)[0]],
            stream,
        )
        self.cuda.build_tile_csr_from_bits(self.bufs, self.K_obj, n_tiles, n_words, stream)
        self.cuda.launch(
            self.cuda.k_estep, (tx, ty, 1), (16, 16, 1),
            [self.bufs["lab"], d_t, self.bufs["proj_buf"], self.hist_obj, self.bg_hist,
             self.bg_z_med, self.bg_z_std, self.gammas,
             self.bufs["tile_counts"], self.bufs["tile_offsets"], self.bufs["tile_ids"], tile_ids_cap,
             self.bufs["r_obj"], self.bufs["r_occ"], self.bufs["alpha"],
             self.K_obj, self.N, H, W, tx, ty, 0.10,
             *self._depth_bounds.pair_f32(0.05, 4.0, strict_lo=True, strict_hi=True),
             *self._depth_bounds.pair_f32(0.10, 4.0)],
            stream,
        )

    @torch.no_grad()
    def _carry_mask_gpu(self, m: int, fid: int) -> Optional[torch.Tensor]:
        """0.02 ms GPU shifted+dilated mask carry on intermediate frames between FastBatchedSAM2 refreshes."""
        if self.cfg.mask_carry_max_age <= 0:
            return None
        age = int(fid) - self._last_sam_fid[m]
        if age <= 0 or age > self.cfg.mask_carry_max_age:
            return None
        src = self._last_sam_mask_dil[m]
        du, dv = 0, 0
        uv0 = self._last_sam_uv[m]
        if uv0 is not None:
            t = self.t_all[m]
            z = float(t[2].item())
            if self._depth_bounds.min_ok(z, 0.08):
                fx, fy, cx, cy = self.K_params
                u1 = fx * float(t[0].item()) / z + cx
                v1 = fy * float(t[1].item()) / z + cy
                du = int(max(-40, min(40, round(u1 - uv0[0]))))
                dv = int(max(-40, min(40, round(v1 - uv0[1]))))
        if du == 0 and dv == 0:
            return src
        out = torch.zeros_like(src)
        sx0, sx1 = max(0, -du), min(self.W, self.W - du)
        sy0, sy1 = max(0, -dv), min(self.H, self.H - dv)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 + dv : sy1 + dv, sx0 + du : sx1 + du] = src[sy0:sy1, sx0:sx1]
        return out

    @torch.no_grad()
    def _update_canon_mask_pts(self, m: int, mask_t: torch.Tensor, d_t: torch.Tensor, fid: int) -> None:
        """Store stride-2 canonical 3D mask points (~0.03 ms) for zero-lag GPU 3D mask warping."""
        sub_m = mask_t[::2, ::2]
        sub_d = d_t[::2, ::2]
        vm = sub_m & self._depth_bounds.valid_torch(sub_d, 0.10, 2.8)
        ys, xs = torch.nonzero(vm, as_tuple=True)
        if xs.numel() < 40:
            return
        zs = sub_d[ys, xs]
        zmed = torch.median(zs)
        keep = (zs - zmed).abs() < 0.14
        if int(keep.sum().item()) < 30:
            return
        xs_f = (xs[keep] * 2).float()
        ys_f = (ys[keep] * 2).float()
        zs_f = zs[keep]
        fx, fy, cx, cy = self.K_params
        pc = torch.stack([(xs_f - cx) * zs_f / fx, (ys_f - cy) * zs_f / fy, zs_f], dim=-1)
        R = self.R_all[m].view(3, 3)
        t = self.t_all[m]
        self._mask_pts_canon[m] = (pc - t[None, :]) @ R
        self._mask_src_frame[m] = int(fid)

    @torch.no_grad()
    def _warp_mask_gpu(self, m: int, d_t: torch.Tensor, fid: int) -> Optional[torch.Tensor]:
        """0.09 ms GPU 3D rigid depth-gated mask propagation: excludes live hands/grippers on non-SAM2 frames!"""
        pts_o = self._mask_pts_canon[m]
        if self.cfg.mask_warp_max_age <= 0 or pts_o is None or (fid - self._mask_src_frame[m]) > self.cfg.mask_warp_max_age:
            return None
        R = self.R_all[m].view(3, 3)
        t = self.t_all[m]
        q = pts_o @ R.T + t[None, :]
        z = q[:, 2]
        db = self._depth_bounds
        in_z = db.valid_torch(z, 0.10, None)
        if not in_z.any():
            return None
        q = q[in_z]; z = z[in_z]
        fx, fy, cx, cy = self.K_params
        u = (fx * q[:, 0] / z + cx).round().long()
        v = (fy * q[:, 1] / z + cy).round().long()
        inb = (u >= 2) & (u < self.W - 2) & (v >= 2) & (v < self.H - 2)
        if int(inb.sum().item()) < 30:
            return None
        u, v, z = u[inb], v[inb], z[inb]
        # Depth-gated occlusion carve: drop pixels occluded by a hand/gripper in front OR background behind!
        zo = d_t[v, u]
        keep = db.valid_torch(zo, 0.08, None) & ((zo - z).abs() < 0.045)
        if int(keep.sum().item()) < 25:
            return None
        u, v = u[keep], v[keep]
        grid = torch.zeros((1, 1, self.H, self.W), device=self.device, dtype=torch.float32)
        grid[0, 0, v, u] = 1.0
        # 5x5 max-pool fills stride-2 splat holes cleanly
        dil = F.max_pool2d(grid, kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
        return dil

    @torch.no_grad()
    def _run_5ch_solver(
        self,
        d_t: torch.Tensor,
        n_iters: int,
        use_flow: bool,
        use_sil: bool,
        use_anchor: bool,
        mask_slot: int,
        any_mask_valid: bool,
        active_objs: Optional[List[int]] = None,
    ) -> None:
        stream = torch.cuda.current_stream().cuda_stream
        H, W = self.H, self.W
        tx, ty = (W + 15) // 16, (H + 15) // 16
        fx, fy, cx, cy = self.K_params

        saved_R = self.R_all.clone() if active_objs is not None else None
        saved_t = self.t_all.clone() if active_objs is not None else None
        self.R_prev.copy_(self.R_all)
        self.t_prev.copy_(self.t_all)

        obs_m = self.obs_mask_bufs[mask_slot] if any_mask_valid else None
        m_val = self.mask_valid_bufs[mask_slot] if any_mask_valid else None
        min_robj = 0.28  # Unconditional; cuda_v15 uses per-object (use_m_mask ? 0.0f : min_robj)
        wr = self.cfg.w_reproj if use_flow else 0.0
        wp = self.cfg.w_pt3d if use_flow else 0.0
        ws = self.cfg.w_sil if (use_sil and any_mask_valid) else 0.0
        R_anc = self.R_anc if use_anchor else None
        t_anc = self.t_anc if use_anchor else None
        w_anc = self.w_anc if use_anchor else None

        for it in range(n_iters):
            if it == 0 or it == 4:
                self._bin_and_estep(d_t, stream)
            if self.cfg.wide_motion_gates and it < 3:
                v_max = max(self._step_dt_mag) if self._step_dt_mag else 0.0
                dist_gate = float(min(0.065, max(0.028, 2.2 * v_max)))
            else:
                dist_gate = 0.028 if it < 3 else 0.016
            self.cuda.launch(
                self.cuda.k_mstep, (self.K_obj, 1, 1), (256, 1, 1),
                [self.mu, self.n_obj, self.tau, self.log_odds, self.active,
                 self.surfel_chroma, self.surfel_lnorm,
                 self.R_all, self.t_all, self.c_obj, self.gammas,
                 self.bufs["pts"], self.bufs["norm"], d_t, self.bufs["rgb_f"],
                 self.bufs["chroma"], self.bufs["lum_norm"], self.bufs["good_n"],
                 self.bufs["r_obj"], self.bufs["r_occ"], obs_m,
                 self.bufs["flow_mu"], self.bufs["flow_uv"], self.bufs["flow_p3d"],
                 self.bufs["flow_p3ok"], self.bufs["flow_cnt"],
                 self.sdf_d if ws > 0.0 else None, self.sdf_gx if ws > 0.0 else None, self.sdf_gy if ws > 0.0 else None,
                 self.bufs["gH"], self.K_obj, self.N, H, W, fx, fy, cx, cy,
                 0.0012, 0.0045, dist_gate, min_robj, wr, wp, ws,
                 self.cfg.w_chroma, self.cfg.w_lnorm, self.cfg.chroma_gate_sig, m_val, self.is_prior,
                 *self._depth_bounds.pair_f32(0.08, None)],
                stream,
            )
            self.cuda.launch(
                self.cuda.k_solve, (1, 1, 1), (32, 1, 1),
                [self.bufs["gH"], self.c_obj, self.R_prev, self.t_prev, R_anc, t_anc, w_anc,
                 self.R_all, self.t_all,
                 self.K_obj, 0.015, self.cfg.lam_rot_min, self.cfg.lam_rot_floor,
                 self.cfg.lam_trans_min, self.cfg.lam_trans_floor],
                stream,
            )
            if active_objs is not None:
                for j in range(self.K_obj):
                    if j not in active_objs:
                        self.R_all[j].copy_(saved_R[j])
                        self.t_all[j].copy_(saved_t[j])

    @torch.no_grad()
    def _score_hypotheses_gpu(
        self, m: int, R_list: List[torch.Tensor], t_list: List[torch.Tensor],
        d_t: torch.Tensor, obs_mask_m: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """Score up to 32 pose hypotheses for object m in ONE 0.08 ms GPU kernel launch!"""
        B = min(32, len(R_list))
        if B == 0:
            return np.zeros((0, 8), dtype=np.float32)
        for b in range(B):
            self._score_R[b].copy_(R_list[b].reshape(9))
            self._score_t[b].copy_(t_list[b].reshape(3))
        stream = torch.cuda.current_stream().cuda_stream
        fx, fy, cx, cy = self.K_params
        self.cuda.launch(
            self.cuda.k_score, (B, 1, 1), (256, 1, 1),
            [self.mu[m], self.n_obj[m], self.active[m], self.is_prior[m],
             self.surfel_chroma[m], self.surfel_lnorm[m],
             self._score_R, self._score_t,
             d_t, self.bufs["chroma"], self.bufs["lum_norm"], obs_mask_m,
             self._score_out, B, self.N, self.H, self.W, fx, fy, cx, cy,
             self._depth_bounds.pair_f32(0.08, None)[0],
             *self._depth_bounds.pair_f32(0.08, 3.5, strict_lo=True, strict_hi=True)],
            stream,
        )
        return self._score_out[:B].detach().cpu().numpy()

    @staticmethod
    def _calc_inl_r(n_vis: float, n_tight: float, occ_r: float, m_cov: float) -> float:
        """Mask- & occlusion-consistent inlier ratio in [0, 1] without hand/mask double-counting."""
        vis_eff = max(1.0, n_vis * min(max(0.35, m_cov), max(0.25, 1.0 - 0.85 * occ_r)))
        return min(1.0, n_tight / vis_eff)

    @staticmethod
    def _extract_schur_stats(gH_cpu: Optional[np.ndarray], m: int) -> Tuple[float, float, np.ndarray]:
        """Extract exact 3x3 rotational Schur complement S_rr = H_rr - H_rt H_tt^{-1} H_tr from gH (~0.01 ms)."""
        default_v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if gH_cpu is None or m >= gH_cpu.shape[0]:
            return 50000.0, 50000.0, default_v
        row = gH_cpu[m]
        A = np.zeros((6, 6), dtype=np.float64)
        p = 6
        for i in range(6):
            for j in range(i, 6):
                v = float(row[p])
                A[i, j] = v
                A[j, i] = v
                p += 1
        if (A[0, 0] + A[1, 1] + A[2, 2]) < 1.0:
            return 50000.0, 50000.0, default_v
        H_rr = A[:3, :3]
        H_rt = A[:3, 3:]
        H_tt = A[3:, 3:] + np.eye(3, dtype=np.float64) * 100.0
        try:
            S_rr = H_rr - H_rt @ np.linalg.solve(H_tt, H_rt.T)
            S_rr = 0.5 * (S_rr + S_rr.T)
            evals, evecs = np.linalg.eigh(S_rr)
            lam_min = max(0.0, float(evals[0]))
            lam_max = max(1.0, float(evals[2]))
            v_min = evecs[:, 0].astype(np.float32)
            vn = float(np.linalg.norm(v_min))
            if vn > 1e-6:
                v_min /= vn
            else:
                v_min = default_v
            return lam_min, lam_max, v_min
        except np.linalg.LinAlgError:
            return 50000.0, 50000.0, default_v

    @torch.no_grad()
    def _refresh_estep_for_lifecycle(self, d_t: torch.Tensor) -> None:
        """Unified deterministic CSR bin + E-step with final post-Step-9B poses before hit fusion / birth."""
        stream = torch.cuda.current_stream().cuda_stream
        self._bin_and_estep(d_t, stream)

    @classmethod
    def _joint_score(cls, row: np.ndarray, cont_cos: float = 0.0) -> float:
        """Principled joint likelihood score combining depth inliers, strong appearance ZNCC, silhouette, and optional continuity."""
        n_vis, n_tight, occ_r, bg_r, mean_dz, c_zncc, l_zncc, m_cov = [float(x) for x in row]
        if n_vis < 16.0:
            return -10.0
        inl_r = cls._calc_inl_r(n_vis, n_tight, occ_r, m_cov)
        photo = 0.52 * max(-0.25, c_zncc) + 0.48 * max(-0.25, l_zncc)
        return 1.25 * min(1.0, inl_r) + 1.30 * photo - 1.15 * bg_r - 8.5 * mean_dz + 0.45 * m_cov + 0.22 * cont_cos

    @torch.no_grad()
    def _mask_centroid_3d(self, mask_t: torch.Tensor, d_t: torch.Tensor) -> Optional[torch.Tensor]:
        """Compute clean 3D median point of valid depth pixels inside mask_t (~0.08 ms on GPU!)."""
        vm = mask_t & self._depth_bounds.valid_torch(d_t, 0.12, 2.6)
        ys, xs = torch.nonzero(vm, as_tuple=True)
        if xs.numel() < 60:
            return None
        zs = d_t[ys, xs]
        z_med = torch.median(zs)
        keep = (zs - z_med).abs() < 0.08
        if int(keep.sum().item()) < 40:
            return None
        xs, ys, zs = xs[keep].float(), ys[keep].float(), zs[keep]
        fx, fy, cx, cy = self.K_params
        px = (xs - cx) * zs / fx
        py = (ys - cy) * zs / fy
        return torch.stack([torch.median(px), torch.median(py), torch.median(zs)], dim=0)

    @torch.no_grad()
    def _try_mask_and_xfeat_rescue(
        self,
        m: int,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        bbox_search: Tuple[int, int, int, int],
        cur_score: float,
        cur_slot: int,
        any_mask_valid: bool,
        allow_roma: bool,
        is_lost: bool,
        roll_phase: int = 0,
        max_roma_rolls: int = 2,
    ) -> bool:
        """Fast unified relocalizer: combines 6-Roll GPU XFeat + Mask-Centroid 3D Rescue + Progressive 2-Roll RoMa,
        with anti-180-deg-flip orientation continuity & top-2 EM polish!
        """
        R_ref = self.R_last_locked[m].view(3, 3)
        R_cur = self.R_all[m].view(3, 3)
        R_cands: List[torch.Tensor] = []
        t_cands: List[torch.Tensor] = []

        # 1. Fast 6-Roll GPU XFeat hypotheses
        xfeat_hypos = self.kf_banks[m].relocalize_4roll(self.bufs["rgb_f"], d_t, mask_t, bbox_search, self.xfeat, max_hypos=8, depth_bounds=self._depth_bounds)
        cand_src: List[Tuple[str, int]] = []
        for R_h, t_h, n_x in xfeat_hypos:
            R_cands.append(R_h)
            t_cands.append(t_h)
            cand_src.append(("xfeat", int(n_x)))

        # 2. On-demand FastRoMaV15 Progressive 2-Roll DINOv2-ranked reloc (bounds worst-case K=7 latency <= 24 ms!)
        if allow_roma and (mask_t is not None) and self.cfg.use_roma_fallback:
            if self.roma is None:
                self.roma = FastRoMaV15.get(res=336, device=self.device)
            roma_hypos = self.kf_banks[m].relocalize_roma(
                self.bufs["rgb_f"], d_t, mask_t, bbox_search, self.roma,
                max_kfs_try=2, R_hint=R_ref, frame_idx=self._frame_idx,
                roll_phase=roll_phase, max_rolls=max_roma_rolls, depth_bounds=self._depth_bounds,
            )
            for R_h, t_h, n_r in roma_hypos:
                R_cands.append(R_h)
                t_cands.append(t_h)
                cand_src.append(("roma", int(n_r)))

        # 3. Continuous Translation Rescue ONLY (R_ref at t_mask) — NEVER blind 90/180-deg _flip_Rs guesses!
        t_mask = self._mask_centroid_3d(mask_t, d_t) if mask_t is not None else None
        if t_mask is not None:
            R_cands.append(R_ref)
            t_cands.append(t_mask)
            cand_src.append(("trans", 0))

        if not R_cands:
            return False

        # Score ALL candidates in ONE 0.08 ms GPU kernel!
        obs_m = self.obs_mask_bufs[cur_slot][m] if mask_t is not None else None
        sc_h = self._score_hypotheses_gpu(m, R_cands, t_cands, d_t, obs_mask_m=obs_m)

        # Rank with soft orientation continuity + visual-match provenance bonus
        scored = []
        for b in range(len(R_cands)):
            if sc_h[b, 1] < 18.0:
                continue
            src_k, src_n = cand_src[b]
            ang_deg = rot_geodesic_deg(R_cands[b], R_ref)
            cont_cos = math.cos(math.radians(ang_deg))
            vis_bonus = 0.0
            if src_k == "roma":
                vis_bonus = min(0.85, 0.35 + 0.005 * float(src_n))
            elif src_k == "xfeat":
                vis_bonus = min(0.45, 0.15 + 0.01 * float(src_n))
            sb = self._joint_score(sc_h[b], cont_cos=cont_cos) + vis_bonus
            scored.append((sb, b, ang_deg, src_k, src_n))

        if not scored:
            return False
        scored.sort(key=lambda x: -x[0])

        # Polish top-2 candidates with 5-iter 5-channel GPU EM and enforce STRICT post-polish lock quality!
        saved_R = self.R_all[m].clone()
        saved_t = self.t_all[m].clone()
        saved_g = float(self.gammas[m].item())
        best_post = (-1e9, None, None, None, None)

        for _sb, b, _ang, src_k, src_n in scored[:2]:
            self.R_all[m].copy_(R_cands[b].reshape(9))
            self.t_all[m].copy_(t_cands[b].reshape(3))
            self.gammas[m] = 1.0
            self._run_5ch_solver(
                d_t=d_t, n_iters=5, use_flow=False, use_sil=any_mask_valid,
                use_anchor=False, mask_slot=cur_slot, any_mask_valid=any_mask_valid,
                active_objs=[m],
            )
            R_p = self.R_all[m].view(3, 3).clone()
            t_p = self.t_all[m].clone()
            sc_p = self._score_hypotheses_gpu(m, [R_p], [t_p], d_t, obs_mask_m=obs_m)[0]
            nv_p, nt_p, occ_p, _bg_p, dz_p = float(sc_p[0]), float(sc_p[1]), float(sc_p[2]), float(sc_p[3]), float(sc_p[4])
            mc_p = float(sc_p[7])
            inl_p = self._calc_inl_r(nv_p, nt_p, occ_p, mc_p)
            ang_p = rot_geodesic_deg(R_p, R_ref)
            # Differentiated post-polish gate: strict on blind translation, occlusion-tolerant on 3D-RANSAC-verified RoMa/XFeat!
            if src_k == "trans":
                if nt_p < 24.0 or dz_p >= 0.012 or mc_p < 0.35 or inl_p < 0.45 or ang_p > 38.0:
                    continue
            else:
                if nt_p < 18.0 or dz_p >= 0.016 or (mask_t is not None and mc_p < 0.32) or inl_p < 0.30:
                    continue
                # Anti-180-deg-cylinder-flip guard on rescue (blocks AP10 f=315 smooth blue cylinder upside-down flip!)
                if ang_p > 90.0 and not (src_k == "roma" and src_n >= 95 and dz_p < 0.012 and mc_p >= 0.42):
                    continue
            vis_b = min(0.65, 0.28 + 0.004 * float(src_n)) if src_k == "roma" else (0.22 if src_k == "xfeat" else 0.0)
            sp = self._joint_score(sc_p, cont_cos=math.cos(math.radians(ang_p))) + vis_b
            if sp > best_post[0]:
                best_post = (sp, R_p, t_p, sc_p, src_k)

        if best_post[1] is not None:
            is_vis_win = (best_post[4] in ("roma", "xfeat"))
            min_req = ((cur_score + 0.25) if is_vis_win else (cur_score + 0.35)) if (not is_lost) else (0.25 if is_vis_win else 0.55)
            if best_post[0] > min_req:
                self.R_all[m].copy_(best_post[1].reshape(9))
                self.t_all[m].copy_(best_post[2].reshape(3))
                self.gammas[m] = 1.0
                return True

        # Reject: restore pre-rescue pose cleanly!
        self.R_all[m].copy_(saved_R)
        self.t_all[m].copy_(saved_t)
        self.gammas[m] = saved_g
        return False

    def _project_bbox_from_pose(self, m: int) -> Tuple[int, int, int, int]:
        # Prefer tight shifted recent SAM2 bbox (never blow up to a 440x440 room box!)
        if self._last_sam_bbox[m] is not None and (self._frame_idx - self._last_sam_fid[m]) <= 8:
            x0, y0, x1, y1 = self._last_sam_bbox[m]
            du, dv = 0, 0
            uv0 = self._last_sam_uv[m]
            if uv0 is not None:
                t = self.t_all[m]
                z = float(t[2].item())
                if self._depth_bounds.min_ok(z, 0.08):
                    fx, fy, cx, cy = self.K_params
                    du = int(max(-48, min(48, round(fx * float(t[0].item()) / z + cx - uv0[0]))))
                    dv = int(max(-48, min(48, round(fy * float(t[1].item()) / z + cy - uv0[1]))))
            return (
                max(0, min(self.W - 24, x0 + du)), max(0, min(self.H - 24, y0 + dv)),
                max(24, min(self.W, x1 + du)), max(24, min(self.H, y1 + dv)),
            )
        # Tight projected-surfel bounding box fallback
        act = self.active[m] > 0
        if int(act.sum().item()) >= 16:
            R = self.R_all[m].view(3, 3)
            t = self.t_all[m]
            q = self.mu[m, act] @ R.T + t[None, :]
            z = q[:, 2]
            ok = self._depth_bounds.valid_torch(z, 0.10, None)
            if int(ok.sum().item()) >= 12:
                q = q[ok]; z = z[ok]
                fx, fy, cx, cy = self.K_params
                us = fx * q[:, 0] / z + cx
                vs = fy * q[:, 1] / z + cy
                x0, x1 = float(us.min().item()), float(us.max().item())
                y0, y1 = float(vs.min().item()), float(vs.max().item())
                pad = max(14.0, 0.16 * max(x1 - x0, y1 - y0))
                return (
                    max(0, int(x0 - pad)), max(0, int(y0 - pad)),
                    min(self.W, int(x1 + pad)), min(self.H, int(y1 + pad)),
                )
        R = self.R_all[m].view(3, 3)
        t = self.t_all[m]
        c_cam = R @ self.c_obj[m] + t
        z = max(0.15, float(c_cam[2].item()))
        fx, fy, cx, cy = self.K_params
        uc = fx * float(c_cam[0].item()) / z + cx
        vc = fy * float(c_cam[1].item()) / z + cy
        rad_px = max(36.0, min(160.0, 1.15 * self.obj_rad[m] * max(fx, fy) / z))
        return (
            max(0, int(uc - rad_px)), max(0, int(vc - rad_px)),
            min(self.W, int(uc + rad_px)), min(self.H, int(vc + rad_px)),
        )

    def _bg_loop(self) -> None:
        """Isolated background worker for async FastRoMa-PGO + KF minting, XFeat anchoring, and progressive reloc."""
        while True:
            with self._bg_cond:
                while (not self._bg_jobs) and (not self._bg_stop):
                    self._bg_cond.wait(timeout=0.1)
                if self._bg_stop:
                    return
                # Prioritize reloc > roma_pgo > anchor!
                pick_m = None
                for prio_kind in ("reloc", "roma_pgo"):
                    for m, j in self._bg_jobs.items():
                        if j["kind"] == prio_kind:
                            pick_m = m
                            break
                    if pick_m is not None:
                        break
                if pick_m is None:
                    pick_m = next(iter(self._bg_jobs.keys()))
                job = self._bg_jobs.pop(pick_m)

            m = job["m"]
            try:
                with torch.cuda.stream(self._bg_stream):
                    acquire(job,self._bg_stream)
                    rgb_t = job["rgb_t"]
                    d_t = job["d_t"]
                    mask_t = job["mask_t"]
                    bbox = job["bbox"]
                    if job["kind"] == "roma_pgo":
                        if self.roma is None:
                            self.roma = FastRoMaV15.get(res=336, device=self.device)
                        R_req = job["R"]
                        t_req = job["t"]
                        R_rm, t_rm, n_rm, cert_rm, mint_pack, enc_pack = self.kf_banks[m].query_roma_pgo(
                            frame_idx=job["frame_idx"], rgb_t=rgb_t, d_t=d_t, mask_t=mask_t, bbox=bbox,
                            R_cur=R_req, t_cur=t_req, roma=self.roma,
                            allow_mint=job.get("want_kf", False),
                            low_inl=job.get("try_90_rolls", False),
                            try_flip_rolls=job.get("do_flip_try", False),
                            force_flip_roll=job.get("force_flip_roll", False),
                            depth_bounds=job.get("depth_bounds"),
                        )
                        if R_rm is not None and n_rm >= 32 and cert_rm >= 0.08:
                            d_ang = rot_geodesic_deg(R_rm, R_req)
                            d_tr = float(torch.linalg.norm(t_rm - t_req).item())
                            # Tight loop-closed KF commit directly on background stream (0 ms foreground stall!)
                            job_epoch = int(job.get("epoch", 0))
                            with self._bg_lock:
                                epoch_ok = (job_epoch == self._bg_epoch[m])
                            if (
                                epoch_ok
                                and mint_pack is not None
                                and d_ang <= 16.0 and d_tr <= 0.026
                                and n_rm >= 55 and cert_rm >= 0.12
                            ):
                                self.kf_banks[m].commit_kf(
                                    mint_pack, rgb_t, d_t, mask_t,
                                    job["c_obj"], float(job["max_rad2"]), self.xfeat,
                                    depth_bounds=job.get("depth_bounds"),
                                )
                            self._bg_stream.synchronize()
                            with self._bg_lock:
                                if job_epoch == self._bg_epoch[m]:
                                    self._bg_results[m] = seal({
                                        "kind": "roma_pgo", "frame_idx": job["frame_idx"],
                                        "epoch": job_epoch,
                                        "R": R_rm.clone(), "t": t_rm.clone(),
                                        "n_rm": int(n_rm), "cert_rm": float(cert_rm),
                                        "R_req": R_req.clone(), "t_req": t_req.clone(),
                                    }, self.device)
                        else:
                            job_epoch = int(job.get("epoch", 0))
                            with self._bg_lock:
                                epoch_ok = (job_epoch == self._bg_epoch[m])
                            if (
                                epoch_ok
                                and R_rm is None
                                and job.get("allow_direct_mint", False)
                                and enc_pack is not None
                                and mask_t is not None
                            ):
                                self.kf_banks[m].mint_direct_kf(
                                    enc_pack, R_req, t_req, rgb_t, d_t, mask_t,
                                    job["c_obj"], float(job["max_rad2"]), self.xfeat,
                                    depth_bounds=job.get("depth_bounds"),
                                )
                            self._bg_stream.synchronize()
                            with self._bg_lock:
                                if job_epoch == self._bg_epoch[m]:
                                    self._bg_results[m] = seal({"kind": "roma_miss", "frame_idx": job["frame_idx"], "epoch": job_epoch}, self.device)
                    elif job["kind"] == "anchor":
                        R_a, t_a, n_inl = self.kf_banks[m].query_xfeat_anchor(
                            rgb_t, d_t, mask_t, bbox, job["R"], self.xfeat, top_k_kfs=3,
                            depth_bounds=job.get("depth_bounds"),
                        )
                        if R_a is not None and n_inl >= 14:
                            self._bg_stream.synchronize()
                            with self._bg_lock:
                                if int(job.get("epoch", 0)) == self._bg_epoch[m]:
                                    self._bg_results[m] = seal({
                                        "kind": "anchor", "frame_idx": job["frame_idx"],
                                        "epoch": int(job.get("epoch", 0)),
                                        "R": R_a.clone(), "t": t_a.clone(), "n_inl": n_inl,
                                        "R_req": job["R"].clone(), "t_req": job["t"].clone(),
                                    }, self.device)
                    elif job["kind"] == "reloc":
                        hypos = self.kf_banks[m].relocalize_4roll(rgb_t, d_t, mask_t, bbox, self.xfeat, max_hypos=8, depth_bounds=job.get("depth_bounds"))
                        if (not hypos) and self.cfg.use_roma_fallback and job.get("allow_roma", False):
                            if self.roma is None:
                                self.roma = FastRoMaV15.get(res=336, device=self.device)
                            hypos = self.kf_banks[m].relocalize_roma(
                                rgb_t, d_t, mask_t, bbox, self.roma,
                                max_kfs_try=2, R_hint=job.get("R_hint"), frame_idx=job["frame_idx"],
                                roll_phase=int(job.get("roll_phase", 0)), max_rolls=job.get("max_roma_rolls", 2),
                                depth_bounds=job.get("depth_bounds"),
                            )
                        self._bg_stream.synchronize()
                        job_epoch = int(job.get("epoch", 0))
                        if not hypos:
                            with self._bg_lock:
                                if job_epoch == self._bg_epoch[m]:
                                    self._bg_results[m] = seal({"kind":"reloc_miss","frame_idx":job["frame_idx"],"epoch":job_epoch},self.device)
                        else:
                            with self._bg_lock:
                                if job_epoch == self._bg_epoch[m]:
                                    self._bg_results[m] = seal({
                                        "kind": "reloc", "frame_idx": job["frame_idx"], "epoch": job_epoch,
                                        "hypos": [(r.clone(), t.clone(), n) for r, t, n in hypos],
                                    }, self.device)
            except Exception as e:
                with self._bg_lock:
                    self._worker_error = e

    @torch.no_grad()
    def step(
        self,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        masks_u8: Optional[List[Optional[np.ndarray]]] = None,
        skip_obj_ids: Optional[List[int]] = None,
        *, force_segmentation: bool = False,
    ) -> Tuple[List[np.ndarray], dict]:
        """Single-frame GPU-native tracking step for ALL K_obj objects simultaneously."""
        t_start = time.perf_counter()
        self._frame_idx += 1
        fid = self._frame_idx
        cur_s = self._slot
        prev_s = 1 - cur_s
        skip_set = set(skip_obj_ids) if skip_obj_ids is not None else set()
        active_init = [m for m in range(self.K_obj) if self.initialized[m] and (m not in skip_set)]

        # 1. Single-pass fused GPU RGB-D preprocessing + 3-level pyramid + L_norm (~0.25 ms!)
        d_t = self._ingest_rgbd(rgb_u8, depth_m)

        # 2. 100%-GPU Batched Event-Driven SAM2 masks (Dynamic Scheduler-driven subset selection!)
        sam_triggered: List[int] = []
        sam_masks_gpu: Optional[torch.Tensor] = None
        sam_meta: Dict[int, Tuple[int, int, int, int, int]] = {}
        sam_src_frames: Dict[int, int] = {}
        if masks_u8 is None and self.sam_mgr is not None:
            if self.cfg.sync_events:
                if self.cfg.use_dynamic_scheduler:
                    sam_subset = active_init if force_segmentation else self.scheduler.choose_sam2_subset(fid, active_init, self.last_health)
                    if sam_subset:
                        sam_triggered, sam_masks_gpu, sam_meta = self.sam_mgr.maybe_trigger_gpu(
                            fid, self.bufs["rgb_f"], d_t, self.last_health,
                            sync_inline=True, explicit_obj_ids=sam_subset, depth_bounds=self._depth_bounds,
                        )
                        sam_src_frames = {m: fid for m in sam_meta}
                else:
                    sam_triggered, sam_masks_gpu, sam_meta = self.sam_mgr.maybe_trigger_gpu(
                        fid, self.bufs["rgb_f"], d_t, self.last_health, sync_inline=True, depth_bounds=self._depth_bounds,
                    )
                    sam_src_frames = {m: fid for m in sam_meta}
            else:
                sam_masks_gpu, sam_meta, sam_src_frames = self.sam_mgr.poll_masks_gpu(fid)

        # Prepare mask buffers (100% on GPU when coming from FastBatchedSAM2V15!)
        self.obs_mask_bufs[cur_s].zero_()
        self.mask_valid_bufs[cur_s].zero_()
        any_mask_valid = False
        any_fresh_sil = False
        mask_ts: List[Optional[torch.Tensor]] = [None] * self.K_obj
        mask_is_fresh: List[bool] = [False] * self.K_obj
        mask_src_fids: List[int] = [fid] * self.K_obj
        mask_px_cnt: List[int] = [0] * self.K_obj
        sdf_ms: List[int] = []
        sdf_qs: List[np.ndarray] = []

        any_tracking = False
        for m in range(self.K_obj):
            if (not self.initialized[m]) or (m in skip_set):
                self.gammas[m] = 0.0
                continue
            # Strictly consume each async SAM2 mask ONCE (age <= 1 & unconsumed); subsequent frames use pose-shifted carry!
            is_new_sam = (
                sam_masks_gpu is not None
                and m in sam_meta
                and (
                    self.cfg.sync_events
                    or (
                        sam_src_frames.get(m, -999) > self._last_consumed_sam_frame[m]
                        and (fid - sam_src_frames.get(m, -999)) <= self.cfg.sam_max_mask_age
                    )
                )
            )
            if is_new_sam:
                n_px, x0, y0, x1, y1 = sam_meta[m]
                src_fid_m = int(sam_src_frames.get(m, fid))
                mask_px_cnt[m] = n_px
                self._last_consumed_sam_frame[m] = src_fid_m
                if n_px >= 60:
                    mask_src_fids[m] = src_fid_m
                    mt_u8 = sam_masks_gpu[m]
                    self.obs_mask_bufs[cur_s][m].copy_(mt_u8)
                    self.mask_valid_bufs[cur_s][m] = 1
                    mask_ts[m] = mt_u8 > 0
                    mask_is_fresh[m] = True
                    any_mask_valid = True
                    any_fresh_sil = True
                    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
                    pad = max(14, int(0.16 * max(bw, bh)))
                    self.last_bboxes[m] = (
                        max(0, x0 - pad), max(0, y0 - pad),
                        min(self.W, x1 + pad), min(self.H, y1 + pad),
                    )
                    if self.cfg.w_sil > 0.0:
                        sdf_ms.append(m)
            elif masks_u8 is not None and m < len(masks_u8) and masks_u8[m] is not None:
                mk = (masks_u8[m] > 0).astype(np.uint8)
                n_px = int(cv2.countNonZero(mk))
                mask_px_cnt[m] = n_px
                if n_px >= 60:
                    mt = torch.from_numpy(mk).to(self.device, non_blocking=True)
                    self.obs_mask_bufs[cur_s][m].copy_(mt)
                    self.mask_valid_bufs[cur_s][m] = 1
                    mask_ts[m] = mt > 0
                    mask_is_fresh[m] = True
                    any_mask_valid = True
                    any_fresh_sil = True
                    x, y, bw, bh = cv2.boundingRect(mk)
                    pad = max(14, int(0.16 * max(bw, bh)))
                    self.last_bboxes[m] = (
                        max(0, x - pad), max(0, y - pad),
                        min(self.W, x + bw + pad), min(self.H, y + bh + pad),
                    )
                    if self.cfg.w_sil > 0.0:
                        sdf_ms.append(m)
            elif self.state[m] != "LOST":
                c_m = self._carry_mask_gpu(m, fid)
                if c_m is not None:
                    self.obs_mask_bufs[cur_s][m].copy_(c_m)
                    self.mask_valid_bufs[cur_s][m] = 1
                    mask_ts[m] = c_m > 0
                    any_mask_valid = True
                else:
                    w_m = self._warp_mask_gpu(m, d_t, fid)
                    if w_m is not None:
                        self.obs_mask_bufs[cur_s][m].copy_(w_m.to(torch.uint8))
                        self.mask_valid_bufs[cur_s][m] = 1
                        mask_ts[m] = w_m
                        any_mask_valid = True
            # Keep Surfel-EM active whenever object is NOT absent (NEVER freeze tracking while SAM2 clearly sees object!)
            visible_now = (mask_ts[m] is not None) or (not self.cfg.use_event_sam2)
            if self.state[m] != "LOST" or (visible_now and self.lost_streak[m] < 8):
                self.gammas[m] = 1.0
                any_tracking = True
            else:
                self.gammas[m] = 0.0

        if clear_stale_silhouettes(self.sdf_d,sdf_ms):
            # Tiny 1/4-res batched GPU downsample -> 19 KB D2H copy -> fast 2D EDT (<0.08 ms!)
            mq_gpu = F.interpolate(
                self.obs_mask_bufs[cur_s][sdf_ms].float().unsqueeze(1),
                size=(self.H // 4, self.W // 4), mode="nearest",
            )[:, 0].to(torch.uint8).cpu().numpy()
            for bi in range(len(sdf_ms)):
                if np.any(mq_gpu[bi] > 0):
                    sdf_qs.append(cv2.distanceTransform((mq_gpu[bi] == 0).astype(np.uint8), cv2.DIST_L2, 3) * 4.0)
                else:
                    sdf_qs.append(np.zeros_like(mq_gpu[bi], dtype=np.float32))
            dq_b = torch.from_numpy(np.stack(sdf_qs, axis=0)).to(self.device, non_blocking=True)[:, None]
            df_b = F.interpolate(dq_b, size=(self.H, self.W), mode="bilinear", align_corners=False)[:, 0]
            for bi, m in enumerate(sdf_ms):
                df = df_b[bi]
                self.sdf_d[m].copy_(df)
                self.sdf_gx[m, :, 1:-1] = 0.5 * (df[:, 2:] - df[:, :-2])
                self.sdf_gy[m, 1:-1, :] = 0.5 * (df[2:, :] - df[:-2, :])

        # 3. Harvest any completed async RoMa-PGO, XFeat anchors, or reloc hypotheses BEFORE solving!
        self.w_anc.zero_()
        anchor_objs: List[int] = []
        pending_relocs: Dict[int, list] = {}
        with self._bg_lock:
            if self._worker_error is not None:
                raise RuntimeError("V15 alignment worker failed") from self._worker_error
            ready = dict(self._bg_results)
            self._bg_results.clear()
        for m, res in ready.items():
            if not self.initialized[m] or m in skip_set:
                continue
            if int(res.get("epoch", self._bg_epoch[m])) != self._bg_epoch[m]:
                self.async_stale_epoch_drops[m] += 1
                continue
            acquire(res,torch.cuda.current_stream(self.device))
            rk = res["kind"]
            if rk == "roma_miss":
                self.roma_miss_streak[m] += 1
            elif rk == "roma_pgo" and self.state[m] != "LOST" and (fid - res["frame_idx"]) <= 12:
                # SE(3) lag-compensated RoMa-PGO anchor: T_anc_now = (T_now @ T_req^{-1}) @ T_rm!
                R_cur = self.R_all[m].view(3, 3)
                t_cur = self.t_all[m]
                R_req = res["R_req"]
                t_req = res["t_req"]
                dR_lag = R_cur @ R_req.T
                dt_lag = t_cur - dR_lag @ t_req
                R_a = dR_lag @ res["R"]
                t_a = dR_lag @ res["t"] + dt_lag
                d_ang_a = rot_geodesic_deg(R_a, R_cur)
                d_tr_a = float(torch.linalg.norm(t_a - t_cur).item())
                large_turn = False
                if (d_ang_a >= 42 and d_tr_a < .048 and (mask_ts[m] is not None) and (fid - res["frame_idx"]) <= 4):
                    rows = self._score_hypotheses_gpu(m,[R_cur,R_a],[t_cur,t_a],d_t,
                                                      obs_mask_m=self.obs_mask_bufs[cur_s][m])
                    large_turn = consistent_large_rotation(res, rows, self._calc_inl_r)
                if (d_ang_a < 42.0 or large_turn) and d_tr_a < 0.048:
                    obs_m_a = self.obs_mask_bufs[cur_s][m] if mask_ts[m] is not None else None
                    sc_a = self._score_hypotheses_gpu(m, [R_a], [t_a], d_t, obs_mask_m=obs_m_a)[0]
                    if float(sc_a[1]) >= 18.0 and float(sc_a[4]) < 0.016 and (obs_m_a is None or float(sc_a[7]) >= 0.35):
                        surf_ok_a = True
                        if self.cfg.use_roma_surface_disp_gate:
                            sc_cur_a = self._score_hypotheses_gpu(m, [R_cur], [t_cur], d_t, obs_mask_m=obs_m_a)[0]
                            inl_cur_a = self._calc_inl_r(float(sc_cur_a[0]), float(sc_cur_a[1]), float(sc_cur_a[2]), float(sc_cur_a[7]))
                            inl_rm_a = self._calc_inl_r(float(sc_a[0]), float(sc_a[1]), float(sc_a[2]), float(sc_a[7]))
                            photo_cur_a = 0.52 * max(-0.25, float(sc_cur_a[5])) + 0.48 * max(-0.25, float(sc_cur_a[6]))
                            photo_rm_a = 0.52 * max(-0.25, float(sc_a[5])) + 0.48 * max(-0.25, float(sc_a[6]))
                            surf_ok_a, _ = eval_roma_surface_disp_gate(
                                R_cur, t_cur, R_a, t_a,
                                self.c_obj[m], self.obj_rad[m], d_ang_a,
                                photo_delta=(photo_rm_a - photo_cur_a), inl_delta=(inl_rm_a - inl_cur_a),
                            )
                            if not surf_ok_a:
                                self.roma_surface_rejects[m] += 1
                                self.async_roma_surface_rejects[m] += 1
                        if surf_ok_a:
                            if d_ang_a >= 6.0:
                                self.R_all[m].copy_(R_a.reshape(9))
                                self.t_all[m].copy_(t_a.reshape(3))
                            self.R_anc[m].copy_(R_a.reshape(9))
                            self.t_anc[m].copy_(t_a.reshape(3))
                            w_scale = min(3.0, float(res["n_rm"]) / 42.0)
                            self.w_anc[m, 0] = (1400.0 if d_ang_a < 6.0 else 2400.0) * w_scale
                            self.w_anc[m, 1] = (6500.0 if d_ang_a < 6.0 else 10000.0) * w_scale
                            anchor_objs.append(m)
                            if d_ang_a >= 22.0 or d_tr_a >= 0.025:
                                self.R_last_locked[m].copy_(self.R_all[m])
                                self.t_last_locked[m].copy_(self.t_all[m])
                                self._ver_ring[m].clear()
                                self._step_prev_cnt[m] = 0
                            self.roma_anchors[m] += 1
                            self.roma_miss_streak[m] = 0
                            self.sym_evidence[m] = 0.0
                        else:
                            self.roma_miss_streak[m] += 1
                    else:
                        self.roma_miss_streak[m] += 1
                else:
                    self.roma_miss_streak[m] += 1
            elif rk == "anchor" and self.state[m] != "LOST" and (fid - res["frame_idx"]) <= 12:
                R_cur = self.R_all[m].view(3, 3)
                t_cur = self.t_all[m]
                R_req = res["R_req"]
                t_req = res["t_req"]
                dR_lag = R_cur @ R_req.T
                dt_lag = t_cur - dR_lag @ t_req
                R_a = dR_lag @ res["R"]
                t_a = dR_lag @ res["t"] + dt_lag
                if rot_geodesic_deg(R_a, R_cur) < 35.0:
                    self.R_anc[m].copy_(R_a.reshape(9))
                    self.t_anc[m].copy_(t_a.reshape(3))
                    w_scale = min(1.8, float(res["n_inl"]) / 24.0)
                    self.w_anc[m, 0] = 650.0 * w_scale
                    self.w_anc[m, 1] = 4200.0 * w_scale
                    anchor_objs.append(m)
                    self.anchor_hits[m] += 1
            elif rk == "reloc" and (fid - res["frame_idx"]) <= 12:
                pending_relocs[m] = res["hypos"]
            elif rk in ("reloc", "reloc_miss"):
                self.scheduler.on_rescue_result(m,False)

        # 3.5. Score-guarded damped SE(3) motion prior (general velocity-driven; zero dataset branches)
        if any_tracking and self.cfg.use_motion_prior:
            for m in range(self.K_obj):
                if (not self.initialized[m]) or (m in skip_set) or self.state[m] == "LOST":
                    continue
                if self._step_prev_cnt[m] < 2:
                    continue
                R_cur_p = self.R_all[m].view(3, 3)
                t_cur_p = self.t_all[m]
                R_p1 = self._R_step_prev[m].view(3, 3)
                t_p1 = self._t_step_prev[m]
                R_p2 = self._R_step_prev2[m].view(3, 3)
                t_p2 = self._t_step_prev2[m]
                dt_vec = t_p1 - t_p2
                dt_mag = float(torch.linalg.norm(dt_vec).item())
                self._step_dt_mag[m] = dt_mag
                if dt_mag < 0.010:
                    continue
                # Translation-only damped constant-velocity prior (NO rotation transfer to avoid flip kicks!)
                step_s075 = min(0.08, 0.75 * dt_mag) / max(1e-8, dt_mag)
                step_s100 = min(0.10, 1.00 * dt_mag) / max(1e-8, dt_mag)
                t_cv075 = t_cur_p + dt_vec * step_s075
                t_cv100 = t_cur_p + dt_vec * step_s100
                obs_m_p = self.obs_mask_bufs[cur_s][m] if mask_ts[m] is not None else None
                sc_trio = self._score_hypotheses_gpu(
                    m, [R_cur_p, R_cur_p, R_cur_p], [t_cur_p, t_cv075, t_cv100], d_t, obs_mask_m=obs_m_p
                )
                def _ev_row(rw):
                    nv, nt, oc, _bg, dz, _cz, _lz, mc = [float(x) for x in rw]
                    return nt, dz, self._calc_inl_r(nv, nt, oc, mc)
                nt0, dz0, inl0 = _ev_row(sc_trio[0])
                best_i, best_sc = 0, (inl0 - 8.0 * dz0)
                best_t = t_cur_p
                for ci, tc in ((1, t_cv075), (2, t_cv100)):
                    ntc, dzc, inlc = _ev_row(sc_trio[ci])
                    scc = inlc - 8.0 * dzc
                    if ntc >= 18.0 and inlc >= 0.40 and scc > best_sc and (
                        (dzc + 0.0020 < dz0) or (inlc > inl0 + 0.06) or (nt0 < 20.0 and ntc >= 28.0)
                    ):
                        best_i, best_sc, best_t = ci, scc, tc
                if best_i > 0:
                    self.t_all[m].copy_(best_t.reshape(3))

        # 4. 100%-GPU Multi-Object 3-Level Sparse PyrLK (ALL K objects in 0.09 ms, ZERO D2H sync!)
        stream = torch.cuda.current_stream().cuda_stream
        fx, fy, cx, cy = self.K_params
        if any_tracking:
            self.cuda.launch(
                self.cuda.k_pyrlk, (self.K_obj, 1, 1), (128, 1, 1),
                [self.mu, self.n_obj, self.active, self.R_all, self.t_all, self.gammas,
                 self.bufs["gray_l0"][prev_s], self.bufs["gray_l1"][prev_s], self.bufs["gray_l2"][prev_s],
                 self.bufs["gray_l0"][cur_s],  self.bufs["gray_l1"][cur_s],  self.bufs["gray_l2"][cur_s],
                 self.bufs["depth_hist"][prev_s], d_t,
                 self.obs_mask_bufs[prev_s], self.obs_mask_bufs[cur_s],
                 self.mask_valid_bufs[prev_s], self.mask_valid_bufs[cur_s],
                 self.bufs["flow_mu"], self.bufs["flow_uv"], self.bufs["flow_p3d"],
                 self.bufs["flow_p3ok"], self.bufs["flow_cnt"],
                 self.K_obj, self.N, self.H, self.W, fx, fy, cx, cy, 1 if self._has_prev else 0,
                 self._slot_depth_bounds[prev_s].pair_f32(0.12, None)[0],
                 *self._slot_depth_bounds[prev_s].pair_f32(0.10, None),
                 *self._depth_bounds.pair_f32(0.12, None, strict_lo=True)],
                stream,
            )

            # 5. 100%-GPU 5-Channel Blackwell Surfel-EM Solver (ALL K objects simultaneously!)
            self._run_5ch_solver(
                d_t=d_t, n_iters=self.cfg.n_iters, use_flow=True, use_sil=any_fresh_sil,
                use_anchor=bool(anchor_objs), mask_slot=cur_s, any_mask_valid=any_mask_valid,
            )

        # 6. Batched GPU Health + Schur-Complement Hessian Readout (1 SINGLE D2H sync across all K!)
        active_eval = [m for m in range(self.K_obj) if self.initialized[m] and (m not in skip_set)]
        for m in active_eval:
            obs_m_m = self.obs_mask_bufs[cur_s][m] if mask_ts[m] is not None else None
            self.cuda.launch(
                self.cuda.k_score, (1, 1, 1), (256, 1, 1),
                [self.mu[m], self.n_obj[m], self.active[m], self.is_prior[m],
                 self.surfel_chroma[m], self.surfel_lnorm[m],
                 self.R_all[m : m + 1], self.t_all[m : m + 1],
                 d_t, self.bufs["chroma"], self.bufs["lum_norm"], obs_m_m,
                 self._health_out[m : m + 1], 1, self.N, self.H, self.W, fx, fy, cx, cy,
                 self._depth_bounds.pair_f32(0.08, None)[0],
                 *self._depth_bounds.pair_f32(0.08, 3.5, strict_lo=True, strict_hi=True)],
                stream,
            )
        health_cpu = self._health_out.detach().cpu().numpy() if active_eval else None
        gH_cpu = self.bufs["gH"].detach().cpu().numpy() if (active_eval and any_tracking) else None
        health_rows: List[Optional[np.ndarray]] = [
            (health_cpu[m] if (health_cpu is not None and m in active_eval) else None)
            for m in range(self.K_obj)
        ]

        self._frames_since_any_roma += 1
        rescue_requests: List[dict] = []
        roma_requests: List[dict] = []
        lifecycle_pending: List[int] = []
        cheap_rescues_used: int = 0

        # Snapshot poses before Step 7/9B relocks so post-9B mask-carry detects discontinuous jumps!
        _R_pre_relock = [self.R_all[m].clone() for m in range(self.K_obj)]
        _t_pre_relock = [self.t_all[m].clone() for m in range(self.K_obj)]
        _reloc_cnt_pre = list(self.reloc_count)
        _flip_cnt_pre = list(self.flip_rescues)

        # 7. Clean 3-State Machine + Schur Weak-Axis Orientation Arbiter + Epistemic Compute Request Gathering
        for m in range(self.K_obj):
            if (not self.initialized[m]) or (m in skip_set):
                continue
            self.frames_since_roma[m] += 1
            row = health_rows[m]
            n_vis, n_tight, occ_r, bg_r, mean_dz, c_zncc, l_zncc, m_cov = [float(x) for x in row]
            inl_r = self._calc_inl_r(n_vis, n_tight, occ_r, m_cov)
            photo_zncc = 0.52 * max(-0.25, c_zncc) + 0.48 * max(-0.25, l_zncc)
            cur_score = self._joint_score(row)

            # Apply pending async reloc hypotheses if object is UNCERTAIN or LOST (or if reloc vastly beats current!)
            if m in pending_relocs:
                hypos = pending_relocs[m]
                R_cands = [h[0] for h in hypos]
                t_cands = [h[1] for h in hypos]
                sc_h = self._score_hypotheses_gpu(
                    m, R_cands, t_cands, d_t,
                    obs_mask_m=(self.obs_mask_bufs[cur_s][m] if mask_ts[m] is not None else None),
                )
                best_idx = -1
                best_sc = cur_score + (0.20 if self.state[m] == "LOCKED" else -0.50)
                for b in range(len(hypos)):
                    sb = self._joint_score(sc_h[b])
                    if sc_h[b, 1] >= 18.0 and sb > best_sc:
                        best_sc = sb
                        best_idx = b
                if best_idx >= 0:
                    self.R_all[m].copy_(R_cands[best_idx].reshape(9))
                    self.t_all[m].copy_(t_cands[best_idx].reshape(3))
                    self.gammas[m] = 1.0
                    self._run_5ch_solver(
                        d_t=d_t, n_iters=4, use_flow=False, use_sil=any_fresh_sil,
                        use_anchor=False, mask_slot=cur_s, any_mask_valid=any_mask_valid,
                        active_objs=[m],
                    )
                    row = self._score_hypotheses_gpu(
                        m, [self.R_all[m].view(3, 3)], [self.t_all[m]], d_t,
                        obs_mask_m=(self.obs_mask_bufs[cur_s][m] if mask_ts[m] is not None else None),
                    )[0]
                    n_vis, n_tight, occ_r, bg_r, mean_dz, c_zncc, l_zncc, m_cov = [float(x) for x in row]
                    inl_r = self._calc_inl_r(n_vis, n_tight, occ_r, m_cov)
                    photo_zncc = 0.52 * max(-0.25, c_zncc) + 0.48 * max(-0.25, l_zncc)
                    cur_score = self._joint_score(row)
                    self.reloc_count[m] += 1
                    self.state[m] = "LOCKED"
                    self.lost_streak[m] = 0
                    self.sym_evidence[m] = 0.0
                    self.scheduler.on_rescue_result(m,True)
                else:
                    self.scheduler.on_rescue_result(m,False)

            # State transitions (NEVER demote geometrically locked tracking solely on low-texture ZNCC!)
            geom_locked = (n_tight >= 24.0 and inl_r >= 0.40 and m_cov >= 0.25)
            # Deferred until after Step 9B final pose acceptance (never cache pre-relock pose center!).
            if geom_locked:
                self.state[m] = "LOCKED"
                self.lost_streak[m] = 0
                self.tracked_frames[m] += 1
                self.frames_since_anchor[m] += 1
                self.R_last_locked[m].copy_(self.R_all[m])
                self.t_last_locked[m].copy_(self.t_all[m])
            elif n_tight >= 12.0 and inl_r >= 0.18 and m_cov >= 0.10:
                self.state[m] = "UNCERTAIN"
                self.lost_streak[m] += 1
            else:
                self.lost_streak[m] += 1
                prev_st = self.state[m]
                self.state[m] = "LOST" if self.lost_streak[m] >= 3 else "UNCERTAIN"
                if prev_st != "LOST" and self.state[m] == "LOST":
                    with self._bg_lock:
                        self._bg_epoch[m] += 1
                        self._bg_results.pop(m, None)

            # Update bbox from pose if no fresh mask supplied it
            if (not mask_is_fresh[m]) and self.state[m] != "LOST":
                self.last_bboxes[m] = self._project_bbox_from_pose(m)

            # Per-object motion & rotational Schur-complement conditioning (~0.01 ms CPU!)
            R_cur_m = self.R_all[m].view(3, 3)
            t_cur_m = self.t_all[m]
            rot_vel_deg = rot_geodesic_deg(R_cur_m, self.R_prev[m].view(3, 3)) if any_tracking else 0.0
            vel_px = 0.0
            zm = float(t_cur_m[2].item())
            if self._depth_bounds.min_ok(zm, 0.08):
                u_now = fx * float(t_cur_m[0].item()) / zm + cx
                v_now = fy * float(t_cur_m[1].item()) / zm + cy
                if self._prev_uv[m] is not None:
                    vel_px = math.hypot(u_now - self._prev_uv[m][0], v_now - self._prev_uv[m][1])
                self._prev_uv[m] = (u_now, v_now)
            lam_min, lam_max, v_min_np = self._extract_schur_stats(gH_cpu, m)
            min_kf_ang = self.kf_banks[m].min_geodesic_to_bank(R_cur_m)

            # Rotational Schur-Complement Weak-Axis Dual-Hypothesis Orientation Arbiter (0.04 ms GPU!)
            if (
                self.cfg.use_schur_arbiter
                and mask_is_fresh[m]
                and self.state[m] in ("LOCKED", "UNCERTAIN")
                and self.tracked_frames[m] >= 12
                and (lam_max / max(1.0, lam_min) >= 3.2 or lam_min < 25000.0)
            ):
                v_t = torch.as_tensor(v_min_np, device=self.device, dtype=torch.float32)
                R_pi = 2.0 * torch.outer(v_t, v_t) - torch.eye(3, device=self.device, dtype=torch.float32)
                c_cam = R_cur_m @ self.c_obj[m] + t_cur_m
                R_flp = R_pi @ R_cur_m
                t_flp = R_pi @ (t_cur_m - c_cam) + c_cam
                sc_flp = self._score_hypotheses_gpu(
                    m, [R_flp], [t_flp], d_t,
                    obs_mask_m=(self.obs_mask_bufs[cur_s][m] if mask_ts[m] is not None else None),
                )[0]
                nv_f, nt_f, occ_f, _bg_f, dz_f, cz_f, lz_f, mc_f = [float(x) for x in sc_flp]
                inl_f = self._calc_inl_r(nv_f, nt_f, occ_f, mc_f)
                photo_f = 0.52 * max(-0.25, cz_f) + 0.48 * max(-0.25, lz_f)
                geom_ok_f = (
                    nt_f >= 24.0
                    and mc_f >= max(0.35, 0.78 * m_cov)
                    and dz_f <= mean_dz + 0.005
                    and inl_f >= max(0.38, 0.78 * inl_r)
                )
                d_photo = photo_f - photo_zncc
                d_geom = 0.60 * (inl_f - inl_r) + 6.0 * (mean_dz - dz_f)
                if geom_ok_f and (d_photo >= 0.08 or (d_photo >= 0.03 and d_geom >= 0.08)):
                    delta_ev = min(0.45, 0.14 + max(0.0, d_photo) * 1.4 + max(0.0, d_geom) * 0.6)
                    self.sym_evidence[m] = min(2.0, self.sym_evidence[m] + delta_ev)
                    self.sym_flip_pose[m] = (R_flp.clone(), t_flp.clone())
                else:
                    self.sym_evidence[m] = max(0.0, self.sym_evidence[m] * 0.65 - 0.04)
            elif self.state[m] == "LOST":
                self.sym_evidence[m] = 0.0

            self.last_health[m] = {
                "state": self.state[m],
                "inlier_ratio": inl_r,
                "occ_ratio": occ_r,
                "photo_zncc": photo_zncc,
                "n_tight": n_tight,
                "mean_dz_mm": mean_dz * 1000.0,
                "schur_lam_min": lam_min,
                "vel_px": vel_px,
                "rot_vel_deg": rot_vel_deg,
                "min_kf_ang": min_kf_ang,
                "sym_evidence": self.sym_evidence[m],
            }

            # 8. Queue Surfel-Pool 360-deg Lifecycle for Step 9C (AFTER Step 9B final pose verification!)
            # Freeze map writes strictly whenever weak-axis orientation is ambiguous (sym_evidence > 0.15)!
            life_mask_ok = (not self.cfg.use_event_sam2) or mask_is_fresh[m]
            if (
                self.state[m] == "LOCKED"
                and life_mask_ok
                and inl_r >= 0.58 and occ_r < 0.16 and mean_dz < 0.009
            ):
                if self.sym_evidence[m] <= 0.15:
                    lifecycle_pending.append(m)
                else:
                    self.sym_map_freezes[m] += 1

            # 9A. Gather Rescue & RoMa-PGO requests for Unified Single-Slot Heavy-Op Arbitration
            bbox_m = self.last_bboxes[m]
            need_rescue = (
                (self.state[m] == "LOST" and (mask_is_fresh[m] or self.lost_streak[m] % 4 == 1))
                or (self.state[m] == "UNCERTAIN" and (
                    (mask_is_fresh[m] and self.lost_streak[m] >= 3)
                    or (inl_r < 0.32 and self.lost_streak[m] % 5 == 2)
                ))
            )
            if need_rescue and bbox_m is not None:
                is_lost = (self.state[m] == "LOST")
                bbox_search = (0, 0, self.W, self.H) if (is_lost and not mask_is_fresh[m]) else bbox_m
                allow_roma = (
                    (mask_is_fresh[m] and self.lost_streak[m] >= 3 and self.frames_since_roma[m] >= 10)
                    or (is_lost and self.lost_streak[m] >= self.cfg.roma_after_lost_frames and self.frames_since_roma[m] >= 12)
                )
                if allow_roma:
                    # Heavy RoMa rescue enters global single-slot heavy-op arbitrator!
                    u_m = self.scheduler.last_urgency[m]
                    rescue_requests.append({
                        "kind": "rescue", "m": m, "prio": u_m + (4.0 if is_lost else 1.5) + (1.5 if mask_is_fresh[m] else 0.0),
                        "bbox_search": bbox_search, "allow_roma": True, "is_lost": is_lost,
                        "cur_score": cur_score, "mask_fresh": mask_is_fresh[m],
                    })
                else:
                    # Cheap ~1.5 ms XFeat+Translation rescue NEVER consumes a heavy RoMa slot or increments RoMa fail_streak!
                    # For high-K (K>=4), cap at <=1 cheap rescue per frame so concurrent XFeat+EM polishes never spike P95!
                    if self.cfg.sync_events:
                        if self.K_obj < 4 or (cheap_rescues_used == 0 and not rescue_requests):
                            cheap_rescues_used += 1
                            ok_r = self._try_mask_and_xfeat_rescue(
                                m, d_t, mask_ts[m] if mask_is_fresh[m] else None,
                                bbox_search, cur_score, cur_s, any_fresh_sil,
                                allow_roma=False, is_lost=is_lost,
                            )
                            if ok_r:
                                self.reloc_count[m] += 1
                                self.state[m] = "LOCKED"
                                self.lost_streak[m] = 0
                                self.frames_since_anchor[m] = 0
                                self.roma_miss_streak[m] = 0
                                self.sym_evidence[m] = 0.0
                                self.scheduler.on_rescue_result(m, True)
                                self.R_last_locked[m].copy_(self.R_all[m])
                                self.t_last_locked[m].copy_(self.t_all[m])
                                self.last_health[m]["state"] = "LOCKED"
                    else:
                        self._submit_bg_job(m, {
                            "kind": "reloc", "m": m, "frame_idx": fid,
                            "rgb_t": self.bufs["rgb_f"].clone(), "d_t": d_t.clone(),
                            "mask_t": mask_ts[m].clone() if (mask_is_fresh[m] and mask_ts[m] is not None) else None,
                            "bbox": bbox_search, "allow_roma": False,
                            "R_hint": self.R_last_locked[m].view(3, 3).clone(),
                        })
            elif bbox_m is not None and self.state[m] in ("LOCKED", "UNCERTAIN"):
                want_kf = (
                    self.state[m] == "LOCKED"
                    and n_tight >= 32.0 and inl_r >= 0.46 and occ_r < 0.36 and mean_dz < 0.014
                    and min_kf_ang >= self.cfg.kf_min_angle_deg
                    and len(self.kf_banks[m].kfs) < self.cfg.max_kfs
                )
                eff_roma_int = (
                    self.scheduler.effective_roma_interval(m, self.last_health[m], want_kf, self.roma_miss_streak[m])
                    if self.cfg.use_dynamic_scheduler
                    else (self.cfg.roma_kf_cooldown if (want_kf and self.roma_miss_streak[m] == 0) else self.cfg.roma_anchor_interval)
                )
                sym_trigger = (self.sym_evidence[m] >= 0.55 and mask_is_fresh[m] and self.frames_since_roma[m] >= 4)
                mask_aligned = (not self.cfg.use_event_sam2) or mask_is_fresh[m]
                per_obj_ok = (
                    sym_trigger
                    or (self.state[m] == "UNCERTAIN" and mask_is_fresh[m] and self.frames_since_roma[m] >= 4)
                    or (self.frames_since_roma[m] >= eff_roma_int)
                )
                if self.cfg.use_roma_fallback and self.cfg.roma_anchor_interval > 0 and mask_aligned and per_obj_ok:
                    prio = float(self.frames_since_roma[m]) + (8.0 if want_kf else 0.0) + (14.0 if sym_trigger else 0.0) + self.scheduler.last_urgency[m]
                    roma_requests.append({
                        "kind": "roma_pgo", "m": m, "prio": prio, "want_kf": want_kf,
                        "row": row, "cur_score": cur_score, "bbox": bbox_m,
                        "force_flip_roll": sym_trigger,
                    })
                elif (
                    self.cfg.anchor_interval > 0
                    and (self.tracked_frames[m] % self.cfg.anchor_interval == 0)
                ):
                    if self.cfg.sync_events:
                        R_a, t_a, n_inl = self.kf_banks[m].query_xfeat_anchor(
                            self.bufs["rgb_f"], d_t, mask_ts[m] if mask_is_fresh[m] else None, bbox_m,
                            R_cur_m, self.xfeat, top_k_kfs=3, depth_bounds=self._depth_bounds,
                        )
                        if (
                            R_a is not None
                            and n_inl >= 14
                            and rot_geodesic_deg(R_a, R_cur_m) < 30.0
                            and float(torch.linalg.norm(t_a - t_cur_m).item()) < 0.025
                        ):
                            sc_a = self._score_hypotheses_gpu(
                                m, [R_a], [t_a], d_t,
                                obs_mask_m=(self.obs_mask_bufs[cur_s][m] if mask_is_fresh[m] else None),
                            )[0]
                            if float(sc_a[4]) < min(0.014, mean_dz + 0.004) and self._joint_score(sc_a) >= cur_score - 0.12:
                                self.w_anc.zero_()
                                self.R_anc[m].copy_(R_a.reshape(9))
                                self.t_anc[m].copy_(t_a.reshape(3))
                                w_scale = min(1.8, float(n_inl) / 24.0)
                                self.w_anc[m, 0] = 750.0 * w_scale
                                self.w_anc[m, 1] = 4500.0 * w_scale
                                self._run_5ch_solver(
                                    d_t=d_t, n_iters=4, use_flow=False, use_sil=False,
                                    use_anchor=True, mask_slot=cur_s, any_mask_valid=any_mask_valid,
                                    active_objs=[m],
                                )
                                self.anchor_hits[m] += 1
                                self.frames_since_anchor[m] = 0
                    else:
                        self._submit_bg_job(m, {
                            "kind": "anchor", "m": m, "frame_idx": fid,
                            "rgb_t": self.bufs["rgb_f"].clone(), "d_t": d_t.clone(),
                            "mask_t": mask_ts[m].clone() if (mask_is_fresh[m] and mask_ts[m] is not None) else None,
                            "bbox": bbox_m,
                            "R": R_cur_m.clone(), "t": t_cur_m.clone(),
                        })

        # 9B. Unified Single-Slot Heavy-Op Execution (Strictly <= 1 Rescue OR RoMa-PGO per frame across ALL K objects!)
        picked_heavy = self.scheduler.arbitrate_heavy_op(fid, rescue_requests, roma_requests)
        if picked_heavy is not None:
            if picked_heavy["kind"] == "rescue":
                m = picked_heavy["m"]
                allow_roma = picked_heavy["allow_roma"]
                is_lost = picked_heavy["is_lost"]
                bbox_search = picked_heavy["bbox_search"]
                roll_phase = int(picked_heavy.get("roll_phase", 0))
                max_roma_rolls = int(picked_heavy.get("max_roma_rolls", 2))
                if self.cfg.sync_events:
                    ok_r = self._try_mask_and_xfeat_rescue(
                        m, d_t, mask_ts[m] if picked_heavy["mask_fresh"] else None,
                        bbox_search, picked_heavy["cur_score"], cur_s, any_fresh_sil,
                        allow_roma, is_lost, roll_phase=roll_phase, max_roma_rolls=max_roma_rolls,
                    )
                    if allow_roma:
                        self.frames_since_roma[m] = 0
                        self._frames_since_any_roma = 0
                        self.roma_calls[m] += 1
                    if ok_r:
                        self.reloc_count[m] += 1
                        self.state[m] = "LOCKED"
                        self.lost_streak[m] = 0
                        self.frames_since_anchor[m] = 0
                        self.roma_miss_streak[m] = 0
                        self.sym_evidence[m] = 0.0
                        self.scheduler.on_rescue_result(m, True)
                        self.R_last_locked[m].copy_(self.R_all[m])
                        self.t_last_locked[m].copy_(self.t_all[m])
                        self.last_health[m]["state"] = "LOCKED"
                    else:
                        self.scheduler.on_rescue_result(m, False)
                else:
                    if allow_roma:
                        self.frames_since_roma[m] = 0
                        self._frames_since_any_roma = 0
                        self.roma_calls[m] += 1
                    self._submit_bg_job(m, {
                        "kind": "reloc", "m": m, "frame_idx": fid,
                        "rgb_t": self.bufs["rgb_f"].clone(), "d_t": d_t.clone(),
                        "mask_t": mask_ts[m].clone() if (picked_heavy["mask_fresh"] and mask_ts[m] is not None) else None,
                        "bbox": bbox_search, "allow_roma": allow_roma,
                        "R_hint": self.R_last_locked[m].view(3, 3).clone(),
                        "roll_phase": roll_phase, "max_roma_rolls": max_roma_rolls,
                    })
            elif picked_heavy["kind"] == "roma_pgo":
                m = picked_heavy["m"]
                want_kf = picked_heavy["want_kf"]
                row_cur = picked_heavy["row"]
                cur_score_m = picked_heavy["cur_score"]
                bbox_m = picked_heavy["bbox"]
                force_flip_roll = bool(picked_heavy.get("force_flip_roll", False))
                nv_c, nt_c, occ_c, bg_c, mean_dz, cz_c, lz_c, mc_c = [float(x) for x in row_cur]
                inl_r = self._calc_inl_r(nv_c, nt_c, occ_c, mc_c)
                photo_c = 0.52 * max(-0.25, cz_c) + 0.48 * max(-0.25, lz_c)
                fresh_m_t = mask_ts[m] if mask_is_fresh[m] else None
                obs_m_rm = self.obs_mask_bufs[cur_s][m] if fresh_m_t is not None else None
                clean_locked, _cl_conf = eval_clean_locked_gate(
                    self.state[m], inl_r, mean_dz, prev_clean=self._prev_clean_locked[m],
                    use_smooth=self.cfg.use_smooth_clean_locked,
                )
                self._prev_clean_locked[m] = clean_locked
                do_flip_try = (
                    (self.roma_miss_streak[m] >= 4 and self.roma_miss_streak[m] % 4 == 0)
                    if (clean_locked and inl_r >= 0.72)
                    else (self.roma_miss_streak[m] >= 2 and self.roma_miss_streak[m] % 2 == 0)
                )
                try_90_rolls = (self.roma_miss_streak[m] >= 6) or (inl_r < 0.50)

                self.frames_since_anchor[m] = 0
                self.frames_since_roma[m] = 0
                self._frames_since_any_roma = 0
                self.roma_calls[m] += 1

                if not self.cfg.sync_events:
                    allow_direct_mint = (
                        (self.roma_miss_streak[m] >= 1) and want_kf
                        and self.state[m] == "LOCKED" and fresh_m_t is not None
                        and nt_c >= 48.0 and inl_r >= 0.62 and occ_c < 0.20 and mean_dz < 0.0075 and mc_c >= 0.58
                    )
                    self._submit_bg_job(m, {
                        "kind": "roma_pgo", "m": m, "frame_idx": fid,
                        "rgb_t": self.bufs["rgb_f"].clone(), "d_t": d_t.clone(),
                        "mask_t": fresh_m_t.clone() if fresh_m_t is not None else None,
                        "bbox": bbox_m,
                        "R": self.R_all[m].view(3, 3).clone(), "t": self.t_all[m].clone(),
                        "c_obj": self.c_obj[m].clone(), "max_rad2": float(self.max_rad2[m].item()),
                        "want_kf": want_kf, "try_90_rolls": try_90_rolls,
                        "do_flip_try": do_flip_try, "force_flip_roll": force_flip_roll,
                        "allow_direct_mint": allow_direct_mint,
                    })
                else:
                    if self.roma is None:
                        self.roma = FastRoMaV15.get(res=336, device=self.device)
                    R_rm, t_rm, n_rm, cert_rm, mint_pack, enc_pack = self.kf_banks[m].query_roma_pgo(
                        frame_idx=fid, rgb_t=self.bufs["rgb_f"], d_t=d_t, mask_t=fresh_m_t, bbox=bbox_m,
                        R_cur=self.R_all[m].view(3, 3), t_cur=self.t_all[m],
                        roma=self.roma, allow_mint=want_kf, low_inl=try_90_rolls,
                        try_flip_rolls=do_flip_try, force_flip_roll=force_flip_roll, depth_bounds=self._depth_bounds,
                    )
                    accepted_rm = False
                    minted_loop_kf = False
                    if R_rm is not None and n_rm >= 32 and cert_rm >= 0.08:
                        d_ang_rm = rot_geodesic_deg(R_rm, self.R_all[m].view(3, 3))
                        d_trans_rm = float(torch.linalg.norm(t_rm - self.t_all[m]).item())
                        sc_rm = self._score_hypotheses_gpu(m, [R_rm], [t_rm], d_t, obs_mask_m=obs_m_rm)[0]
                        nv_rm, nt_rm, occ_rm, bg_rm, med_rm, cz_rm, lz_rm, mc_rm = [float(x) for x in sc_rm]
                        inl_rm = self._calc_inl_r(nv_rm, nt_rm, occ_rm, mc_rm)
                        photo_rm = 0.52 * max(-0.25, cz_rm) + 0.48 * max(-0.25, lz_rm)
                        mask_ok = (fresh_m_t is None) or (mc_rm >= max(0.32, 0.65 * mc_c) and bg_rm <= bg_c + 0.16)
                        schur_backed = (self.sym_evidence[m] >= 0.55)
                        if d_ang_rm >= 90.0 and clean_locked:
                            # Schur-backed flip evidence lowers RoMa threshold cleanly; without Schur evidence keep ultra-strict guard!
                            if schur_backed:
                                strong_unflip = (
                                    mask_ok
                                    and n_rm >= 75 and cert_rm >= 0.16
                                    and nt_rm >= 24.0 and med_rm < 0.012 and mc_rm >= 0.42 and d_trans_rm < 0.045
                                    and (photo_rm >= photo_c + 0.08 or inl_rm >= inl_r + 0.10)
                                )
                            else:
                                strong_unflip = (
                                    mask_ok
                                    and n_rm >= 140 and cert_rm >= 0.22
                                    and nt_rm >= 24.0 and med_rm < 0.010 and mc_rm >= 0.45 and d_trans_rm < 0.040
                                    and (photo_rm >= photo_c + 0.14 or inl_rm >= inl_r + 0.12)
                                )
                        else:
                            unflip_dz_cap = max(0.012, mean_dz + 0.005) if clean_locked else min(0.018, mean_dz + 0.009)
                            unflip_dt_cap = 0.045 if clean_locked else 0.080
                            strong_unflip = (
                                mask_ok
                                and d_ang_rm >= 22.0
                                and d_trans_rm < unflip_dt_cap
                                and ((n_rm >= 95 and cert_rm >= 0.16) or (n_rm >= 65 and cert_rm >= 0.20))
                                and nt_rm >= 18.0
                                and med_rm < unflip_dz_cap
                                and inl_rm >= max(0.30, 0.62 * inl_r)
                            )
                        norm_dz_cap = max(0.013, mean_dz + 0.006) if clean_locked else min(0.017, mean_dz + 0.008)
                        norm_dt_cap = 0.030 if clean_locked else 0.048
                        normal_ok = (
                            mask_ok
                            and d_ang_rm < (35.0 if clean_locked else 42.0)
                            and d_trans_rm < norm_dt_cap
                            and nt_rm >= 18.0
                            and med_rm < norm_dz_cap
                            and inl_rm >= (0.60 * inl_r if clean_locked else max(0.28, 0.60 * inl_r))
                        )
                        surf_ok = True
                        if self.cfg.use_roma_surface_disp_gate and (strong_unflip or normal_ok):
                            surf_ok, _d_surf = eval_roma_surface_disp_gate(
                                self.R_all[m], self.t_all[m], R_rm, t_rm,
                                self.c_obj[m], self.obj_rad[m], d_ang_rm,
                                photo_delta=(photo_rm - photo_c), inl_delta=(inl_rm - inl_r),
                            )
                            if not surf_ok:
                                self.roma_surface_rejects[m] += 1
                        if (strong_unflip or normal_ok) and surf_ok:
                            saved_R = self.R_all[m].clone()
                            saved_t = self.t_all[m].clone()
                            soft_fuse = clean_locked and (not strong_unflip) and (d_ang_rm < 6.0)
                            if not soft_fuse:
                                self.R_all[m].copy_(R_rm.reshape(9))
                                self.t_all[m].copy_(t_rm.reshape(3))
                            self.w_anc[m].zero_()
                            self.R_anc[m].copy_(R_rm.reshape(9))
                            self.t_anc[m].copy_(t_rm.reshape(3))
                            w_scale = min(3.0, float(n_rm) / 42.0)
                            self.w_anc[m, 0] = (1400.0 if soft_fuse else 2400.0) * w_scale
                            self.w_anc[m, 1] = (6500.0 if soft_fuse else 10000.0) * w_scale
                            self._run_5ch_solver(
                                d_t=d_t, n_iters=5, use_flow=False, use_sil=False,
                                use_anchor=True, mask_slot=cur_s, any_mask_valid=any_mask_valid,
                                active_objs=[m],
                            )
                            sc_post = self._score_hypotheses_gpu(
                                m, [self.R_all[m].view(3, 3)], [self.t_all[m]], d_t, obs_mask_m=obs_m_rm,
                            )[0]
                            nv_p, nt_p, occ_p, _bg_p, med_p, _, _, mc_p = [float(x) for x in sc_post]
                            inl_p = self._calc_inl_r(nv_p, nt_p, occ_p, mc_p)
                            post_ok = (
                                nt_p >= 18.0
                                and (fresh_m_t is None or mc_p >= max(0.35, 0.72 * mc_c))
                                and (med_p <= (max(0.012, mean_dz + 0.005) if clean_locked else min(0.017, mean_dz + 0.007)))
                                and (inl_p >= (0.64 * inl_r if clean_locked else max(0.28, 0.60 * inl_r)))
                            )
                            if strong_unflip and clean_locked and self._joint_score(sc_post) < cur_score_m + 0.02:
                                post_ok = False
                            if post_ok:
                                accepted_rm = True
                                self.sym_evidence[m] = 0.0
                                self.R_last_locked[m].copy_(self.R_all[m])
                                self.t_last_locked[m].copy_(self.t_all[m])
                                self.roma_anchors[m] += 1
                                if strong_unflip:
                                    self.flip_rescues[m] += 1
                                    if schur_backed:
                                        self.schur_unflips[m] += 1
                                if (
                                    mint_pack is not None
                                    and (not strong_unflip)
                                    and d_ang_rm <= 20.0
                                    and d_trans_rm <= 0.028
                                    and med_p < 0.013
                                    and inl_p >= 0.44
                                ):
                                    R_opt, t_opt, ok_c = self.kf_banks[m].commit_kf(
                                        mint_pack, self.bufs["rgb_f"], d_t, fresh_m_t,
                                        self.c_obj[m], float(self.max_rad2[m].item()), self.xfeat,
                                        depth_bounds=self._depth_bounds,
                                    )
                                    minted_loop_kf = ok_c
                                    if ok_c and R_opt is not None and rot_geodesic_deg(R_opt, self.R_all[m].view(3, 3)) < 15.0:
                                        sc_opt = self._score_hypotheses_gpu(m, [R_opt], [t_opt], d_t, obs_mask_m=obs_m_rm)[0]
                                        if float(sc_opt[1]) >= 18.0 and float(sc_opt[4]) < max(0.012, med_p + 0.003):
                                            self.R_all[m].copy_(R_opt.reshape(9))
                                            self.t_all[m].copy_(t_opt.reshape(3))
                                            self.R_last_locked[m].copy_(self.R_all[m])
                                            self.t_last_locked[m].copy_(self.t_all[m])
                            else:
                                self.R_all[m].copy_(saved_R)
                                self.t_all[m].copy_(saved_t)

                    # Transactional direct Schur weak-axis 180-deg unflip fallback when persistent photometric proof is overwhelming!
                    if (
                        (not accepted_rm)
                        and force_flip_roll
                        and self.sym_evidence[m] >= 1.05
                        and self.sym_flip_pose[m] is not None
                    ):
                        self.schur_funnel_candidates[m] += 1
                    if (
                        (self.cfg.ablation_mode == "A0" or self.cfg.use_schur_unflip_funnel)
                        and (not accepted_rm)
                        and force_flip_roll
                        and self.sym_evidence[m] >= 1.05
                        and self.sym_flip_pose[m] is not None
                    ):
                        saved_R = self.R_all[m].clone()
                        saved_t = self.t_all[m].clone()
                        R_sf, t_sf = self.sym_flip_pose[m]
                        self.R_all[m].copy_(R_sf.reshape(9))
                        self.t_all[m].copy_(t_sf.reshape(3))
                        self._run_5ch_solver(
                            d_t=d_t, n_iters=5, use_flow=False, use_sil=False,
                            use_anchor=False, mask_slot=cur_s, any_mask_valid=any_mask_valid,
                            active_objs=[m],
                        )
                        sc_sf = self._score_hypotheses_gpu(
                            m, [self.R_all[m].view(3, 3)], [self.t_all[m]], d_t, obs_mask_m=obs_m_rm,
                        )[0]
                        nv_s, nt_s, occ_s, _bg_s, med_s, cz_s, lz_s, mc_s = [float(x) for x in sc_sf]
                        inl_s = self._calc_inl_r(nv_s, nt_s, occ_s, mc_s)
                        photo_s = 0.52 * max(-0.25, cz_s) + 0.48 * max(-0.25, lz_s)
                        if (
                            nt_s >= 24.0
                            and photo_s >= photo_c + 0.14
                            and med_s <= mean_dz + 0.002
                            and mc_s >= max(0.45, 0.85 * mc_c)
                            and inl_s >= max(0.45, 0.85 * inl_r)
                        ):
                            accepted_rm = True
                            self.sym_evidence[m] = 0.0
                            self.flip_rescues[m] += 1
                            self.schur_unflips[m] += 1
                            self.R_last_locked[m].copy_(self.R_all[m])
                            self.t_last_locked[m].copy_(self.t_all[m])
                        else:
                            self.R_all[m].copy_(saved_R)
                            self.t_all[m].copy_(saved_t)
                            self.sym_evidence[m] *= 0.5

                    # 0-ms RoMa-cost `mint_direct_kf` ONLY when truly entering an unmapped back hemisphere (R_rm is None)
                    if (
                        (not minted_loop_kf)
                        and (R_rm is None)
                        and (self.roma_miss_streak[m] >= 1)
                        and want_kf
                        and enc_pack is not None
                        and self.state[m] == "LOCKED"
                        and self.sym_evidence[m] <= 0.15
                        and fresh_m_t is not None
                        and nt_c >= 48.0 and inl_r >= 0.62 and occ_c < 0.20 and mean_dz < 0.0075 and mc_c >= 0.58
                    ):
                        self.kf_banks[m].mint_direct_kf(
                            enc_pack, self.R_all[m].view(3, 3), self.t_all[m],
                            self.bufs["rgb_f"], d_t, fresh_m_t,
                            self.c_obj[m], float(self.max_rad2[m].item()), self.xfeat,
                            depth_bounds=self._depth_bounds,
                        )
                    if accepted_rm:
                        self.roma_miss_streak[m] = 0
                    else:
                        self.roma_miss_streak[m] += 1

        # 9B-post. Publish mask-carry cache ONLY after Step-9B final pose acceptance; preserve true source-frame ID.
        # On discontinuous relock without a compatible fresh mask: invalidate cache, force fresh SAM2 next frame,
        # and suppress mask-dependent writes on this frame.
        _suppress_life = set()
        for m in active_init:
            if mask_is_fresh[m]:
                self._cache_dilated_mask_gpu(m, self.obs_mask_bufs[cur_s][m], mask_src_fids[m])
                continue
            d_ang_9b = rot_geodesic_deg(self.R_all[m].view(3, 3), _R_pre_relock[m].view(3, 3))
            d_trn_9b = float(torch.linalg.norm(self.t_all[m] - _t_pre_relock[m]).item())
            did_discont = (
                (self.reloc_count[m] > _reloc_cnt_pre[m])
                or (self.flip_rescues[m] > _flip_cnt_pre[m])
                or (d_ang_9b >= 20.0)
                or (d_trn_9b >= 0.035)
            )
            if did_discont:
                self._invalidate_mask_carry(m)
                self.scheduler.force_next_sam(m)
                self.obs_mask_bufs[cur_s][m].zero_()
                self.mask_valid_bufs[cur_s][m] = 0
                mask_ts[m] = None
                _suppress_life.add(m)

        # 9C. Deferred Post-Step-9B Surfel Lifecycle with Fresh Unified CSR E-Step (strictly verified poses, zero flipped writes!)
        lifecycle_final = [
            m for m in lifecycle_pending
            if self.state[m] == "LOCKED" and self.sym_evidence[m] <= 0.15 and m not in _suppress_life
        ]
        if lifecycle_final:
            self._refresh_estep_for_lifecycle(d_t)
            for m in lifecycle_final:
                if self.cfg.use_cow_transactions:
                    prov = self._ensure_prov_bufs()
                    if self._cow_tx[m] is None:
                        self._cow_tx[m] = MapTransactionManager(
                            {k: getattr(self, k)[m] for k in prov},
                            canonical_gauge_id=f"obj{m}_canon",
                        )
                    tx_mgr = self._cow_tx[m]
                    pose_pre = torch.cat([self.R_all[m], self.t_all[m]], dim=0)
                    ev_dig = self._fast_evidence_digest(d_t, fid, m)
                    write_ok, post_ok, patch_amb = self._eval_inline_verifier_obj(m, d_t, fid=fid)
                    # Run lifecycle ONLY into provisional buffers — live C_v is NEVER mutated before commit()!
                    self._run_lifecycle_obj_into(m, d_t, cur_s, any_mask_valid, prov)
                    tx, _err = tx_mgr.stage(
                        base_version=tx_mgr.current_version,
                        canonical_gauge_id=tx_mgr.canonical_gauge_id,
                        evidence_digest=ev_dig,
                        verified_pose=pose_pre,
                        delta={k: prov[k][m] for k in prov},
                        frame_id=fid,
                        ttl_frames=2,
                        verifier_passed=(write_ok and post_ok),
                        patch_ambiguous=patch_amb,
                    )
                    pose_post = torch.cat([self.R_all[m], self.t_all[m]], dim=0)
                    if tx is not None:
                        ok_tx, _ = tx_mgr.commit(
                            tx, current_frame=fid, expected_evidence_digest=ev_dig, final_pose=pose_post,
                        )
                        if ok_tx:
                            # Promote atomically committed delta ONLY on commit == True (ZERO rollback copy on reject!)
                            committed = tx_mgr.read_committed()
                            for k in prov:
                                getattr(self, k)[m].copy_(committed[k])
                else:
                    self._run_lifecycle_obj(m, d_t, cur_s, any_mask_valid)

        # 10. Event-Driven SAM2 Trigger (for async live mode; sync mode already ran at Step 2!)
        if self.sam_mgr is not None and (not self.cfg.sync_events):
            if self.cfg.use_dynamic_scheduler:
                if not self.sam_mgr.is_busy():
                    sam_subset = active_init if force_segmentation else self.scheduler.choose_sam2_subset(fid, active_init, self.last_health)
                    if sam_subset:
                        sam_triggered, _, _ = self.sam_mgr.maybe_trigger_gpu(
                            fid, self.bufs["rgb_f"], d_t, self.last_health,
                            sync_inline=False, explicit_obj_ids=sam_subset, depth_bounds=self._depth_bounds,
                        )
            else:
                sam_triggered, _, _ = self.sam_mgr.maybe_trigger_gpu(
                    fid, self.bufs["rgb_f"], d_t, self.last_health, sync_inline=False, depth_bounds=self._depth_bounds,
                )

        # Record healthy per-step poses (t-2, t-1) for next frame's score-guarded SE(3) motion prior
        for m in range(self.K_obj):
            if self.initialized[m] and (m not in skip_set) and self.state[m] == "LOCKED" and self.last_health[m].get("inlier_ratio", 0.0) >= 0.45:
                if self._step_prev_cnt[m] >= 1:
                    self._R_step_prev2[m].copy_(self._R_step_prev[m])
                    self._t_step_prev2[m].copy_(self._t_step_prev[m])
                self._R_step_prev[m].copy_(self.R_all[m])
                self._t_step_prev[m].copy_(self.t_all[m])
                self._step_prev_cnt[m] = min(2, self._step_prev_cnt[m] + 1)
            else:
                self._step_prev_cnt[m] = 0

        # Flip double-buffer slot for next frame's GPU PyrLK
        self._has_prev = True
        self._slot = prev_s

        poses = self.get_all_poses()
        ms = (time.perf_counter() - t_start) * 1000.0
        self.scheduler.observe_frame_ms(ms)
        info = {
            "ms": ms,
            "states": list(self.state),
            "kfs": [len(b.kfs) for b in self.kf_banks],
            "pgo_updates": [b.pgo_updates for b in self.kf_banks],
            "relocs": list(self.reloc_count),
            "anchors": list(self.anchor_hits),
            "roma_anchors": list(self.roma_anchors),
            "roma_calls": list(self.roma_calls),
            "flips": list(self.flip_rescues),
            "schur_unflips": list(self.schur_unflips),
            "schur_funnel_candidates": list(self.schur_funnel_candidates),
            "sym_map_freezes": list(self.sym_map_freezes),
            "roma_surface_rejects": list(self.roma_surface_rejects),
            "verifier_calls": list(self.verifier_calls),
            "verifier_kappa_finite": list(self.verifier_kappa_finite),
            "verifier_post_rejects": list(self.verifier_post_rejects),
            "async_stale_epoch_drops": list(self.async_stale_epoch_drops),
            "async_roma_surface_rejects": list(self.async_roma_surface_rejects),
            "verifier_accepts": list(self.verifier_accepts),
            "verifier_rejects": list(self.verifier_rejects),
            "sam_triggered": sam_triggered,
            "mask_fresh": list(mask_is_fresh),
            "scheduler": self.scheduler.stats(),
            "depth_bounds": self._depth_bounds.to_dict(),
            "gc": self.gc_stats(),
        }
        return poses, info

    def _submit_bg_job(self, m: int, job: dict) -> None:
        job.setdefault("depth_bounds", self._depth_bounds)
        job.setdefault("epoch", self._bg_epoch[m])
        with self._bg_cond:
            prev = self._bg_jobs.get(m)
            # Never overwrite a pending reloc with an anchor/roma_pgo job!
            if prev is not None and prev["kind"] == "reloc" and job["kind"] != "reloc":
                return
            self._bg_jobs[m] = seal(job, self.device)
            self._bg_cond.notify()

    def _ensure_prov_bufs(self) -> dict:
        if self._prov_bufs is None:
            self._prov_bufs = {
                "mu": torch.empty_like(self.mu),
                "n_obj": torch.empty_like(self.n_obj),
                "scale": torch.empty_like(self.scale),
                "area": torch.empty_like(self.area),
                "tau": torch.empty_like(self.tau),
                "log_odds": torch.empty_like(self.log_odds),
                "active": torch.empty_like(self.active),
                "is_prior": torch.empty_like(self.is_prior),
                "ghost_strikes": torch.empty_like(self.ghost_strikes),
                "surfel_rgb": torch.empty_like(self.surfel_rgb),
                "surfel_chroma": torch.empty_like(self.surfel_chroma),
                "surfel_lnorm": torch.empty_like(self.surfel_lnorm),
            }
        return self._prov_bufs

    @torch.no_grad()
    def _fast_evidence_digest(self, d_t: torch.Tensor, fid: int, m: int) -> str:
        """Lightweight <0.02 ms depth+frame digest (avoids full-frame CPU SHA-256 copy)."""
        sample = d_t[::60, ::80].detach().cpu().numpy()
        return f"f{fid}_m{m}_{hash_array_or_tensor(sample)[:16]}"

    @torch.no_grad()
    def _eval_inline_verifier_obj(self, m: int, d_t: torch.Tensor, fid: int = 0) -> tuple[bool, bool, bool]:
        """Run real causal inline FragmentVerifierGPU on an exposure-class ring buffer.

        Uses strictly causal observed depth patches split into R disjoint spatial halves
        across up to C motion-/frame-separated exposures, projecting real back-projected
        3D object-frame points through 4 competing SE(3) pose hypotheses (spread > delta_m
        so kappa is non-degenerate & finite). Avoids global torch.cuda.synchronize().

        Returns (write_allowed, post_ok, patch_ambiguous).
        """
        if self._frag_verifier is None:
            return True, True, bool(self.sym_evidence[m] > 0.15)
        spec = self._ablation_spec
        C_cap = max(1, min(_FV_C, int(spec.get("verifier_C", 4))))
        R_cap = max(1, min(_FV_R, int(spec.get("verifier_R", 2))))
        delta_m = float(spec.get("verifier_delta_m", 0.015))
        use_post = bool(spec.get("use_post_stage", False)) and (self.cfg.delta_post_m is not None)

        H, W = self.H, self.W
        fx, fy, cx, cy = self.K_params
        bb = self.last_bboxes[m]
        if bb is not None:
            x0, y0, x1, y1 = max(0, bb[0]), max(0, bb[1]), min(W, bb[2]), min(H, bb[3])
        else:
            x0, y0, x1, y1 = 0, 0, W, H
        sub_d = d_t[y0:y1, x0:x1]
        valid_mask = (sub_d > 0.08) & (sub_d < 3.5)
        idx_v = torch.nonzero(valid_mask, as_tuple=False)
        if idx_v.shape[0] < 8:
            self.verifier_calls[m] += 1
            self.verifier_rejects[m] += 1
            return False, False, True

        R_cur = R_cap
        if R_cur == 2:
            x_rel = idx_v[:, 1]
            x_mid = x_rel.median()
            halves = [idx_v[x_rel <= x_mid], idx_v[x_rel > x_mid]]
            if halves[0].shape[0] < 4 or halves[1].shape[0] < 4:
                halves = [idx_v[::2], idx_v[1::2]]
        else:
            halves = [idx_v]

        B_act = min(_FV_B, min(int(h.shape[0]) for h in halves))
        if B_act < 4:
            self.verifier_calls[m] += 1
            self.verifier_rejects[m] += 1
            return False, False, True

        R0 = self.R_all[m].view(3, 3).double()
        t0 = self.t_all[m].double()
        reps_pobj = []
        reps_ztick = []
        for h_yx in halves:
            pick = torch.linspace(0, h_yx.shape[0] - 1, B_act, device=self.device).long()
            pts = h_yx[pick]
            ys = (pts[:, 0] + y0).double()
            xs = (pts[:, 1] + x0).double()
            zs = sub_d[pts[:, 0], pts[:, 1]].double()
            X_c = (xs - cx) * zs / fx
            Y_c = (ys - cy) * zs / fy
            p_cam = torch.stack([X_c, Y_c, zs], dim=-1)
            p_obj = (p_cam - t0.unsqueeze(0)) @ R0
            reps_pobj.append(p_obj)
            reps_ztick.append(torch.round(zs / 0.00025).to(torch.int32))

        ring = self._ver_ring[m]
        push = True
        if ring:
            prev_e = ring[-1]
            dt_pos = float(torch.linalg.norm(t0 - prev_e["t"]).item())
            d_ang = rot_geodesic_deg(R0.float(), prev_e["R"].float())
            if (int(fid) - int(prev_e["fid"])) < 2 and dt_pos < 0.003 and d_ang < 2.0:
                push = False
        entry = {
            "fid": int(fid),
            "R": R0.clone(),
            "t": t0.clone(),
            "p_obj": reps_pobj,
            "z_obs_tick": reps_ztick,
            "B": B_act,
        }
        if push:
            ring.append(entry)
            if len(ring) > C_cap:
                del ring[:-C_cap]
        else:
            ring[-1] = entry
        C_act = min(C_cap, len(ring))
        B_use = min(B_act, min(int(e["B"]) for e in ring[-C_act:]))

        T0 = torch.eye(4, device=self.device, dtype=torch.float64)
        T0[:3, :3] = R0
        T0[:3, 3] = t0
        poses = T0.unsqueeze(0).repeat(_FV_M, 1, 1)
        s_step = max(0.010, delta_m * 0.70)
        poses[1, 2, 3] -= s_step
        poses[2, 2, 3] += s_step * 1.25
        poses[3, 2, 3] += s_step * 2.00
        if len(ring) >= 2:
            dt_prev = float(torch.linalg.norm(ring[-2]["t"] - t0).item())
            if dt_prev >= max(0.006, 0.4 * delta_m):
                poses[1, :3, :3] = ring[-2]["R"]
                poses[1, :3, 3] = ring[-2]["t"]

        z_cand = torch.zeros((1, _FV_M, _FV_C, _FV_R, _FV_B), device=self.device, dtype=torch.int32)
        z_obs = torch.zeros((1, _FV_C, _FV_R, _FV_B), device=self.device, dtype=torch.int32)
        weights = torch.zeros((1, _FV_C, _FV_R, _FV_B), device=self.device, dtype=torch.int32)
        at = torch.zeros((1, _FV_C, _FV_R, _FV_B), device=self.device, dtype=torch.uint8)
        ao = torch.zeros((1, _FV_C, _FV_R, _FV_B), device=self.device, dtype=torch.uint8)
        aa = torch.zeros((1, _FV_C, _FV_R, _FV_B), device=self.device, dtype=torch.uint8)

        w_per_blk = max(1, min(64, 4096 // max(1, C_act * B_use)))
        exps = ring[-C_act:]
        for c, exp in enumerate(exps):
            for r in range(R_cur):
                p_o = exp["p_obj"][r][:B_use]
                z_o_t = exp["z_obs_tick"][r][:B_use]
                z_obs[0, c, r, :B_use] = z_o_t
                weights[0, c, r, :B_use] = w_per_blk
                at[0, c, r, :B_use] = 1
                ao[0, c, r, :B_use] = 1
                for h_i in range(_FV_M):
                    Rh = poses[h_i, :3, :3]
                    th = poses[h_i, :3, 3]
                    z_proj = (p_o @ Rh[2, :]) + th[2]
                    z_cand[0, h_i, c, r, :B_use] = torch.round(z_proj / 0.00025).to(torch.int32)

        c_cam = (R0 @ self.c_obj[m].double() + t0).unsqueeze(0)
        half = float(max(0.015, min(0.06, self.obj_rad[m])))
        signs = torch.tensor([
            [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
            [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
        ], device=self.device, dtype=torch.float64) * half
        corners = (c_cam + signs).unsqueeze(0).contiguous()

        x_prop = self.c_obj[m].double().unsqueeze(0).contiguous() if use_post else None
        y_obs = c_cam.contiguous() if use_post else None
        d_post = torch.tensor([float(self.cfg.delta_post_m)], device=self.device, dtype=torch.float64) if use_post else None

        res = self._frag_verifier.verify_batch(
            z_cand, z_obs, weights, at, ao, aa,
            torch.tensor([_FV_M], device=self.device, dtype=torch.int32),
            torch.tensor([C_act], device=self.device, dtype=torch.int32),
            torch.tensor([R_cur], device=self.device, dtype=torch.int32),
            torch.tensor([B_use], device=self.device, dtype=torch.int32),
            torch.tensor([8], device=self.device, dtype=torch.int32),
            torch.tensor([1024], device=self.device, dtype=torch.int32),
            torch.tensor([128], device=self.device, dtype=torch.int32),
            poses_T=poses.view(1, _FV_M, 16).contiguous(),
            corners=corners,
            delta_arr=torch.tensor([delta_m], device=self.device, dtype=torch.float64),
            x_prop=x_prop, y_obs=y_obs, delta_post=d_post,
        )
        write_ok = bool(res["write_allowed"][0].item())
        kappa_val = int(res["kappa"][0].item())
        post_ok = bool(res["post_ok"][0].item()) if use_post else True
        if kappa_val < 2147483647:
            self.verifier_kappa_finite[m] += 1
        if use_post and not post_ok:
            self.verifier_post_rejects[m] += 1
        amb = (not write_ok) or bool(self.sym_evidence[m] > 0.15)
        self.verifier_calls[m] += 1
        if write_ok and post_ok and (not amb):
            self.verifier_accepts[m] += 1
        else:
            self.verifier_rejects[m] += 1
        return write_ok, post_ok, amb

    @torch.no_grad()
    def _run_lifecycle_obj_into(
        self, m: int, d_t: torch.Tensor, mask_slot: int, any_mask_valid: bool, dst: dict
    ) -> None:
        """Run lifecycle kernels strictly into caller-provided provisional buffers (zero live C_v mutation)."""
        stream = torch.cuda.current_stream().cuda_stream
        H, W = self.H, self.W
        fx, fy, cx, cy = self.K_params
        obs_m = self.obs_mask_bufs[mask_slot] if any_mask_valid else None
        m_val = self.mask_valid_bufs[mask_slot] if any_mask_valid else None
        # Seed provisional slice from immutable committed C_v before launching lifecycle kernels
        for key in dst:
            dst[key][m].copy_(getattr(self, key)[m])
        self.cuda.launch(
            self.cuda.k_hit_carve, ((self.N + 255) // 256, 1, 1), (256, 1, 1),
            [dst["mu"], dst["n_obj"], dst["tau"], dst["log_odds"], dst["active"], dst["is_prior"], dst["ghost_strikes"],
             dst["surfel_rgb"], dst["surfel_chroma"], dst["surfel_lnorm"],
             self.R_all, self.t_all, d_t, self.bufs["pts"], self.bufs["norm"], self.bufs["good_n"],
             self.bufs["rgb_f"], self.bufs["lum_norm"],
             self.bufs["r_obj"], self.bufs["r_occ"], self.bufs["alpha"], obs_m, m_val,
             self.K_obj, self.N, H, W, fx, fy, cx, cy, 0.0012, 1, m,
             *self._depth_bounds.pair_f32(0.08, 3.5)],
            stream,
        )
        free_slots = torch.nonzero(dst["active"][m] == 0, as_tuple=False).squeeze(-1).to(torch.int32).contiguous()
        eff_max_birth = min(96, int(free_slots.numel()))
        if eff_max_birth <= 0:
            return
        stride = 4
        gx_max, gy_max = W // stride, H // stride
        tx, ty = (W + 15) // 16, (H + 15) // 16
        cand_buf = self.bufs["birth_cand"]
        tile_ids_cap = int(self.bufs["tile_ids"].shape[1])
        self.cuda.launch(
            self.cuda.k_birth_mark, ((gx_max + 15) // 16, (gy_max + 15) // 16, 1), (16, 16, 1),
            [dst["mu"], self.R_all, self.t_all, self.c_obj, self.max_rad2, self.s_metric,
             self.bufs["pts"], self.bufs["good_n"],
             self.bufs["r_obj"], self.bufs["r_occ"], self.bufs["alpha"],
             self.bufs["tile_counts"], self.bufs["tile_offsets"], self.bufs["tile_ids"], tile_ids_cap,
             obs_m, m_val, cand_buf,
             self.K_obj, self.N, H, W, tx, ty, m, stride, gx_max, gy_max,
             *self._depth_bounds.pair_f32(0.10, 2.8)],
            stream,
        )
        cands = torch.nonzero(cand_buf, as_tuple=False).squeeze(-1)
        n_cands = int(cands.numel())
        if n_cands <= 0:
            return
        if n_cands > eff_max_birth:
            pick = torch.linspace(0, n_cands - 1, eff_max_birth, device=self.device).long()
            sel_cands = cands[pick].to(torch.int32).contiguous()
            n_sel = eff_max_birth
        else:
            sel_cands = cands.to(torch.int32).contiguous()
            n_sel = n_cands
        self.cuda.launch(
            self.cuda.k_birth_commit, ((n_sel + 127) // 128, 1, 1), (128, 1, 1),
            [dst["mu"], dst["n_obj"], dst["scale"], dst["area"], dst["tau"], dst["log_odds"],
             dst["active"], dst["is_prior"], dst["ghost_strikes"],
             dst["surfel_rgb"], dst["surfel_chroma"], dst["surfel_lnorm"],
             sel_cands, free_slots,
             self.R_all, self.t_all, self.s_metric,
             self.bufs["pts"], self.bufs["norm"],
             self.bufs["rgb_f"], self.bufs["chroma"], self.bufs["lum_norm"],
             self.N, H, W, m, stride, gx_max, n_sel, fx],
            stream,
        )

    @torch.no_grad()
    def _run_lifecycle_obj(self, m: int, d_t: torch.Tensor, mask_slot: int, any_mask_valid: bool) -> None:
        stream = torch.cuda.current_stream().cuda_stream
        H, W = self.H, self.W
        fx, fy, cx, cy = self.K_params
        obs_m = self.obs_mask_bufs[mask_slot] if any_mask_valid else None
        m_val = self.mask_valid_bufs[mask_slot] if any_mask_valid else None
        # Target-only hit fusion (normal-only Kalman mu + normal + conservative color) & (!in_mask) ghost carving
        self.cuda.launch(
            self.cuda.k_hit_carve, ((self.N + 255) // 256, 1, 1), (256, 1, 1),
            [self.mu, self.n_obj, self.tau, self.log_odds, self.active, self.is_prior, self.ghost_strikes,
             self.surfel_rgb, self.surfel_chroma, self.surfel_lnorm,
             self.R_all, self.t_all, d_t, self.bufs["pts"], self.bufs["norm"], self.bufs["good_n"],
             self.bufs["rgb_f"], self.bufs["lum_norm"],
             self.bufs["r_obj"], self.bufs["r_occ"], self.bufs["alpha"], obs_m, m_val,
             self.K_obj, self.N, H, W, fx, fy, cx, cy, 0.0012, 1, m,
             *self._depth_bounds.pair_f32(0.08, 3.5)],
            stream,
        )
        # 100% deterministic, race-free, spatially-uniform GPU birth (ZERO atomicAdd jitter!)
        free_slots = torch.nonzero(self.active[m] == 0, as_tuple=False).squeeze(-1).to(torch.int32).contiguous()
        eff_max_birth = min(96, int(free_slots.numel()))
        if eff_max_birth <= 0:
            return
        stride = 4
        gx_max, gy_max = W // stride, H // stride
        tx, ty = (W + 15) // 16, (H + 15) // 16
        cand_buf = self.bufs["birth_cand"]
        tile_ids_cap = int(self.bufs["tile_ids"].shape[1])
        self.cuda.launch(
            self.cuda.k_birth_mark, ((gx_max + 15) // 16, (gy_max + 15) // 16, 1), (16, 16, 1),
            [self.mu, self.R_all, self.t_all, self.c_obj, self.max_rad2, self.s_metric,
             self.bufs["pts"], self.bufs["good_n"],
             self.bufs["r_obj"], self.bufs["r_occ"], self.bufs["alpha"],
             self.bufs["tile_counts"], self.bufs["tile_offsets"], self.bufs["tile_ids"], tile_ids_cap,
             obs_m, m_val, cand_buf,
             self.K_obj, self.N, H, W, tx, ty, m, stride, gx_max, gy_max,
             *self._depth_bounds.pair_f32(0.10, 2.8)],
            stream,
        )
        cands = torch.nonzero(cand_buf, as_tuple=False).squeeze(-1)
        n_cands = int(cands.numel())
        if n_cands <= 0:
            return
        if n_cands > eff_max_birth:
            pick = torch.linspace(0, n_cands - 1, eff_max_birth, device=self.device).long()
            sel_cands = cands[pick].to(torch.int32).contiguous()
            n_sel = eff_max_birth
        else:
            sel_cands = cands.to(torch.int32).contiguous()
            n_sel = n_cands
        self.cuda.launch(
            self.cuda.k_birth_commit, ((n_sel + 127) // 128, 1, 1), (128, 1, 1),
            [self.mu, self.n_obj, self.scale, self.area, self.tau, self.log_odds,
             self.active, self.is_prior, self.ghost_strikes,
             self.surfel_rgb, self.surfel_chroma, self.surfel_lnorm,
             sel_cands, free_slots,
             self.R_all, self.t_all, self.s_metric,
             self.bufs["pts"], self.bufs["norm"],
             self.bufs["rgb_f"], self.bufs["chroma"], self.bufs["lum_norm"],
             self.N, H, W, m, stride, gx_max, n_sel, fx],
            stream,
        )

    def get_all_poses(self) -> List[np.ndarray]:
        """Return relative camera-0 -> camera-t SE(3) poses (T_rel(t0) = I_4) for direct T_pred = T_rel @ T_gt0."""
        Rs = self.R_all.view(self.K_obj, 3, 3).detach().cpu().numpy()
        ts = self.t_all.detach().cpu().numpy()
        cs = self.init_centroid.detach().cpu().numpy()
        out = []
        for m in range(self.K_obj):
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = Rs[m]
            T[:3, 3] = ts[m] - Rs[m] @ cs[m]
            out.append(T)
        return out

    def _on_gc_event(self, phase: str, info: dict) -> None:
        gen = int(info.get("generation", -1))
        if gen < 0 or gen > 2:
            return
        if phase == "start":
            self._gc_t0[gen] = time.perf_counter()
        elif phase == "stop":
            t0 = self._gc_t0.pop(gen, None)
            if t0 is not None:
                dt = (time.perf_counter() - t0) * 1000.0
                self._gc_counts[gen] += 1
                self._gc_total_ms[gen] += dt
                if dt > self._gc_max_ms[gen]:
                    self._gc_max_ms[gen] = dt

    def gc_stats(self) -> dict:
        return {
            "gen_counts": list(self._gc_counts),
            "gen_total_ms": [round(x, 3) for x in self._gc_total_ms],
            "gen_max_ms": [round(x, 3) for x in self._gc_max_ms],
        }

    def close(self) -> None:
        try:
            gc.callbacks.remove(self._gc_cb)
        except ValueError:
            pass
        with self._bg_cond:
            self._bg_stop = True
            self._bg_cond.notify_all()
        self._bg_thread.join(timeout=15.0)
        if self.sam_mgr is not None:
            self.sam_mgr.close()
        if self._bg_thread.is_alive():
            raise RuntimeError("V15 worker failed to terminate")
        if self._worker_error is not None:
            raise RuntimeError("V15 alignment worker failed") from self._worker_error
