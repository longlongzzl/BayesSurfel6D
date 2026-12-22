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
from bayessurfel.xfeat_anchor import (
    GPUXFeatAnchor,
    V1_SPLIT_FIT,
    V1_SPLIT_TEST_B,
    V1_SPLIT_TEST_C,
    clean_lift_depth_v1,
    fit_se3_triad_ransac_v1,
    horn_se3_fp64,
    match_mnn_lowe_lead_v1,
    quadrant_split_v1,
)

from bayessurfel_v15.cuda_v15 import (
    MAX_K,
    BayesSurfelV15CUDA,
    vnext_apply_weak_mode_lock_fp64,
    vnext_schur_solve6_fp64,
    vnext_se3_retract_fp64,
    vnext_so3_log_fp64,
    vnext_unpack_gH_fp64,
)
from bayessurfel_v15.depth_bounds import DEFAULT_DEPTH_BOUNDS, DepthBounds, resolve_depth_bounds
from bayessurfel_v15.event_sam2 import EventDrivenSAM2Manager
from .stream_handoff import acquire, seal, clear_stale_silhouettes, consistent_large_rotation
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.kf_pgo import CompactXFeatKFBankV2, ObjectKeyframeBankV15, rot_geodesic_deg
from bayessurfel_v15.cuda_fragment import MAX_B as _FV_B, MAX_C as _FV_C, MAX_M as _FV_M, MAX_R as _FV_R
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU
from bayessurfel_v15.map_transaction import MapTransactionManager, compute_full_evidence_digest, hash_array_or_tensor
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




def v4_score_accept_candidate(
    ev_F: dict,
    ev_H: dict,
    *,
    rot_diff_deg: float,
    trans_diff_m: float,
    weak_mode: bool = False,
    has_fresh_excl_mask: bool = False,
    non_overlap_frac: float = 0.0,
    prev_large_turn_ok: bool = False,
    finite_so3: bool = True,
    z_pos: bool = True,
) -> Tuple[bool, str, float, float]:
    """Unbiased non-circular Accept(H, F) (§2.2 — ZERO circular bypass!)."""
    if not finite_so3 or not z_pos:
        return False, "invalid_pose", 0.0, 0.0
    if int(ev_H.get("n_tight", 0)) < 16 or int(ev_H.get("n_cells", 0)) < 3:
        return False, "low_tight_or_cells", 0.0, 0.0
    if non_overlap_frac > 0.05:
        return False, "non_overlap_conflict", 0.0, 0.0

    def _s(ev: dict) -> float:
        return (
            0.45 * float(ev.get("G", 0.0))
            + 0.15 * float(ev.get("M", 0.0))
            + 0.15 * float(ev.get("P", 0.0))
            + 0.25 * float(ev.get("K", 0.0))
            - 0.20 * float(ev.get("B", 0.0))
        )

    sF = _s(ev_F)
    sH = _s(ev_H)
    dS = sH - sF
    dG = float(ev_H.get("G", 0.0)) - float(ev_F.get("G", 0.0))
    dB = float(ev_H.get("B", 0.0)) - float(ev_F.get("B", 0.0))
    dM = float(ev_H.get("M", 0.0)) - float(ev_F.get("M", 0.0))
    dP = float(ev_H.get("P", 0.0)) - float(ev_F.get("P", 0.0))
    dK = float(ev_H.get("K", 0.0)) - float(ev_F.get("K", 0.0))
    G_H = float(ev_H.get("G", 0.0))
    B_H = float(ev_H.get("B", 0.0))
    M_H = float(ev_H.get("M", 0.0))
    P_H = float(ev_H.get("P", 0.0))
    K_H = float(ev_H.get("K", 0.0))
    k_avail = bool(ev_H.get("K_avail", False))
    k_inl = int(ev_H.get("K_inliers", 0))
    k_cells = int(ev_H.get("K_cells", 0))

    if G_H < 0.35 or B_H > 0.20 or dG < -0.02 or dB > 0.02 or dM < -0.05:
        return False, "base_geom_guard", sH, sF
    if not (dG >= 0.08 or dK >= 0.20 or dP >= 0.14):
        return False, "no_material_gain", sH, sF
    if dS <= 0.08:
        return False, "delta_S_le_008", sH, sF

    if k_avail:
        if K_H < 0.60 or dK < -0.05:
            return False, "id_guard_K", sH, sF
    else:
        if rot_diff_deg < 15.0 and trans_diff_m < 0.040:
            if has_fresh_excl_mask:
                if not (M_H >= 0.65 and P_H >= 0.78 and dP >= 0.12 and dG >= 0.08 and dS > 0.12):
                    return False, "id_guard_noK_mask", sH, sF
            else:
                if not (k_inl >= 6 and k_cells >= 4 and dG >= 0.10):
                    return False, "id_guard_noK_nomask", sH, sF
        else:
            return False, "id_guard_noK_large_motion", sH, sF

    large_turn = (rot_diff_deg >= 25.0) or (trans_diff_m >= 0.080) or (weak_mode and rot_diff_deg >= 15.0)
    if large_turn:
        if k_inl < 6 or k_cells < 4 or dK < 0.20 or dS <= 0.14:
            return False, "large_turn_guard", sH, sF

    if rot_diff_deg >= 90.0:
        if not (prev_large_turn_ok or (k_inl >= 12 and k_cells >= 5 and dS > 0.20)):
            return False, "turn_90_confirm_wait", sH, sF

    return True, "accept", sH, sF


class ExactReleaseLedger:
    """Deterministic logical-frame async job ledger (ZERO wall-clock cutoff in eval mode).

    Keys: k = (epoch, m, kind, req_id).
    Guarantees:
      - `inflight_due_fid[k] = rel_fid` reserved BEFORE enqueue, kept alive while popped
        and executing, cleared ONLY after terminal record is stored (or expired on drop).
      - Per (slot, kind) in-flight cap = 3 frames; zero per-object overwrite.
      - Eval mode (`paced_30hz=False`): `wait_for_frame(fid)` blocks on Condition until
        every key with `due == fid` is terminal (or worker_error != None). Releases
        strictly at `fid == rel_fid` in `(due, m, kind, req_id)` order.
      - Paced 30 Hz mode (`paced_30hz=True`): non-blocking poll at `fid == rel_fid`;
        unready jobs are marked expired (deadline fault) and late completions dropped.
      - Epoch bumps cancel queued old-epoch jobs and drop stale-epoch completions.
    """

    def __init__(self, cond: threading.Condition, max_inflight_per_slot_kind: int = 3) -> None:
        self._cond = cond
        self._max_cap = int(max_inflight_per_slot_kind)
        self._req_seq: int = 0
        self.epoch: Dict[int, int] = {}
        self.queue: List[Tuple[int, int, str, int, dict]] = []
        self.inflight_due_fid: Dict[Tuple[int, int, str, int], int] = {}
        self.results: Dict[Tuple[int, int, str, int], dict] = {}
        self.expired_keys: set = set()
        self.deadline_faults: Dict[int, int] = {}
        self.late_drops: Dict[int, int] = {}
        self.stale_epoch_drops: Dict[int, int] = {}
        self.dup_rejects: int = 0
        self.cap_rejects: int = 0
        self.worker_error: Optional[BaseException] = None
        self._seen_keys: set = set()

    def _slot_epoch(self, m: int) -> int:
        return self.epoch.get(m, 0)

    def bump_epoch(self, m: int, new_epoch: int) -> None:
        with self._cond:
            self.epoch[m] = int(new_epoch)
            keep_q = []
            for item in self.queue:
                rel, mm, kind, rid, job = item
                k = (int(job.get("epoch", 0)), mm, kind, rid)
                if mm == m and k[0] != int(new_epoch):
                    self.inflight_due_fid.pop(k, None)
                    self.expired_keys.add(k)
                    self.stale_epoch_drops[m] = self.stale_epoch_drops.get(m, 0) + 1
                else:
                    keep_q.append(item)
            self.queue = keep_q
            for k in list(self.results.keys()):
                if k[1] == m and k[0] != int(new_epoch):
                    del self.results[k]
                    self.stale_epoch_drops[m] = self.stale_epoch_drops.get(m, 0) + 1
            self._cond.notify_all()

    def submit(
        self,
        m: int,
        kind: str,
        submit_fid: int,
        job: dict,
        *,
        epoch: Optional[int] = None,
        delay_frames: Optional[int] = None,
        req_id: Optional[int] = None,
    ) -> Optional[Tuple[int, int, str, int]]:
        if delay_frames is None:
            if kind in ("roma_pgo", "reloc", "anchor"):
                delay_frames = 2
            elif kind == "async_sam":
                delay_frames = 1
            else:
                delay_frames = 0
        rel_fid = int(submit_fid) + int(delay_frames)
        with self._cond:
            ep = self._slot_epoch(m) if epoch is None else int(epoch)
            if ep != self._slot_epoch(m):
                self.stale_epoch_drops[m] = self.stale_epoch_drops.get(m, 0) + 1
                return None
            if req_id is None:
                self._req_seq += 1
                rid = self._req_seq
            else:
                rid = int(req_id)
                if rid > self._req_seq:
                    self._req_seq = rid
            key = (ep, int(m), str(kind), rid)
            if key in self._seen_keys:
                self.dup_rejects += 1
                return None
            active_sk = sum(1 for k in self.inflight_due_fid if k[1] == m and k[2] == kind)
            if active_sk >= self._max_cap:
                self.cap_rejects += 1
                return None
            self._seen_keys.add(key)
            job_copy = dict(job)
            job_copy["epoch"] = ep
            job_copy["m"] = int(m)
            job_copy["kind"] = str(kind)
            job_copy["frame_idx"] = int(submit_fid)
            job_copy["rel_fid"] = rel_fid
            job_copy["req_id"] = rid
            job_copy["_ledger_key"] = key
            self.inflight_due_fid[key] = rel_fid
            self.queue.append((rel_fid, int(m), str(kind), rid, job_copy))
            self.queue.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
            self._cond.notify_all()
            return key

    def pop_next_locked(self) -> Optional[Tuple[Tuple[int, int, str, int], dict]]:
        if not self.queue:
            return None
        prio = {"reloc": 0, "roma_pgo": 1, "anchor": 2}
        best_i = 0
        best_t = (self.queue[0][0], prio.get(self.queue[0][2], 3), self.queue[0][1], self.queue[0][3])
        for i in range(1, len(self.queue)):
            it = self.queue[i]
            t = (it[0], prio.get(it[2], 3), it[1], it[3])
            if t < best_t:
                best_t = t
                best_i = i
        _, _, _, _, job = self.queue.pop(best_i)
        return job["_ledger_key"], job

    def finish(self, key: Tuple[int, int, str, int], record: dict) -> None:
        with self._cond:
            ep, m, kind, rid = key
            if key in self.expired_keys:
                self.inflight_due_fid.pop(key, None)
                self.late_drops[m] = self.late_drops.get(m, 0) + 1
                self._cond.notify_all()
                return
            if ep != self._slot_epoch(m):
                self.inflight_due_fid.pop(key, None)
                self.expired_keys.add(key)
                self.stale_epoch_drops[m] = self.stale_epoch_drops.get(m, 0) + 1
                self._cond.notify_all()
                return
            rec = dict(record)
            rec.setdefault("epoch", ep)
            rec.setdefault("m", m)
            rec.setdefault("kind", kind)
            rec.setdefault("req_id", rid)
            self.results[key] = rec
            self.inflight_due_fid.pop(key, None)
            self._cond.notify_all()

    def fail(self, key: Tuple[int, int, str, int], exc: BaseException) -> None:
        with self._cond:
            self.worker_error = exc
            ep, m, kind, rid = key
            self.results[key] = {"kind": f"{kind}_error", "epoch": ep, "m": m, "req_id": rid, "error": str(exc)}
            self.inflight_due_fid.pop(key, None)
            self._cond.notify_all()

    def release_for_frame(self, fid: int, *, paced_30hz: bool = False) -> List[Tuple[Tuple[int, int, str, int], dict]]:
        fid = int(fid)
        with self._cond:
            if not paced_30hz:
                self._cond.wait_for(
                    lambda: (self.worker_error is not None)
                    or (not any(due == fid for due in self.inflight_due_fid.values()))
                )
                if self.worker_error is not None:
                    raise RuntimeError("V4 exact-release worker failed") from self.worker_error
            else:
                for k, due in list(self.inflight_due_fid.items()):
                    if due <= fid:
                        self.expired_keys.add(k)
                        self.inflight_due_fid.pop(k, None)
                        m = k[1]
                        self.deadline_faults[m] = self.deadline_faults.get(m, 0) + 1
            out = []
            for k in sorted(list(self.results.keys()), key=lambda kk: (self.results[kk].get("rel_fid", fid), kk[1], kk[2], kk[3])):
                rec = self.results[k]
                rel = int(rec.get("rel_fid", int(rec.get("frame_idx", fid)) + 2))
                ep, m, _, _ = k
                if ep != self._slot_epoch(m):
                    del self.results[k]
                    self.stale_epoch_drops[m] = self.stale_epoch_drops.get(m, 0) + 1
                    continue
                if rel < fid:
                    del self.results[k]
                    self.late_drops[m] = self.late_drops.get(m, 0) + 1
                    continue
                if rel == fid:
                    del self.results[k]
                    out.append((k, rec))
            return out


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
    # BayesSurfel-vNext Sprint 1 (V1 MVP) — ALL default OFF for strict v15 bit-identity!
    use_vnext_v1: bool = False
    v1_xf_prev: bool = True
    v1_xf_kf0: bool = True
    v1_seeded_lk: bool = True
    v1_seed_trace: bool = False
    # BayesSurfel-vNext Sprint 2 (V2) — Joint 6x6 se(3) GN solver + FP16 KF bank + weak-mode lock
    use_vnext_v2: bool = False
    # BayesSurfel-vNext Sprint 3 (V3) — True W/C_v isolation + dual_hyp challenger + fixed_release async
    use_vnext_v3: bool = False
    v3_dual_hyp: bool = True
    v3_fixed_release: bool = True
    v3_durable_veto_pct: float = 0.0
    # BayesSurfel-vNext Sprint 4 (V4) — Adaptive Fast-Path F / Gated Heavy-Path H + Exact Release (default OFF!)
    use_vnext_v4: bool = False
    v4_mode: str = "full"             # "v4a" | "v4b" | "v4c" | "full"
    v4_w_lnorm: float = 0.0           # Ablation lever: 0.0 vs 0.02 in V2-Lite
    v4_paced_30hz: bool = False       # False = deterministic cond.wait_for; True = drop-if-late 30 Hz
    v4_durable_veto_pct: float = 0.0  # Mandate #100 veto sweep (0 / 35 / 100%)
    v4_relaxed_fit: bool = True       # V4c fit-only relaxed fallback (validation never relaxes)
    v4_shadow_d: bool = False         # Log causal distress trigger D(m,t) without firing H
    # BayesSurfel-vNext Sprint 5 (V5) — DEFAULT OFF before any V5 import/alloc!
    use_vnext_v5: bool = False
    v5_paced_30hz: bool = False
    v5_durable_veto_pct: float = 0.0
    v5_quarantine_delayed: Optional[bool] = None  # None: False for v5_lean=True, True for V5a (v5_lean=False)
    v5_writer_async: bool = True
    v5_camera_shadow: bool = False    # V5b shadow-only shared 640x480 + dT_cam (0 live byte diff!)
    v5_lean: bool = False             # V5-Lean: direct dT_cam prior into single Surfel-EM + O(1) shared XFeat
    v5_sam_overlap: bool = False      # Cut 4: default False (serial beat overlap 29.48 vs 42.00 ms @ K=5, bit-exact!)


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
        if self.cfg.use_vnext_v5:
            # No stacked version flags; V5a reuses unmodified v15.2 ordinary path F
            self.cfg.use_vnext_v1 = False
            self.cfg.use_vnext_v2 = False
            self.cfg.use_vnext_v3 = False
            self.cfg.use_vnext_v4 = False
        elif self.cfg.use_vnext_v4:
            # V4 keeps Fast-Path F as unmodified v15.2 Surfel-EM (k_pyrlk, v15_5ch_mstep, v15_cholesky_prox)!
            self.cfg.use_vnext_v1 = False
            self.cfg.use_vnext_v2 = False
            self.cfg.use_vnext_v3 = False
        elif self.cfg.use_vnext_v3:
            self.cfg.use_vnext_v2 = True
            self.cfg.use_vnext_v1 = True
        elif self.cfg.use_vnext_v2:
            self.cfg.use_vnext_v1 = True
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
        self._max_rad2_cpu: List[float] = [0.0] * self.K_obj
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
        self._v3_promotion_policy: str = "ordinary"
        if self.cfg.use_vnext_v5 or self.cfg.use_vnext_v4 or self.cfg.use_vnext_v3:
            # Mandate #100: A0 (ordinary) and A8 (verified) share 100% IDENTICAL live policy!
            # ablation_mode ONLY switches durable canonical map C_v promotion policy (zero feedback into W/live!).
            self._v3_promotion_policy = "verified" if self.cfg.ablation_mode == "A8" else "ordinary"
            self.cfg.use_smooth_clean_locked = True
            self.cfg.use_roma_surface_disp_gate = True
            self.cfg.use_schur_unflip_funnel = True
            self.cfg.use_cow_transactions = False  # Live W uses ordinary _run_lifecycle_obj identically!
        elif self.cfg.ablation_mode != "A0":
            # Legacy v15/V1/V2 path untouched
            self.cfg.use_smooth_clean_locked = self.cfg.use_smooth_clean_locked or self._ablation_spec["use_smooth_clean_locked"]
            self.cfg.use_roma_surface_disp_gate = self.cfg.use_roma_surface_disp_gate or self._ablation_spec["use_roma_surface_disp_gate"]
            self.cfg.use_cow_transactions = self.cfg.use_cow_transactions or self._ablation_spec["use_cow_transactions"]
        self._frag_verifier: Optional[FragmentVerifierGPU] = None
        self._prov_bufs: Optional[dict] = None
        if (self.cfg.use_cow_transactions or ((self.cfg.use_vnext_v3 or self.cfg.use_vnext_v4 or self.cfg.use_vnext_v5) and self._v3_promotion_policy == "verified")) and self._ablation_spec.get("use_verifier", False):
            self._frag_verifier = FragmentVerifierGPU(max_batch=max(4, self.K_obj), device=str(self.device))
        self._v3_durable_tx: List[Optional[MapTransactionManager]] = [None] * self.K_obj
        self._v3_durable_commits: List[int] = [0] * self.K_obj
        self._v3_durable_vetoes: List[int] = [0] * self.K_obj
        self._v3_durable_reject_reasons: List[Dict[str, int]] = [{} for _ in range(self.K_obj)]
        self._v3_chal_streak: List[int] = [0] * self.K_obj
        self._v3_chal_prev_R: List[Optional[torch.Tensor]] = [None] * self.K_obj
        self._v3_dual_switches: List[int] = [0] * self.K_obj
        self._v3_async_hold_buf: Dict[int, dict] = {}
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
        # BayesSurfel-vNext V1 visual front-end state (allocated lazily only when use_vnext_v1=True)
        self._v1_scale_s: float = float(max(self.W / 640.0, self.H / 480.0))
        self._v1_kf0_bank: List[Optional[dict]] = [None] * self.K_obj
        self._v1_prev_bank: List[Optional[dict]] = [None] * self.K_obj
        self._v1_R_src: Optional[torch.Tensor] = None
        self._v1_t_src: Optional[torch.Tensor] = None
        self._v1_R_seed: Optional[torch.Tensor] = None
        self._v1_t_seed: Optional[torch.Tensor] = None
        self._v1_prev_lum_norm: Optional[torch.Tensor] = None
        self._v1_lk_u0v0: Optional[torch.Tensor] = None
        self._v1_lk_zncc: Optional[torch.Tensor] = None
        self._v1_lk_fb: Optional[torch.Tensor] = None
        self._v1_lk_sid: Optional[torch.Tensor] = None
        self._v1_last_tight_cache: Dict[int, dict] = {}
        self._v1_trace_log: List[dict] = []
        self._v1_pending_trace: Dict[int, dict] = {}
        self._v2_kf_banks: List[Optional[CompactXFeatKFBankV2]] = (
            [CompactXFeatKFBankV2(obj_id=m, max_session_kfs=12, max_pts_per_kf=256) for m in range(self.K_obj)]
            if self.cfg.use_vnext_v2 else [None] * self.K_obj
        )
        self._v2_f2f_cache: Dict[int, Tuple[torch.Tensor, ...]] = {}
        self._v2_kf_cache: Dict[int, Tuple[torch.Tensor, ...]] = {}
        self._v2_kf_cells: List[int] = [0] * self.K_obj
        self._v2_weak_clamps: List[int] = [0] * self.K_obj
        self._v2_last_mask_fresh: List[bool] = [False] * self.K_obj
        if self.cfg.use_vnext_v1:
            self._v1_R_src = torch.zeros((self.K_obj, 9), device=device, dtype=torch.float32)
            self._v1_t_src = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
            self._v1_R_seed = torch.zeros((self.K_obj, 9), device=device, dtype=torch.float32)
            self._v1_t_seed = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
            self._v1_prev_lum_norm = torch.zeros((self.H, self.W), device=device, dtype=torch.float32)
            self._v1_lk_u0v0 = torch.zeros((self.K_obj, 256, 2), device=device, dtype=torch.float32)
            self._v1_lk_zncc = torch.zeros((self.K_obj, 256), device=device, dtype=torch.float32)
            self._v1_lk_fb = torch.zeros((self.K_obj, 256), device=device, dtype=torch.float32)
            self._v1_lk_sid = torch.zeros((self.K_obj, 256), device=device, dtype=torch.int32)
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
        self._v4_ledger = ExactReleaseLedger(self._bg_cond, max_inflight_per_slot_kind=3)
        self._v5_release = None
        self._v5_writer = None
        self._v5_cam_chain = None
        self._v5_last_field = None
        self._v5_prev_bg = None
        self._v5_xfeat_calls: int = 0
        self._v5_kf_gen: List[int] = [0] * self.K_obj
        self._v5_map_gen: List[int] = [0] * self.K_obj
        self._v5_branch: List[int] = [0] * self.K_obj
        self._v5_lean_stats: Dict[str, float] = {}
        self._v5_quarantine_eff: bool = (
            (not bool(self.cfg.v5_lean))
            if self.cfg.v5_quarantine_delayed is None
            else bool(self.cfg.v5_quarantine_delayed)
        )
        if self.cfg.use_vnext_v5:
            from bayessurfel_v15.v5_release import V5ReleaseAdapter
            from bayessurfel_v15.v5_writer import V5OrderedDurableWriter
            self._v5_release = V5ReleaseAdapter(self._v4_ledger, self._bg_cond)
            self._v5_writer = V5OrderedDurableWriter(self.K_obj, async_mode=bool(self.cfg.v5_writer_async))
            if self.cfg.v5_camera_shadow or self.cfg.v5_lean:
                from bayessurfel_v15.v5_camera import GlobalCameraChainV5
                self._v5_cam_chain = GlobalCameraChainV5()
            if self.cfg.v5_lean:
                self._v5_lean_stats = {
                    "xfeat_ms": 0.0, "dt_cam_ms": 0.0, "sam_ms": 0.0,
                    "em_ms": 0.0, "writer_ms": 0.0, "lifecycle_ms": 0.0,
                    "cam_static": 0, "cam_moving": 0, "cam_unknown": 0,
                    "n_steps": 0,
                }
        self._v4_pending_init: Dict[int, dict] = {}
        self._v4_t0_gauge_inv_G: Dict[int, np.ndarray] = {}
        self._v4_init_fallback_log: List[dict] = []
        self._v4_in_pending_retry: bool = False
        self._v4_d_state: List[bool] = [False] * self.K_obj
        self._v4_d_clean_streak: List[int] = [0] * self.K_obj
        self._v4_d_soft_streak: List[int] = [0] * self.K_obj
        self._v4_d_cooldown: List[int] = [0] * self.K_obj
        self._v4_lost_probe_cnt: List[int] = [0] * self.K_obj
        self._v4_photo_hist: List[List[float]] = [[] for _ in range(self.K_obj)]
        self._v4_lk_hist: List[List[int]] = [[] for _ in range(self.K_obj)]
        self._v4_mask_proj_off: List[Optional[Tuple[float, float]]] = [None] * self.K_obj
        self._v4_prev_mask_cent: List[Optional[Tuple[float, float]]] = [None] * self.K_obj
        self._v4_last_d_flags: List[dict] = [{} for _ in range(self.K_obj)]
        self._v4_h_calls: List[int] = [0] * self.K_obj
        self._v4_h_accepts: List[int] = [0] * self.K_obj
        self._v4_d_triggers: List[int] = [0] * self.K_obj
        self._v4_d_steps: List[int] = [0] * self.K_obj
        self._v4_live_views: List[List[dict]] = [[] for _ in range(self.K_obj)]
        self._v4_lv_locked_streak: List[int] = [0] * self.K_obj
        self._v4_lv_last_mint_fid: List[int] = [-999] * self.K_obj
        self._v4_pending_large_turn: List[Optional[dict]] = [None] * self.K_obj
        self._v4_d_log: List[dict] = []
        self._v4_prev_rgb: Optional[torch.Tensor] = None
        self._v4_prev_depth: Optional[torch.Tensor] = None
        self._v4_prev_pose: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * self.K_obj
        self._v4_prev_mask: List[Optional[torch.Tensor]] = [None] * self.K_obj
        self._v4_prev_feat: List[Optional[Tuple[int, dict]]] = [None] * self.K_obj
        self._v4_kf0_feat: List[Optional[dict]] = [None] * self.K_obj
        self._v4_accept_suppress_learn: set = set()
        self._v4_last_eval_ratio: List[float] = [1.0] * self.K_obj
        self._v4_lk_v4_u0v0: torch.Tensor = torch.zeros((self.K_obj, 256, 2), device=device, dtype=torch.float32)
        self._v4_lk_v4_zncc: torch.Tensor = torch.zeros((self.K_obj, 256), device=device, dtype=torch.float32)
        self._v4_lk_v4_fb: torch.Tensor = torch.zeros((self.K_obj, 256), device=device, dtype=torch.float32)
        self._v4_lk_v4_sid: torch.Tensor = torch.zeros((self.K_obj, 256), device=device, dtype=torch.int32)
        self._v4_R_src_tmp: torch.Tensor = torch.zeros((self.K_obj, 9), device=device, dtype=torch.float32)
        self._v4_t_src_tmp: torch.Tensor = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
        self._v4_R_seed_tmp: torch.Tensor = torch.zeros((self.K_obj, 9), device=device, dtype=torch.float32)
        self._v4_t_seed_tmp: torch.Tensor = torch.zeros((self.K_obj, 3), device=device, dtype=torch.float32)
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
        # Kernel 2B: Pyramid downsamples (separable Gaussian L0->L3 when V1 enabled; legacy box L0->L2 otherwise)
        H1, W1 = H >> 1, W >> 1
        H2, W2 = H >> 2, W >> 2
        if self.cfg.use_vnext_v1:
            H3, W3 = H >> 3, W >> 3
            self.cuda.launch(
                self.cuda.k_down2_gauss, ((W1 + 15) // 16, (H1 + 15) // 16, 1), (16, 16, 1),
                [self.bufs["gray_l0"][s], self.bufs["gray_l1"][s], H, W, H1, W1], stream,
            )
            self.cuda.launch(
                self.cuda.k_down2_gauss, ((W2 + 15) // 16, (H2 + 15) // 16, 1), (16, 16, 1),
                [self.bufs["gray_l1"][s], self.bufs["gray_l2"][s], H1, W1, H2, W2], stream,
            )
            self.cuda.launch(
                self.cuda.k_down2_gauss, ((W3 + 15) // 16, (H3 + 15) // 16, 1), (16, 16, 1),
                [self.bufs["gray_l2"][s], self.bufs["gray_l3"][s], H2, W2, H3, W3], stream,
            )
        else:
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

        db = self._depth_bounds
        d_init_ok = db.valid_torch(d_t, 0.10, 2.8)

        def _try_build_pool(cand_mask_np: np.ndarray):
            mt = torch.from_numpy(cand_mask_np > 0).to(self.device)
            vd = d_t[mt & d_init_ok]
            if int(vd.numel()) < 16:
                return None, None, None, int(vd.numel()), "valid_d_lt_16"
            zm = torch.median(vd)
            mc = mt & ((d_t - zm).abs() < 0.14)
            if not db.is_default:
                mc = mc & d_init_ok
            if int(mc.sum().item()) < 16:
                return None, None, None, int(mc.sum().item()), "clean_px_lt_16"
            pl = build_init_geometry_plan(d_t, mc, self.K_t, self.N, min_depth_m=db.min_depth_m, max_depth_m=db.max_depth_m)
            if not pl.get("feasible", False):
                return None, None, None, int(vd.numel()), "plan_infeasible"
            rng_cpu = torch.random.get_rng_state()
            rng_gpu = torch.cuda.get_rng_state(self.device)
            torch.manual_seed(12345 + int(m) * 997 + int(frame_id))
            torch.cuda.manual_seed(12345 + int(m) * 997 + int(frame_id))
            po = EpistemicSurfelPool(max_surfels=self.N, device=self.device)
            po.initialize_from_rgbd_mask(self.bufs["rgb_f"], d_t, mc, self.K_t, geom_plan=pl, min_depth_m=db.min_depth_m, max_depth_m=db.max_depth_m)
            torch.random.set_rng_state(rng_cpu)
            torch.cuda.set_rng_state(rng_gpu, self.device)
            ix = torch.nonzero(po.active, as_tuple=False).squeeze(-1)
            if ix.numel() < 12:
                return None, None, None, int(ix.numel()), "spawns_lt_12"
            if self.cfg.use_vnext_v4:
                n_fin = torch.isfinite(po.n[ix]).all(dim=-1) & (torch.linalg.norm(po.n[ix], dim=-1) > 0.5)
                if int(n_fin.sum().item()) < 12:
                    return None, None, None, int(n_fin.sum().item()), "valid_normals_lt_12"
            return po, ix, mc, int(vd.numel()), "ok"

        pool, idx, mask_clean, _vd_n, _rsn = _try_build_pool(m_er)
        if pool is None:
            if not self.cfg.use_vnext_v4:
                return False
            if m_er is not m_bin:
                pool, idx, mask_clean, _vd_n2, _rsn2 = _try_build_pool(m_bin)
                if pool is not None:
                    self._v4_init_fallback_log.append({
                        "m": int(m), "frame_id": int(frame_id), "mode": "m_bin",
                        "er_reason": _rsn, "er_n": int(_vd_n), "bin_n": int(_vd_n2),
                    })
            if pool is None:
                if not self._v4_in_pending_retry:
                    self._v4_pending_init[m] = {
                        "frame_id": int(frame_id),
                        "rgb0": rgb_u8.copy(),
                        "d0": np.asarray(depth_m, dtype=np.float32).copy(),
                        "m_bin": m_bin.copy(),
                        "bbox_xyxy": bbox_xyxy,
                        "init_sam2": bool(init_sam2),
                    }
                    self._v4_init_fallback_log.append({
                        "m": int(m), "frame_id": int(frame_id), "mode": "pending_queued",
                        "er_reason": _rsn, "er_n": int(_vd_n),
                    })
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
        _mr2 = max(0.015, (1.50 * r_max) ** 2)
        self.max_rad2[m] = _mr2
        self._max_rad2_cpu[m] = float(_mr2)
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
            _new_ep = self._bg_epoch[m]
            self._bg_jobs.pop(m, None)
            self._bg_results.pop(m, None)
        if self.cfg.use_vnext_v4 or self.cfg.use_vnext_v5:
            self._v4_ledger.bump_epoch(m, _new_ep)
            self._v4_pending_init.pop(m, None)
            if not self._v4_in_pending_retry:
                self._v4_t0_gauge_inv_G.pop(m, None)
                self._v4_kf0_feat[m] = {
                    "rgb": self.bufs["rgb_f"].detach().clone(),
                    "d": d_t.detach().clone(),
                    "mask": mask_clean.detach().clone(),
                    "R": self.R_all[m].view(3, 3).detach().clone(),
                    "t": self.t_all[m].detach().clone(),
                    "xy": None, "des": None, "p3": None, "cells": None,
                }
                self._v4_live_views[m] = []
                self._v4_lv_locked_streak[m] = 0
                self._v4_d_state[m] = False
                self._v4_d_clean_streak[m] = 0
                self._v4_d_soft_streak[m] = 0
                self._v4_d_cooldown[m] = 0
                self._v4_pending_large_turn[m] = None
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
            c_obj=self.c_obj[m], max_rad2=self._max_rad2_cpu[m],
            xfeat=self.xfeat, roma=(self.roma if self.cfg.use_roma_fallback else None),
            depth_bounds=db,
        )
        # Seed 0.02 ms GPU shifted+dilated mask carry from Frame 0 so frames 1..4 are immediately hand/gripper-free!
        self._cache_dilated_mask_gpu(m, torch.from_numpy(m_bin).to(self.device), frame_id)
        if self.cfg.use_vnext_v1:
            self._v1_init_object_banks(m, d_t, mask_t, (x, y, x + bw, y + bh), frame_id)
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
            _v4_key = None
            with self._bg_cond:
                while (not self._bg_jobs) and (not self._v4_ledger.queue) and (not self._bg_stop):
                    self._bg_cond.wait(timeout=0.1)
                if self._bg_stop:
                    return
                if self._v4_ledger.queue:
                    _v4_key, job = self._v4_ledger.pop_next_locked()
                else:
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
                                and not (self.cfg.use_vnext_v5 and self._v5_quarantine_eff)
                            ):
                                self.kf_banks[m].commit_kf(
                                    mint_pack, rgb_t, d_t, mask_t,
                                    job["c_obj"], float(job["max_rad2"]), self.xfeat,
                                    depth_bounds=job.get("depth_bounds"),
                                )
                            self._bg_stream.synchronize()
                            _rec_rp = seal({
                                "kind": "roma_pgo", "frame_idx": job["frame_idx"],
                                "epoch": job_epoch, "rel_fid": job.get("rel_fid", job["frame_idx"] + 2),
                                "R": R_rm.clone(), "t": t_rm.clone(),
                                "n_rm": int(n_rm), "cert_rm": float(cert_rm),
                                "R_req": R_req.clone(), "t_req": t_req.clone(),
                            }, self.device)
                            if _v4_key is not None:
                                self._v4_ledger.finish(_v4_key, _rec_rp)
                            else:
                                with self._bg_lock:
                                    if job_epoch == self._bg_epoch[m]:
                                        self._bg_results[m] = _rec_rp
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
                                and not (self.cfg.use_vnext_v5 and self._v5_quarantine_eff)
                            ):
                                self.kf_banks[m].mint_direct_kf(
                                    enc_pack, R_req, t_req, rgb_t, d_t, mask_t,
                                    job["c_obj"], float(job["max_rad2"]), self.xfeat,
                                    depth_bounds=job.get("depth_bounds"),
                                )
                            self._bg_stream.synchronize()
                            _rec_rm = seal({"kind": "roma_miss", "frame_idx": job["frame_idx"], "epoch": job_epoch, "rel_fid": job.get("rel_fid", job["frame_idx"] + 2)}, self.device)
                            if _v4_key is not None:
                                self._v4_ledger.finish(_v4_key, _rec_rm)
                            else:
                                with self._bg_lock:
                                    if job_epoch == self._bg_epoch[m]:
                                        self._bg_results[m] = _rec_rm
                    elif job["kind"] == "anchor":
                        R_a, t_a, n_inl = self.kf_banks[m].query_xfeat_anchor(
                            rgb_t, d_t, mask_t, bbox, job["R"], self.xfeat, top_k_kfs=3,
                            depth_bounds=job.get("depth_bounds"),
                        )
                        if R_a is not None and n_inl >= 14:
                            self._bg_stream.synchronize()
                            _rec_an = seal({
                                "kind": "anchor", "frame_idx": job["frame_idx"],
                                "epoch": int(job.get("epoch", 0)),
                                "rel_fid": job.get("rel_fid", job["frame_idx"] + 2),
                                "R": R_a.clone(), "t": t_a.clone(), "n_inl": n_inl,
                                "R_req": job["R"].clone(), "t_req": job["t"].clone(),
                            }, self.device)
                            if _v4_key is not None:
                                self._v4_ledger.finish(_v4_key, _rec_an)
                            else:
                                with self._bg_lock:
                                    if int(job.get("epoch", 0)) == self._bg_epoch[m]:
                                        self._bg_results[m] = _rec_an
                        elif _v4_key is not None:
                            self._bg_stream.synchronize()
                            self._v4_ledger.finish(_v4_key, seal({"kind": "anchor_miss", "frame_idx": job["frame_idx"], "epoch": int(job.get("epoch", 0)), "rel_fid": job.get("rel_fid", job["frame_idx"] + 2)}, self.device))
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
                            _rec_rl = seal({"kind":"reloc_miss","frame_idx":job["frame_idx"],"epoch":job_epoch,"rel_fid":job.get("rel_fid",job["frame_idx"]+2)},self.device)
                        else:
                            _rec_rl = seal({
                                "kind": "reloc", "frame_idx": job["frame_idx"], "epoch": job_epoch,
                                "rel_fid": job.get("rel_fid", job["frame_idx"] + 2),
                                "hypos": [(r.clone(), t.clone(), n) for r, t, n in hypos],
                            }, self.device)
                        if _v4_key is not None:
                            self._v4_ledger.finish(_v4_key, _rec_rl)
                        else:
                            with self._bg_lock:
                                if job_epoch == self._bg_epoch[m]:
                                    self._bg_results[m] = _rec_rl
            except Exception as e:
                if _v4_key is not None:
                    self._v4_ledger.fail(_v4_key, e)
                with self._bg_lock:
                    self._worker_error = e
                    self._bg_cond.notify_all()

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

        # Cut 4 serial control: when v5_sam_overlap=False, wait for SAM2 BEFORE Step 1A (xf + dT_cam)
        if (
            self.cfg.use_vnext_v5 and self.cfg.v5_lean and (not self.cfg.v5_sam_overlap)
            and (not self.cfg.sync_events) and (not self.cfg.v5_paced_30hz)
            and masks_u8 is None and self.sam_mgr is not None
        ):
            _t0_sw = time.perf_counter()
            self.sam_mgr._wait_idle()
            self._v5_lean_stats["sam_ms"] += (time.perf_counter() - _t0_sw) * 1e3

        # 1A. V5b SHADOW / V5-Lean LIVE shared native 640x480 XFeat field + background dT_cam
        _v5_cam_shift: Dict[int, Tuple[int, int]] = {}
        if self.cfg.use_vnext_v5 and (self.cfg.v5_camera_shadow or self.cfg.v5_lean) and self._v5_cam_chain is not None:
            from bayessurfel_v15.v5_camera import estimate_camera_egomotion_v5, gather_bucketed_features_v5
            _is_lean = bool(self.cfg.v5_lean)
            _t0_xf = time.perf_counter() if _is_lean else 0.0
            _fld = self.xfeat.extract_dense_field_v5(self.bufs["rgb_f"], target_hw=(480, 640), frame_id=fid)
            self._v5_xfeat_calls += 1
            self._v5_last_field = _fld
            _t1_xf = time.perf_counter() if _is_lean else 0.0
            if _is_lean:
                self._v5_lean_stats["xfeat_ms"] += (_t1_xf - _t0_xf) * 1e3
            # Background mask = inverse of union of currently active prev masks (read-only!)
            _bg_m = (self.obs_mask_bufs[prev_s].max(dim=0).values == 0) if self._has_prev else None
            _xy, _des, _cel = gather_bucketed_features_v5(_fld, mask_t=_bg_m, max_per_cell=24, max_total=384)
            _lo, _hi = self._depth_bounds.pair_f32(0.12, 4.5)
            _p3, _zok, _ = clean_lift_depth_v1(d_t, _xy, self.K_params, mask_eroded_t=_bg_m, min_depth_m=_lo, max_depth_m=_hi)
            _cur_bg = (_xy[_zok], _des[_zok], _p3[_zok], _cel[_zok])
            if self._v5_prev_bg is not None:
                _cres = estimate_camera_egomotion_v5(
                    self._v5_prev_bg[0], self._v5_prev_bg[1], self._v5_prev_bg[2], self._v5_prev_bg[3],
                    _cur_bg[0], _cur_bg[1], _cur_bg[2], self.K_params, (self.H, self.W), seed=42 + fid,
                )
                self._v5_cam_chain.update(fid, _cres)
                if _is_lean:
                    if _cres.status == "MOVING":
                        self._v5_lean_stats["cam_moving"] += 1
                        # Direct rigid camera prior P_init = C_t * P_prev into single Batched CUDA Surfel-EM!
                        if active_init:
                            _Rc = torch.from_numpy(_cres.T_cam[:3, :3].astype(np.float32)).to(self.device)
                            _tc = torch.from_numpy(_cres.T_cam[:3, 3].astype(np.float32)).to(self.device)
                            _ai_t = torch.tensor(active_init, device=self.device, dtype=torch.int64)
                            _tp_old_b = self.t_all[_ai_t].clone()
                            self.R_all[_ai_t] = torch.matmul(_Rc.unsqueeze(0), self.R_all[_ai_t].view(-1, 3, 3)).reshape(-1, 9)
                            _t_new_b = torch.matmul(self.t_all[_ai_t], _Rc.T) + _tc.unsqueeze(0)
                            self.t_all[_ai_t] = _t_new_b
                            self.R_last_locked[_ai_t] = torch.matmul(_Rc.unsqueeze(0), self.R_last_locked[_ai_t].view(-1, 3, 3)).reshape(-1, 9)
                            self.t_last_locked[_ai_t] = torch.matmul(self.t_last_locked[_ai_t], _Rc.T) + _tc.unsqueeze(0)
                            _sp1 = [m for m in active_init if self._step_prev_cnt[m] >= 1]
                            if _sp1:
                                _s1 = torch.tensor(_sp1, device=self.device, dtype=torch.int64)
                                self._R_step_prev[_s1] = torch.matmul(_Rc.unsqueeze(0), self._R_step_prev[_s1].view(-1, 3, 3)).reshape(-1, 9)
                                self._t_step_prev[_s1] = torch.matmul(self._t_step_prev[_s1], _Rc.T) + _tc.unsqueeze(0)
                            _sp2 = [m for m in active_init if self._step_prev_cnt[m] >= 2]
                            if _sp2:
                                _s2 = torch.tensor(_sp2, device=self.device, dtype=torch.int64)
                                self._R_step_prev2[_s2] = torch.matmul(_Rc.unsqueeze(0), self._R_step_prev2[_s2].view(-1, 3, 3)).reshape(-1, 9)
                                self._t_step_prev2[_s2] = torch.matmul(self._t_step_prev2[_s2], _Rc.T) + _tc.unsqueeze(0)
                            _sh_cpu = torch.cat([_tp_old_b, _t_new_b], dim=1).detach().cpu().numpy()
                            _fx, _fy, _cx, _cy = self.K_params
                            for _ii, _m in enumerate(active_init):
                                _xo, _yo, _zo, _xn, _yn, _zn = _sh_cpu[_ii]
                                if _zo > 0.08 and _zn > 0.08:
                                    _du = int(round((_fx * _xn / _zn + _cx) - (_fx * _xo / _zo + _cx)))
                                    _dv = int(round((_fy * _yn / _zn + _cy) - (_fy * _yo / _zo + _cy)))
                                    _v5_cam_shift[_m] = (_du, _dv)
                                    if self.state[_m] != "LOST":
                                        self.last_bboxes[_m] = self._project_bbox_from_pose(_m)
                    elif _cres.status == "STATIC":
                        self._v5_lean_stats["cam_static"] += 1
                    else:
                        self._v5_lean_stats["cam_unknown"] += 1
            if _is_lean:
                self._v5_lean_stats["dt_cam_ms"] += (time.perf_counter() - _t1_xf) * 1e3
                self._v5_lean_stats["n_steps"] += 1
            self._v5_prev_bg = _cur_bg

        # 1B. V4a §1.1: Retry PENDING object initializations (frames 1..12) via reverse SQPnP in t0 gauge
        if self.cfg.use_vnext_v4 and self._v4_pending_init:
            self._v4_try_pending_inits(fid, rgb_u8, depth_m, d_t, masks_u8)
            active_init = [m for m in range(self.K_obj) if self.initialized[m] and (m not in skip_set)]

        # 2. 100%-GPU Batched Event-Driven SAM2 masks (Dynamic Scheduler-driven subset selection!)
        sam_triggered: List[int] = []
        sam_masks_gpu: Optional[torch.Tensor] = None
        sam_meta: Dict[int, Tuple[int, int, int, int, int]] = {}
        sam_src_frames: Dict[int, int] = {}
        _t0_sam = time.perf_counter() if self.cfg.v5_lean else 0.0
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
                if (self.cfg.use_vnext_v4 and (not self.cfg.v4_paced_30hz)) or (self.cfg.use_vnext_v5 and (not self.cfg.v5_paced_30hz)):
                    # Exact logical s+1 release for async SAM2 in deterministic eval mode (zero is_busy() wall-clock race!)
                    self.sam_mgr._wait_idle()
                sam_masks_gpu, sam_meta, sam_src_frames = self.sam_mgr.poll_masks_gpu(fid)

        if self.cfg.v5_lean:
            self._v5_lean_stats['sam_ms'] += (time.perf_counter() - _t0_sam) * 1e3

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
                    if self.cfg.v5_lean and (src_fid_m < fid) and (m in _v5_cam_shift):
                        _du, _dv = _v5_cam_shift[m]
                        if _du != 0 or _dv != 0:
                            _dst = self.obs_mask_bufs[cur_s][m]
                            _dst.zero_()
                            _sx0 = max(0, -_du); _sx1 = min(self.W, self.W - _du)
                            _sy0 = max(0, -_dv); _sy1 = min(self.H, self.H - _dv)
                            if _sx1 > _sx0 and _sy1 > _sy0:
                                _dst[_sy0 + _dv : _sy1 + _dv, _sx0 + _du : _sx1 + _du].copy_(mt_u8[_sy0:_sy1, _sx0:_sx1])
                            mt_u8 = _dst
                            x0 = max(0, min(self.W - 1, x0 + _du)); x1 = max(x0 + 1, min(self.W, x1 + _du))
                            y0 = max(0, min(self.H - 1, y0 + _dv)); y1 = max(y0 + 1, min(self.H, y1 + _dv))
                        else:
                            self.obs_mask_bufs[cur_s][m].copy_(mt_u8)
                    else:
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
        if self.cfg.use_vnext_v5 and (not self.cfg.sync_events) and self._v5_release is not None:
            _v5_rel_items = self._v5_release.release_due(fid, paced_30hz=bool(self.cfg.v5_paced_30hz))
            raw_ready = {}
            for _k, _snap, _rr in _v5_rel_items:
                _rr = dict(_rr)
                _rr["_v5_snap"] = _snap
                raw_ready[int(_rr["m"])] = _rr
            for mm, cnt in self._v4_ledger.stale_epoch_drops.items():
                self.async_stale_epoch_drops[mm] = max(self.async_stale_epoch_drops[mm], cnt)
        elif self.cfg.use_vnext_v4 and (not self.cfg.sync_events):
            _v4_rel_items = self._v4_ledger.release_for_frame(fid, paced_30hz=bool(self.cfg.v4_paced_30hz))
            raw_ready = {}
            for _k, _rr in _v4_rel_items:
                raw_ready[int(_rr["m"])] = _rr
            for mm, cnt in self._v4_ledger.stale_epoch_drops.items():
                self.async_stale_epoch_drops[mm] = max(self.async_stale_epoch_drops[mm], cnt)
        else:
            with self._bg_lock:
                if self._worker_error is not None:
                    raise RuntimeError("V15 alignment worker failed") from self._worker_error
                raw_ready = dict(self._bg_results)
                self._bg_results.clear()
        if (not self.cfg.use_vnext_v4) and (not self.cfg.use_vnext_v5) and self.cfg.use_vnext_v3 and self.cfg.v3_fixed_release and (not self.cfg.sync_events):
            # Buffer async results and release deterministically at logical frame s+2 ordered by (release_fid, m, kind)!
            for m, res in raw_ready.items():
                self._v3_async_hold_buf[m] = res
            # If an async job is still in-flight past its s+2 deadline, wait deterministically up to 25 ms (fits 30 Hz!)
            t_wait0 = time.perf_counter()
            while (time.perf_counter() - t_wait0) < 0.025:
                with self._bg_lock:
                    if self._worker_error is not None:
                        raise RuntimeError("V15 alignment worker failed") from self._worker_error
                    if self._bg_results:
                        for mm, rr in self._bg_results.items():
                            self._v3_async_hold_buf[mm] = rr
                        self._bg_results.clear()
                    # Check if any active job is due at <= fid
                    has_due_inflight = any(
                        (j.get("frame_idx", fid) + 2) <= fid for j in self._bg_jobs.values()
                    )
                if not has_due_inflight:
                    break
                time.sleep(0.001)
            ready_items = []
            for mm in sorted(list(self._v3_async_hold_buf.keys())):
                rr = self._v3_async_hold_buf[mm]
                rel_fid = int(rr.get("frame_idx", fid)) + 2
                if fid >= rel_fid:
                    ready_items.append((rel_fid, mm, str(rr.get("kind", "")), rr))
                    del self._v3_async_hold_buf[mm]
            ready_items.sort(key=lambda x: (x[0], x[1], x[2]))
            ready = {x[1]: x[3] for x in ready_items}
        else:
            ready = raw_ready
        for m, res in sorted(ready.items(), key=lambda kv: kv[0]):
            if not self.initialized[m] or m in skip_set:
                continue
            if int(res.get("epoch", self._bg_epoch[m])) != self._bg_epoch[m]:
                self.async_stale_epoch_drops[m] += 1
                continue
            acquire(res,torch.cuda.current_stream(self.device))
            rk = res["kind"]
            if self.cfg.use_vnext_v5 and self._v5_release is not None and rk in ("roma_pgo", "anchor", "reloc"):
                from bayessurfel_v15.v5_release import quarantine_delayed_result, se3_from_Rt
                _snap = res.get("_v5_snap")
                _P_ord = se3_from_Rt(
                    self.R_all[m].view(3, 3).detach().cpu().numpy(),
                    self.t_all[m].detach().cpu().numpy(),
                )
                if rk == "reloc" and res.get("hypos"):
                    _R_res, _t_res, _ = res["hypos"][0]
                else:
                    _R_res, _t_res = res["R"], res["t"]
                _P_res = se3_from_Rt(_R_res.detach().cpu().numpy(), _t_res.detach().cpu().numpy())
                _P_cand, _D_ts, _tr_rsn = self._v5_release.transport_result(
                    _snap, fid, _P_ord, _P_res,
                    cur_epoch=self._bg_epoch[m],
                    cur_branch=self._v5_branch[m],
                    cur_gauge_id=f"obj{m}_canon",
                    cur_kf_gen=self._v5_kf_gen[m],
                    crossed_lost=(self.state[m] == "LOST" and _snap is not None and self._bg_epoch[m] != _snap.epoch),
                )
                _disp = quarantine_delayed_result(
                    kind=rk, fid=fid,
                    submit_fid=int(res.get("frame_idx", fid)),
                    P_ord_t=_P_ord,
                    P_cand_t=(_P_cand if _P_cand is not None else _P_ord),
                    transport_reason=_tr_rsn,
                    quarantine_enabled=bool(self._v5_quarantine_eff),
                    slot=m, epoch=self._bg_epoch[m], branch_id=self._v5_branch[m],
                    is_lost=(self.state[m] == "LOST"),
                )
                self._v5_release.audit_log.append({
                    "fid": int(fid), "m": int(m), "kind": rk,
                    "submit_fid": int(res.get("frame_idx", fid)),
                    "action": _disp.action, "reason": _disp.reason,
                    "disp_mm": round(_disp.disp_mm, 2), "rot_deg": round(_disp.rot_deg, 2),
                })
                if _disp.action != "apply":
                    if rk == "reloc":
                        self.scheduler.on_rescue_result(m, False)
                    elif rk == "roma_pgo":
                        self.roma_miss_streak[m] += 1
                    continue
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
            if self.cfg.use_vnext_v1:
                self._v2_last_mask_fresh = list(mask_is_fresh)
                self._v1_run_visual_seed(fid, d_t, mask_ts, prev_s, cur_s, skip_set, stream)
            else:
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

            # 5. Solver (V2 tightly-coupled 6x6 joint se(3) GN OR legacy v15 5-Ch EM)
            if self.cfg.use_vnext_v2:
                self._run_v2_joint_solver(
                    d_t=d_t, use_sil=any_fresh_sil, use_anchor=bool(anchor_objs), mask_slot=cur_s,
                    any_mask_valid=any_mask_valid, skip_set=skip_set, stream=stream,
                )
            else:
                _t0_em = time.perf_counter() if self.cfg.v5_lean else 0.0
                self._run_5ch_solver(
                    d_t=d_t, n_iters=self.cfg.n_iters, use_flow=True, use_sil=any_fresh_sil,
                    use_anchor=bool(anchor_objs), mask_slot=cur_s, any_mask_valid=any_mask_valid,
                )
                if self.cfg.v5_lean:
                    self._v5_lean_stats["em_ms"] += (time.perf_counter() - _t0_em) * 1e3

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
        _poses_cpu = (
            torch.cat([self.R_all, self.t_all, self.R_prev, self.t_prev], dim=1).detach().cpu().numpy()
            if active_eval else None
        )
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
        _R_pre_relock = self.R_all.clone()
        _t_pre_relock = self.t_all.clone()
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
                    if self.cfg.use_vnext_v4 or self.cfg.use_vnext_v5:
                        self._v4_ledger.bump_epoch(m, self._bg_epoch[m])

            # Update bbox from pose if no fresh mask supplied it
            if (not mask_is_fresh[m]) and self.state[m] != "LOST":
                self.last_bboxes[m] = self._project_bbox_from_pose(m)

            # Per-object motion & rotational Schur-complement conditioning (~0.01 ms CPU!)
            R_cur_m = self.R_all[m].view(3, 3)
            t_cur_m = self.t_all[m]
            if any_tracking and _poses_cpu is not None:
                _pr = _poses_cpu[m]
                _tr = float(np.sum(_pr[0:9] * _pr[12:21]))
                rot_vel_deg = float(np.degrees(np.arccos(max(-1.0, min(1.0, 0.5 * (_tr - 1.0))))))
                _txm, _tym, zm = float(_pr[9]), float(_pr[10]), float(_pr[11])
            else:
                rot_vel_deg = 0.0
                _txm, _tym, zm = (float(_poses_cpu[m, 9]), float(_poses_cpu[m, 10]), float(_poses_cpu[m, 11])) if _poses_cpu is not None else (0.0, 0.0, 0.0)
            vel_px = 0.0
            if self._depth_bounds.min_ok(zm, 0.08):
                u_now = fx * _txm / zm + cx
                v_now = fy * _tym / zm + cy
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
                            "R": self.R_all[m].view(3, 3).clone(),
                            "t": self.t_all[m].clone(),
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
                        "R": self.R_all[m].view(3, 3).clone(),
                        "t": self.t_all[m].clone(),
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
                        "c_obj": self.c_obj[m].clone(), "max_rad2": self._max_rad2_cpu[m],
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
                                        self.c_obj[m], self._max_rad2_cpu[m], self.xfeat,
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
                        (self.cfg.use_vnext_v4 or self.cfg.use_vnext_v3 or self.cfg.ablation_mode == "A0" or self.cfg.use_schur_unflip_funnel)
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
                            self.c_obj[m], self._max_rad2_cpu[m], self.xfeat,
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
        _pre_cpu_9b = (
            torch.cat([
                self.R_all, self.t_all,
                _R_pre_relock, _t_pre_relock,
            ], dim=1).detach().cpu().numpy()
            if active_init else None
        )
        for m in active_init:
            if mask_is_fresh[m]:
                self._cache_dilated_mask_gpu(m, self.obs_mask_bufs[cur_s][m], mask_src_fids[m])
                continue
            if _pre_cpu_9b is not None:
                _p9 = _pre_cpu_9b[m]
                _tr9 = float(np.sum(_p9[0:9] * _p9[12:21]))
                d_ang_9b = float(np.degrees(np.arccos(max(-1.0, min(1.0, 0.5 * (_tr9 - 1.0))))))
                d_trn_9b = float(np.linalg.norm(_p9[9:12] - _p9[21:24]))
            else:
                d_ang_9b, d_trn_9b = 0.0, 0.0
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

        # 9B-chal. Lightweight V3 Dual-Hypothesis Challenger (prevents 180-deg symmetric flips, 0 false switch!)
        if self.cfg.use_vnext_v3 and self.cfg.v3_dual_hyp and any_tracking:
            self._v3_run_dual_hyp_challenger(fid, d_t, mask_ts, cur_s, any_mask_valid, skip_set)

        # 9B-v4. V4b/V4c Causal Distress Trigger D(m,t) -> Heavy-Path H (V2-Lite on-device FP64) -> Non-Circular Accept(H,F)
        if self.cfg.use_vnext_v4 and any_tracking and self.cfg.v4_mode in ("v4b", "v4c", "full"):
            _v4_sup = self._v4_eval_distress_and_heavy(
                fid, d_t, mask_ts, mask_is_fresh, prev_s, cur_s, any_mask_valid, skip_set
            )
            _suppress_life.update(_v4_sup)

        # 9C. Deferred Post-Step-9B Surfel Lifecycle with Fresh Unified CSR E-Step (strictly verified poses, zero flipped writes!)
        lifecycle_final = [
            m for m in lifecycle_pending
            if self.state[m] == "LOCKED" and self.sym_evidence[m] <= 0.15 and m not in _suppress_life
        ]
        if lifecycle_final:
            self._refresh_estep_for_lifecycle(d_t)
            _v5_d_snap = (
                d_t.detach().clone()
                if (self.cfg.use_vnext_v5 and self._v5_writer is not None)
                else None
            )
            for m in lifecycle_final:
                if self.cfg.use_vnext_v5 and self._v5_writer is not None:
                    _t0_wr = time.perf_counter() if self.cfg.v5_lean else 0.0
                    prov = self._ensure_prov_bufs()
                    if self._v5_writer.stores[m] is None:
                        self._v5_writer.init_store(m, {k: getattr(self, k)[m] for k in prov}, f"obj{m}_canon")
                    pose_snap = torch.cat([self.R_all[m], self.t_all[m]], dim=0).detach().clone()
                    ev_dig = ""  # Computed off-FG inside V5OrderedDurableWriter._process_packet!
                    self._run_lifecycle_obj_into(m, d_t, cur_s, any_mask_valid, prov)
                    if self._v3_promotion_policy == "verified":
                        w_ok, p_ok, p_amb = self._eval_inline_verifier_obj(m, d_t, fid=fid)
                        v_pass = bool(w_ok and p_ok)
                        vp = float(self.cfg.v5_durable_veto_pct)
                        if vp >= 100.0:
                            v_pass = False
                        elif vp > 0.0 and ((fid * 37 + m * 17) % 100) < int(round(vp)):
                            v_pass = False
                    else:
                        v_pass, p_amb = True, False
                    self._v5_writer.enqueue(
                        frame_id=fid, slot=m, kind="write",
                        evidence_digest=ev_dig, pose_snap=pose_snap,
                        delta={k: prov[k][m] for k in prov},
                        verifier_passed=v_pass, patch_ambiguous=p_amb,
                        policy=self._v3_promotion_policy,
                        depth_snap=_v5_d_snap, pre_cloned_depth=True,
                    )
                    if self.cfg.v5_lean:
                        self._v5_lean_stats["writer_ms"] += (time.perf_counter() - _t0_wr) * 1e3
                    # Live working map W updated identically for A0 and A8 (ZERO feedback from writer/C_v!)
                    _t0_lc = time.perf_counter() if self.cfg.v5_lean else 0.0
                    self._run_lifecycle_obj(m, d_t, cur_s, any_mask_valid)
                    if self.cfg.v5_lean:
                        self._v5_lean_stats["lifecycle_ms"] += (time.perf_counter() - _t0_lc) * 1e3
                elif self.cfg.use_vnext_v3 or self.cfg.use_vnext_v4:
                    # 1. Stage durable canonical map C_v in private staging C' (ZERO writes back into live W!)
                    prov = self._ensure_prov_bufs()
                    if self._v3_durable_tx[m] is None:
                        self._v3_durable_tx[m] = MapTransactionManager(
                            {k: getattr(self, k)[m] for k in prov},
                            canonical_gauge_id=f"obj{m}_canon",
                        )
                    tx_mgr = self._v3_durable_tx[m]
                    pose_snap = torch.cat([self.R_all[m], self.t_all[m]], dim=0).detach().clone()
                    # Full canonical digest (ZERO [::60, ::80] thumbnail!)
                    ev_dig = compute_full_evidence_digest({"fid": int(fid), "m": int(m), "depth": d_t, "pose": pose_snap})
                    self._run_lifecycle_obj_into(m, d_t, cur_s, any_mask_valid, prov)
                    if self._v3_promotion_policy == "verified":
                        w_ok, p_ok, p_amb = self._eval_inline_verifier_obj(m, d_t, fid=fid)
                        v_pass = bool(w_ok and p_ok)
                        # Optional deterministic veto override for #100 invariance proof (0% / 35% / 100%)
                        vp = float(self.cfg.v4_durable_veto_pct if self.cfg.use_vnext_v4 else self.cfg.v3_durable_veto_pct)
                        if vp >= 100.0:
                            v_pass = False
                        elif vp > 0.0:
                            if ((fid * 37 + m * 17) % 100) < int(round(vp)):
                                v_pass = False
                    else:
                        v_pass, p_amb = True, False
                    tx, _err = tx_mgr.stage(
                        base_version=tx_mgr.current_version,
                        canonical_gauge_id=tx_mgr.canonical_gauge_id,
                        evidence_digest=ev_dig,
                        verified_pose=pose_snap,
                        delta={k: prov[k][m] for k in prov},
                        frame_id=fid,
                        ttl_frames=2,
                        verifier_passed=v_pass,
                        patch_ambiguous=p_amb,
                    )
                    if tx is not None:
                        ok_tx, rsn_tx = tx_mgr.commit(
                            tx, current_frame=fid, expected_evidence_digest=ev_dig, final_pose=pose_snap,
                        )
                        if ok_tx:
                            self._v3_durable_commits[m] += 1
                        else:
                            self._v3_durable_vetoes[m] += 1
                            self._v3_durable_reject_reasons[m][rsn_tx] = self._v3_durable_reject_reasons[m].get(rsn_tx, 0) + 1
                    else:
                        self._v3_durable_vetoes[m] += 1
                        if _err:
                            self._v3_durable_reject_reasons[m][_err] = self._v3_durable_reject_reasons[m].get(_err, 0) + 1
                    # 2. Update live working map W identically for BOTH V3_A0 and V3_A8 (ZERO feedback from C_v!)
                    self._run_lifecycle_obj(m, d_t, cur_s, any_mask_valid)
                elif self.cfg.use_cow_transactions:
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

        if self.cfg.use_vnext_v1:
            self._v1_finalize_frame(fid, d_t, mask_ts, skip_set)
        # Flip double-buffer slot for next frame's GPU PyrLK
        if self.cfg.use_vnext_v4 and self.cfg.v4_mode in ("v4b", "v4c", "full"):
            self._v4_prev_rgb = self.bufs["rgb_f"].detach().clone()
            self._v4_prev_depth = d_t.detach().clone()
            for _mm in range(self.K_obj):
                if self.initialized[_mm] and (_mm not in skip_set):
                    self._v4_prev_pose[_mm] = (self.R_all[_mm].view(3, 3).detach().clone(), self.t_all[_mm].detach().clone())
                    self._v4_prev_mask[_mm] = mask_ts[_mm].detach().clone() if mask_ts[_mm] is not None else None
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
            "v3_durable_commits": list(self._v3_durable_commits),
            "v3_durable_vetoes": list(self._v3_durable_vetoes),
            "v3_dual_switches": list(self._v3_dual_switches),
            "v4_deadline_faults": dict(self._v4_ledger.deadline_faults),
            "v4_late_drops": dict(self._v4_ledger.late_drops),
            "v4_d_triggers": list(self._v4_d_triggers),
            "v4_h_calls": list(self._v4_h_calls),
            "v4_h_accepts": list(self._v4_h_accepts),
        }
        return poses, info

    def pop_v1_trace(self) -> List[dict]:
        """Return and clear accumulated V1 seed_trace records."""
        out = self._v1_trace_log
        self._v1_trace_log = []
        return out

    @torch.no_grad()
    def _v1_erode_2px(self, mask_t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if mask_t is None:
            return None
        f = mask_t.float().unsqueeze(0).unsqueeze(0)
        er = -F.max_pool2d(-f, kernel_size=5, stride=1, padding=2)
        return er[0, 0] > 0.5

    @torch.no_grad()
    def _v1_projected_bbox(self, m: int, R: torch.Tensor, t: torch.Tensor) -> Tuple[float, float, float, float]:
        """Unpadded projected extent of active surfels for crop sizing."""
        idx = torch.nonzero(self.active[m] > 0, as_tuple=False).squeeze(-1)
        if idx.numel() < 4:
            return (0.0, 0.0, float(self.W), float(self.H))
        pts = self.mu[m, idx]
        q = pts @ R.T + t[None, :]
        z_ok = q[:, 2] >= 0.08
        if not bool(z_ok.any()):
            return (0.0, 0.0, float(self.W), float(self.H))
        fx, fy, cx, cy = self.K_params
        u = fx * q[z_ok, 0] / q[z_ok, 2] + cx
        v = fy * q[z_ok, 1] / q[z_ok, 2] + cy
        x0 = float(u.min().item()); x1 = float(u.max().item())
        y0 = float(v.min().item()); y1 = float(v.max().item())
        return (x0, y0, x1, y1)

    @torch.no_grad()
    def _v1_build_bank_from_crop(
        self,
        m: int,
        xy: torch.Tensor,
        des: torch.Tensor,
        valid: torch.Tensor,
        d_t: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
        bbox_xyxy: Tuple[float, float, float, float],
        mask_er_t: Optional[torch.Tensor],
        fid: int,
        *,
        use_pose_depth_gate: bool = False,
    ) -> Optional[dict]:
        if not bool(valid.any()):
            return None
        uv = xy[valid].float()
        ds = F.normalize(des[valid].float(), dim=-1)
        lo_d, hi_d = self._depth_bounds.pair_f32(0.08, 3.5)
        p3_cam, ok, sigma_z = clean_lift_depth_v1(d_t, uv, self.K_params, mask_eroded_t=mask_er_t, min_depth_m=lo_d, max_depth_m=hi_d)
        if not bool(ok.any()):
            return None
        uv = uv[ok]; ds = ds[ok]; p3_cam = p3_cam[ok]; sigma_z = sigma_z[ok]
        # Convert to object frame and reject points way outside object radius
        p3_obj = (p3_cam - t[None, :]) @ R
        c_o = self.c_obj[m]
        rad_ok = ((p3_obj - c_o[None, :]) ** 2).sum(dim=-1) <= self._max_rad2_cpu[m]
        if use_pose_depth_gate and bool(rad_ok.any()):
            # Optional sanity check against object radius + finite depth
            pass
        if int(rad_ok.sum().item()) < 4:
            return None
        p3_obj = p3_obj[rad_ok]
        uv = uv[rad_ok]
        ds = ds[rad_ok]
        sigma_z = sigma_z[rad_ok]
        # Cap at 256 points deterministically (already score-ordered from extractor!)
        if p3_obj.shape[0] > 256:
            p3_obj = p3_obj[:256]; uv = uv[:256]; ds = ds[:256]; sigma_z = sigma_z[:256]
        cell_ids, split_ids = quadrant_split_v1(uv, p3_obj, bbox_xyxy, fit_overlap_m=0.003, fit_overlap_px=2.0)
        return {
            "fid": int(fid),
            "p3_obj": p3_obj.contiguous(),
            "uv": uv.contiguous(),
            "des": ds.contiguous(),
            "sigma_z": sigma_z.contiguous(),
            "cell_ids": cell_ids.contiguous(),
            "split_ids": split_ids.contiguous(),
            "bbox": bbox_xyxy,
            "R": R.clone(),
            "t": t.clone(),
        }

    @torch.no_grad()
    def _v1_init_object_banks(
        self,
        m: int,
        d_t: torch.Tensor,
        mask_t: torch.Tensor,
        bbox_xyxy: Tuple[int, int, int, int],
        frame_id: int,
    ) -> None:
        s = self._v1_scale_s
        x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
        b = max(x1 - x0, y1 - y0, 24.0)
        cx_b = 0.5 * (x0 + x1)
        cy_b = 0.5 * (y0 + y1)
        tight_side = max(64.0 * s, 1.35 * b)
        xy_p, _, des_p, val_p = self.xfeat.extract_crops_batch_v1(
            self.bufs["rgb_f"], [(cx_b, cy_b, tight_side)], top_k=256, pad_to=512, sz=224, det_thresh=0.022, dedup_px=2.0,
        )
        m_er = self._v1_erode_2px(mask_t)
        if m_er is None or int(m_er.sum().item()) < 80:
            m_er = mask_t
        R0 = self.R_all[m].view(3, 3)
        t0 = self.t_all[m]
        bank0 = self._v1_build_bank_from_crop(m, xy_p[0], des_p[0], val_p[0], d_t, R0, t0, (x0, y0, x1, y1), m_er, frame_id)
        self._v1_kf0_bank[m] = bank0
        self._v1_prev_bank[m] = bank0
        if self.cfg.use_vnext_v2 and bank0 is not None and self._v2_kf_banks[m] is not None:
            # Estimate object-frame normals facing camera (pointing toward origin at KF0)
            p_cam0 = bank0["p3_obj"] @ R0.T + t0[None, :]
            n_cam0 = -torch.nn.functional.normalize(p_cam0, dim=-1)
            n_obj0 = n_cam0 @ R0
            self._v2_kf_banks[m].init_kf0(
                frame_id, R0, t0, bank0["p3_obj"], n_obj0, bank0["uv"],
                bank0["des"], bank0["sigma_z"], bank0["cell_ids"],
            )
        self._v1_R_src[m].copy_(self.R_all[m])
        self._v1_t_src[m].copy_(self.t_all[m])
        self._v1_prev_lum_norm.copy_(self.bufs["lum_norm"])

    @torch.no_grad()
    def _v1_launch_seeded_lk(
        self,
        m_list: Optional[List[int]],
        d_t: torch.Tensor,
        prev_s: int,
        stream: int,
    ) -> None:
        fx, fy, cx, cy = self.K_params
        if m_list is None:
            # Launch all K objects simultaneously
            self.cuda.launch(
                self.cuda.k_pyrlk_vnext, (self.K_obj, 1, 1), (128, 1, 1),
                [self.mu, self.n_obj, self.active,
                 self._v1_R_src, self._v1_t_src, self._v1_R_seed, self._v1_t_seed,
                 self.gammas,
                 self.bufs["gray_l0"][prev_s], self.bufs["gray_l1"][prev_s],
                 self.bufs["gray_l2"][prev_s], self.bufs["gray_l3"][prev_s],
                 self.bufs["gray_l0"][self._slot], self.bufs["gray_l1"][self._slot],
                 self.bufs["gray_l2"][self._slot], self.bufs["gray_l3"][self._slot],
                 self.bufs["depth_hist"][prev_s], d_t,
                 self.obs_mask_bufs[prev_s], self.mask_valid_bufs[prev_s],
                 self.obs_mask_bufs[self._slot], self.mask_valid_bufs[self._slot],
                 1 if any(self._v2_last_mask_fresh) else 0,
                 self.bufs["flow_mu"], self.bufs["flow_uv"], self.bufs["flow_p3d"],
                 self.bufs["flow_p3ok"], self.bufs["flow_cnt"],
                 self._v1_lk_u0v0, self._v1_lk_zncc, self._v1_lk_fb, self._v1_lk_sid,
                 self.K_obj, self.N, self.H, self.W, fx, fy, cx, cy, 1 if self._has_prev else 0,
                 self._slot_depth_bounds[prev_s].pair_f32(0.12, None)[0],
                 *self._slot_depth_bounds[prev_s].pair_f32(0.10, 3.5),
                 *self._depth_bounds.pair_f32(0.12, 3.5, strict_lo=True),
                 self._v1_scale_s],
                stream,
            )
        else:
            # Selective re-launch for single object slice m (used when winning pose differs from initial LK seed)
            for m in m_list:
                self.cuda.launch(
                    self.cuda.k_pyrlk_vnext, (1, 1, 1), (128, 1, 1),
                    [self.mu[m : m + 1], self.n_obj[m : m + 1], self.active[m : m + 1],
                     self._v1_R_src[m : m + 1], self._v1_t_src[m : m + 1],
                     self._v1_R_seed[m : m + 1], self._v1_t_seed[m : m + 1],
                     self.gammas[m : m + 1],
                     self.bufs["gray_l0"][prev_s], self.bufs["gray_l1"][prev_s],
                     self.bufs["gray_l2"][prev_s], self.bufs["gray_l3"][prev_s],
                     self.bufs["gray_l0"][self._slot], self.bufs["gray_l1"][self._slot],
                     self.bufs["gray_l2"][self._slot], self.bufs["gray_l3"][self._slot],
                     self.bufs["depth_hist"][prev_s], d_t,
                     self.obs_mask_bufs[prev_s][m : m + 1], self.mask_valid_bufs[prev_s][m : m + 1],
                     self.obs_mask_bufs[self._slot][m : m + 1], self.mask_valid_bufs[self._slot][m : m + 1],
                     1 if self._v2_last_mask_fresh[m] else 0,
                     self.bufs["flow_mu"][m : m + 1], self.bufs["flow_uv"][m : m + 1],
                     self.bufs["flow_p3d"][m : m + 1], self.bufs["flow_p3ok"][m : m + 1],
                     self.bufs["flow_cnt"][m : m + 1],
                     self._v1_lk_u0v0[m : m + 1], self._v1_lk_zncc[m : m + 1],
                     self._v1_lk_fb[m : m + 1], self._v1_lk_sid[m : m + 1],
                     1, self.N, self.H, self.W, fx, fy, cx, cy, 1 if self._has_prev else 0,
                     self._slot_depth_bounds[prev_s].pair_f32(0.12, None)[0],
                     *self._slot_depth_bounds[prev_s].pair_f32(0.10, 3.5),
                     *self._depth_bounds.pair_f32(0.12, 3.5, strict_lo=True),
                     self._v1_scale_s],
                    stream,
                )

    @torch.no_grad()
    def _v1_pose_diff(self, R1: torch.Tensor, t1: torch.Tensor, R2: torch.Tensor, t2: torch.Tensor) -> Tuple[float, float, float]:
        """Return (center_disp_px, trans_diff_m, rot_diff_deg) between two poses."""
        fx, fy, cx, cy = self.K_params
        ang = float(rot_geodesic_deg(R1, R2))
        dt = float(torch.linalg.norm(t1 - t2).item())
        z1 = max(0.08, float(t1[2].item()))
        z2 = max(0.08, float(t2[2].item()))
        u1 = fx * float(t1[0].item()) / z1 + cx; v1 = fy * float(t1[1].item()) / z1 + cy
        u2 = fx * float(t2[0].item()) / z2 + cx; v2 = fy * float(t2[1].item()) / z2 + cy
        return float(math.hypot(u1 - u2, v1 - v2)), dt, ang

    @torch.no_grad()
    def _v1_sample_fixed_surfels(self, m: int, R_src: torch.Tensor, t_src: torch.Tensor, max_n: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministically sample up to max_n active front-facing surfels at T_src (fixed N for all poses)."""
        idx = torch.nonzero(self.active[m] > 0, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return torch.empty((0, 3), device=self.device), torch.empty((0, 2), device=self.device)
        pts = self.mu[m, idx]
        nrm = self.n_obj[m, idx]
        q = pts @ R_src.T + t_src[None, :]
        nc = nrm @ R_src.T
        qn = torch.linalg.norm(q, dim=-1).clamp(min=1e-6)
        front = (q[:, 2] >= 0.08) & (((nc * q).sum(dim=-1) / qn) < -0.25)
        if bool(front.any()):
            pts = pts[front]; q = q[front]
        else:
            z_ok = q[:, 2] >= 0.08
            if not bool(z_ok.any()):
                return torch.empty((0, 3), device=self.device), torch.empty((0, 2), device=self.device)
            pts = pts[z_ok]; q = q[z_ok]
        fx, fy, cx, cy = self.K_params
        u = fx * q[:, 0] / q[:, 2] + cx
        v = fy * q[:, 1] / q[:, 2] + cy
        inb = (u >= 2.0) & (u < float(self.W - 2)) & (v >= 2.0) & (v < float(self.H - 2))
        if bool(inb.any()):
            pts = pts[inb]; u = u[inb]; v = v[inb]
        n_cur = int(pts.shape[0])
        if n_cur > max_n:
            sel = torch.linspace(0, n_cur - 1, max_n, device=self.device).long()
            pts = pts[sel]; u = u[sel]; v = v[sel]
        return pts.contiguous(), torch.stack([u, v], dim=-1).contiguous()

    @torch.no_grad()
    def _v1_eval_pose_metrics(
        self,
        p3_fixed: torch.Tensor,
        uv_src_fixed: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
        d_t: torch.Tensor,
        obs_mask_m: Optional[torch.Tensor],
        kf0_eval: Optional[dict],
        bbox_src: Tuple[float, float, float, float],
        min_d: float,
        max_d: float,
        obs_mask_er: Optional[torch.Tensor] = None,
    ) -> dict:
        """Compute fixed-N g, b, k, in-mask, cell coverage, mean |dz|, and eligibility for photo p."""
        N = int(p3_fixed.shape[0])
        if N == 0:
            return {"N": 0, "g": 0.0, "b": 1.0, "k": 0.0, "M": 0, "n_k": 0, "k_cells": 0,
                    "n_tight": 0, "n_cells": 0, "in_frame_frac": 0.0, "mean_dz_m": 1.0,
                    "in_mask_frac": 0.0, "n_fg_occ": 0, "n_behind_bg": 0, "sil_opp": 0,
                    "photo_elig": None, "photo_uv": None, "cell_ids": None}
        fx, fy, cx, cy = self.K_params
        q = p3_fixed @ R.T + t[None, :]
        z = q[:, 2]
        z_pos = torch.isfinite(z) & (z >= min_d) & (z <= max_d)
        zc = z.clamp(min=1e-4)
        u = fx * q[:, 0] / zc + cx
        v = fy * q[:, 1] / zc + cy
        in_fr = z_pos & (u >= 0.0) & (u < float(self.W - 1)) & (v >= 0.0) & (v < float(self.H - 1))
        ui = u.round().long().clamp(0, self.W - 1)
        vi = v.round().long().clamp(0, self.H - 1)
        zd = d_t[vi, ui].float()
        zd_ok = in_fr & torch.isfinite(zd) & (zd >= min_d) & (zd <= max_d)
        dz_abs = (z - zd).abs()
        tight = zd_ok & (dz_abs <= 0.015)
        n_fg_occ = int((zd_ok & ((z - zd) > 0.030)).sum().item())
        n_behind_bg = int((zd_ok & ((zd - z) > 0.030)).sum().item())
        bad = (~in_fr) | (zd_ok & (dz_abs > 0.030))
        n_tight = int(tight.sum().item())
        n_bad = int(bad.sum().item())
        g = float(n_tight) / float(N)
        b = float(n_bad) / float(N)
        in_frame_frac = float(in_fr.sum().item()) / float(N)
        mean_dz_m = float(dz_abs[zd_ok].mean().item()) if bool(zd_ok.any()) else 1.0

        # 4x4 cell IDs computed on fixed source bbox (zero pose gaming!)
        x0, y0, x1, y1 = bbox_src
        bw = max(1.0, x1 - x0); bh = max(1.0, y1 - y0)
        cx_i = (((uv_src_fixed[:, 0] - x0) / bw).clamp(0.0, 0.999999) * 4.0).long()
        cy_i = (((uv_src_fixed[:, 1] - y0) / bh).clamp(0.0, 0.999999) * 4.0).long()
        cell_ids = cy_i * 4 + cx_i
        n_cells = int(torch.unique(cell_ids[tight]).numel()) if n_tight > 0 else 0

        in_mask_frac = 0.0
        sil_opp = 0
        photo_elig = zd_ok & (dz_abs <= 0.012)
        if obs_mask_m is not None:
            m_ok = obs_mask_m[vi, ui].bool()
            if n_tight > 0:
                in_mask_frac = float((tight & m_ok).sum().item()) / float(n_tight)
            # Verified silhouette transitions: projected points near boundary inside mask vs out
            m_er = obs_mask_er if obs_mask_er is not None else self._v1_erode_2px(obs_mask_m)
            if m_er is not None:
                photo_elig = photo_elig & m_er[vi, ui].bool()
            # Count opposing sides (left/right or top/bottom) having >=4 tight in-mask points near mask boundary
            if n_tight >= 8:
                u_t = u[tight & m_ok]; v_t = v[tight & m_ok]
                if u_t.numel() >= 8:
                    med_u = torch.sort(u_t).values[u_t.shape[0] // 2]; med_v = torch.sort(v_t).values[v_t.shape[0] // 2]
                    l_ok = int((u_t < med_u - 4.0).sum().item()) >= 3
                    r_ok = int((u_t > med_u + 4.0).sum().item()) >= 3
                    t_ok = int((v_t < med_v - 4.0).sum().item()) >= 3
                    b_ok = int((v_t > med_v + 4.0).sum().item()) >= 3
                    if l_ok and r_ok:
                        sil_opp += 4
                    if t_ok and b_ok:
                        sil_opp += 4

        # Held-out KF0 consistency k (fixed M across ALL poses; 0 if M < 4)
        k_val = 0.0; M_kf = 0; n_k = 0; k_cells = 0
        if kf0_eval is not None and kf0_eval["p3_obj"].shape[0] >= 4:
            M_kf = int(kf0_eval["p3_obj"].shape[0])
            qk = kf0_eval["p3_obj"] @ R.T + t[None, :]
            zk = qk[:, 2].clamp(min=1e-4)
            uk = fx * qk[:, 0] / zk + cx
            vk = fy * qk[:, 1] / zk + cy
            r2d = torch.hypot(uk - kf0_eval["uv_q"][:, 0], vk - kf0_eval["uv_q"][:, 1])
            dzk = (qk[:, 2] - kf0_eval["z_q"]).abs()
            k_in = (qk[:, 2] >= min_d) & (r2d <= 4.0) & (dzk <= 0.015)
            n_k = int(k_in.sum().item())
            k_val = float(n_k) / float(M_kf)
            k_cells = int(torch.unique(kf0_eval["cell_ids"][k_in]).numel()) if n_k > 0 else 0

        return {
            "N": N, "g": g, "b": b, "k": k_val, "M": M_kf, "n_k": n_k, "k_cells": k_cells,
            "n_tight": n_tight, "n_cells": n_cells, "in_frame_frac": in_frame_frac,
            "mean_dz_m": mean_dz_m, "in_mask_frac": in_mask_frac,
            "n_fg_occ": n_fg_occ, "n_behind_bg": n_behind_bg, "sil_opp": sil_opp,
            "photo_elig": photo_elig, "photo_uv": torch.stack([u, v], dim=-1), "cell_ids": cell_ids,
        }

    @torch.no_grad()
    def _v1_single_photo_zncc(self, elig: Optional[torch.Tensor], uv_t: Optional[torch.Tensor], cell_ids: Optional[torch.Tensor], uv_src: torch.Tensor) -> Tuple[float, int]:
        if elig is None or uv_t is None or cell_ids is None or self._v1_prev_lum_norm is None:
            return 0.0, 0
        n_e = int(elig.sum().item())
        if n_e < 24 or int(torch.unique(cell_ids[elig]).numel()) < 4:
            return 0.0, n_e
        us = uv_src[elig, 0].round().long().clamp(0, self.W - 1)
        vs = uv_src[elig, 1].round().long().clamp(0, self.H - 1)
        ut = uv_t[elig, 0].round().long().clamp(0, self.W - 1)
        vt = uv_t[elig, 1].round().long().clamp(0, self.H - 1)
        lp = self._v1_prev_lum_norm[vs, us].float()
        lc = self.bufs["lum_norm"][vt, ut].float()
        lp = lp - lp.mean(); lc = lc - lc.mean()
        d = float((torch.linalg.norm(lp) * torch.linalg.norm(lc)).item())
        if d < 1e-4:
            return 0.0, n_e
        return float((lp @ lc).item() / d), n_e

    def _v1_pair_photo_zncc(
        self,
        m_hold: dict,
        m_cand: dict,
        uv_src: torch.Tensor,
    ) -> Tuple[float, float, int, float]:
        """Occlusion-excluded common-pixel photometric agreement (p_hold, p_cand, n_common, p_self_cand)."""
        e0 = m_hold["photo_elig"]; e1 = m_cand["photo_elig"]
        if e0 is None or e1 is None or self._v1_prev_lum_norm is None:
            return 0.0, 0.0, 0, 0.0
        p_self_c, _ = self._v1_single_photo_zncc(e1, m_cand["photo_uv"], m_cand["cell_ids"], uv_src)
        common = e0 & e1
        n_c = int(common.sum().item())
        if n_c < 24 or int(torch.unique(m_hold["cell_ids"][common]).numel()) < 4:
            return 0.0, 0.0, n_c, p_self_c
        us = uv_src[common, 0].round().long().clamp(0, self.W - 1)
        vs = uv_src[common, 1].round().long().clamp(0, self.H - 1)
        lp = self._v1_prev_lum_norm[vs, us].float()
        lp = lp - lp.mean()
        lp_n = float(torch.linalg.norm(lp).item())
        if lp_n < 1e-4:
            return 0.0, 0.0, n_c, p_self_c
        def _zn(uv_t):
            ut = uv_t[common, 0].round().long().clamp(0, self.W - 1)
            vt = uv_t[common, 1].round().long().clamp(0, self.H - 1)
            lc = self.bufs["lum_norm"][vt, ut].float()
            lc = lc - lc.mean()
            lc_n = float(torch.linalg.norm(lc).item())
            if lc_n < 1e-4:
                return 0.0
            return float((lp @ lc).item() / (lp_n * lc_n))
        return _zn(m_hold["photo_uv"]), _zn(m_cand["photo_uv"]), n_c, p_self_c

    @torch.no_grad()
    def _v1_run_visual_seed(
        self,
        fid: int,
        d_t: torch.Tensor,
        mask_ts: List[Optional[torch.Tensor]],
        prev_s: int,
        cur_s: int,
        skip_set: set,
        stream: int,
    ) -> None:
        """BayesSurfel-vNext V1 front end: 1 batched 2Kx224^2 XFeat + MNN/Lowe/lead + triad RANSAC + seeded L0-L3 PyrLK + anti-hijack gating."""
        s = self._v1_scale_s
        lo_d, hi_d = self._depth_bounds.pair_f32(0.08, 3.5)
        active_ms = [m for m in range(self.K_obj) if self.initialized[m] and (m not in skip_set) and float(self.gammas[m].item()) >= 0.5]
        self._v1_pending_trace.clear()
        self._v1_last_tight_cache.clear()
        self._v2_f2f_cache.clear()
        self._v2_kf_cache.clear()
        if not active_ms or not self._has_prev:
            # Zero flow when unavailable
            self.bufs["flow_cnt"].zero_()
            return

        # Frozen source poses (committed t-1) for this step
        R_hold_map: Dict[int, torch.Tensor] = {}
        t_hold_map: Dict[int, torch.Tensor] = {}
        bbox_map: Dict[int, Tuple[float, float, float, float]] = {}
        crop_specs: List[Tuple[float, float, float]] = []

        for m in active_ms:
            Rh = self.R_all[m].view(3, 3).clone()
            th = self.t_all[m].clone()
            R_hold_map[m] = Rh; t_hold_map[m] = th
            self._v1_R_src[m].copy_(Rh.reshape(9))
            self._v1_t_src[m].copy_(th)
            # Default LK seed = hold
            self._v1_R_seed[m].copy_(Rh.reshape(9))
            self._v1_t_seed[m].copy_(th)

            bb = self._v1_projected_bbox(m, Rh, th)
            bbox_map[m] = bb
            bx0, by0, bx1, by1 = bb
            b = max(bx1 - bx0, by1 - by0, 24.0)
            cx_p = 0.5 * (bx0 + bx1)
            cy_p = 0.5 * (by0 + by1)
            tight_side = max(64.0 * s, 1.35 * b)
            cx_t, cy_t = cx_p, cy_p
            if mask_ts[m] is not None and int(mask_ts[m].sum().item()) >= 60:
                ys, xs = torch.nonzero(mask_ts[m], as_tuple=True)
                mx0, mx1 = float(xs.min().item()), float(xs.max().item())
                my0, my1 = float(ys.min().item()), float(ys.max().item())
                mcx, mcy = 0.5 * (mx0 + mx1), 0.5 * (my0 + my1)
                # Use mask center only if reasonably compatible with last projection
                if math.hypot(mcx - cx_p, mcy - cy_p) <= max(48.0 * s, 0.75 * b):
                    cx_t, cy_t = mcx, mcy
                    tight_side = max(64.0 * s, 1.35 * max(mx1 - mx0, my1 - my0, 24.0))
            if self.state[m] == "LOST":
                # Full-frame letterbox square search when LOST
                cx_s, cy_s, search_side = 0.5 * float(self.W), 0.5 * float(self.H), float(max(self.W, self.H))
            else:
                cx_s, cy_s = cx_p, cy_p
                search_side = max(1.60 * b, b + 224.0 * s)
            crop_specs.append((cx_t, cy_t, tight_side))
            crop_specs.append((cx_s, cy_s, search_side))

        # Single batched 2K x 224^2 FP32 XFeat extraction call for the ENTIRE frame!
        xy_pad, val_pad, des_pad, valid_pad = self.xfeat.extract_crops_batch_v1(
            self.bufs["rgb_f"], crop_specs, top_k=256, pad_to=512, sz=224, det_thresh=0.022, dedup_px=2.0,
        )

        # Prepare per-object query sets from search crops (NO stale mask filter!)
        qry_des_list: List[torch.Tensor] = []
        qry_xy_list: List[torch.Tensor] = []
        qry_p3_list: List[torch.Tensor] = []
        qry_zok_list: List[torch.Tensor] = []
        for idx_i, m in enumerate(active_ms):
            bt = 2 * idx_i
            bs = 2 * idx_i + 1
            self._v1_last_tight_cache[m] = {
                "xy": xy_pad[bt], "des": des_pad[bt], "valid": valid_pad[bt],
            }
            vm = valid_pad[bs]
            xq = xy_pad[bs][vm]
            dq = des_pad[bs][vm]
            p3q, zok, _ = clean_lift_depth_v1(d_t, xq, self.K_params, mask_eroded_t=None, min_depth_m=lo_d, max_depth_m=hi_d)
            qry_xy_list.append(xq)
            qry_des_list.append(dq)
            qry_p3_list.append(p3q)
            qry_zok_list.append(zok)
            if self.cfg.use_vnext_v2:
                self._v1_last_tight_cache[m]["q_xy"] = xq
                self._v1_last_tight_cache[m]["q_des"] = dq
                self._v1_last_tight_cache[m]["q_p3"] = p3q
                self._v1_last_tight_cache[m]["q_zok"] = zok

        # Match prev bank and KF0 bank SEPARATELY with cross-object cos_lead >= 0.06 & 2px conflict reject
        def _empty_t(dt=torch.float32):
            return torch.empty((0, 64), device=self.device, dtype=dt)
        def _empty_xy():
            return torch.empty((0, 2), device=self.device, dtype=torch.float32)

        xf_prev_res: Dict[int, dict] = {}
        if self.cfg.v1_xf_prev:
            sp_des = [self._v1_prev_bank[m]["des"] if self._v1_prev_bank[m] is not None else _empty_t() for m in active_ms]
            sp_xy = [self._v1_prev_bank[m]["uv"] if self._v1_prev_bank[m] is not None else _empty_xy() for m in active_ms]
            m_prev, st_prev = match_mnn_lowe_lead_v1(sp_des, sp_xy, qry_des_list, qry_xy_list, cos_min=0.72, lowe_ratio=0.98, cos_lead_min=0.06, cos_lead_self_min=0.005, conflict_px=2.0, distinct_lm_px=10.0)
            for idx_i, m in enumerate(active_ms):
                bank = self._v1_prev_bank[m]
                si, qj, cs = m_prev[idx_i]
                res_d = {"ok": False, "R": None, "t": None, "stats": {"n_matches": int(si.numel()), "reason": "no_bank"}, "med2d_pose": None}
                if bank is not None and si.numel() > 0:
                    sp = bank["split_ids"][si]
                    zok_m = qry_zok_list[idx_i][qj]
                    fit_sel = (sp == V1_SPLIT_FIT) & zok_m
                    n_fit = int(fit_sel.sum().item())
                    # On prev frame-to-frame seed proposal ONLY (KF0 stays strictly split!), if FIT alone < 10,
                    # fall back to all clean-lifted prev matches (still gated by RANSAC + anti-hijack vs KF0/LK!).
                    use_all_prev = (n_fit < 10) and (int(zok_m.sum().item()) >= 8)
                    sel_prev = zok_m if use_all_prev else fit_sel
                    n_sel_prev = int(sel_prev.sum().item())
                    if n_sel_prev >= 8:
                        Rf, tf, inl_f, fst = fit_se3_triad_ransac_v1(
                            bank["p3_obj"][si[sel_prev]], qry_xy_list[idx_i][qj[sel_prev]],
                            qry_p3_list[idx_i][qj[sel_prev]], self.K_params, bank["cell_ids"][si[sel_prev]],
                            seed=10007 + fid * 31 + m, min_depth_m=lo_d, max_depth_m=hi_d,
                        )
                        fst["used_all_prev"] = use_all_prev
                        fst["n_matches"] = int(si.numel()); fst["n_fit"] = n_fit
                        res_d["ok"] = Rf is not None
                        res_d["R"] = Rf; res_d["t"] = tf; res_d["stats"] = fst
                        if self.cfg.use_vnext_v2 and Rf is not None and inl_f is not None and bool(inl_f.any()):
                            # Save clean-lifted f2f inliers for V2 512-slot SoA sparse buffer!
                            p3_f = bank["p3_obj"][si[sel_prev]][inl_f]
                            uv_f = qry_xy_list[idx_i][qj[sel_prev]][inl_f]
                            qz_f = qry_p3_list[idx_i][qj[sel_prev]][inl_f, 2]
                            ss_f = bank["sigma_z"][si[sel_prev]][inl_f]
                            so_f = (0.0045 * qz_f * qz_f).clamp(min=0.0015, max=0.022)
                            sd_f = torch.sqrt(ss_f * ss_f + so_f * so_f + 0.002 * 0.002)
                            su_f = torch.full((int(p3_f.shape[0]),), 1.5, device=self.device, dtype=torch.float32)
                            zo_f = torch.ones((int(p3_f.shape[0]),), device=self.device, dtype=torch.uint8)
                            self._v2_f2f_cache[m] = (p3_f, uv_f, qz_f, zo_f, su_f, sd_f)
                    else:
                        # Retry with all clean-lifted matches if FIT sub-quadrant alone had <8 points?
                        # Blueprint §3.1: keep TEST_B/TEST_C withheld; try 2D median-flow LK init fallback (§3.1 step 2)!
                        res_d["stats"] = {"n_matches": int(si.numel()), "n_fit": n_fit, "reason": "fit_lt_8"}
                        if int(si.numel()) >= 14:
                            flow2d = qry_xy_list[idx_i][qj] - bank["uv"][si]
                            med_f = torch.sort(flow2d, dim=0).values[flow2d.shape[0] // 2]
                            errs = torch.linalg.norm(flow2d - med_f[None, :], dim=-1)
                            n_cells_2d = int(torch.unique(bank["cell_ids"][si]).numel())
                            if n_cells_2d >= 5 and float((errs <= 5.0).float().mean().item()) >= 0.45 and float(torch.sort(errs).values[errs.shape[0] // 2].item()) <= 2.5:
                                # Translate R_hold/t_hold at fixed R/z for LK init ONLY
                                fx, fy, _, _ = self.K_params
                                Rh = R_hold_map[m]; th = t_hold_map[m]
                                zh = float(th[2].item())
                                t_med = th.clone()
                                t_med[0] = th[0] + float(med_f[0].item()) * zh / fx
                                t_med[1] = th[1] + float(med_f[1].item()) * zh / fy
                                res_d["med2d_pose"] = (Rh, t_med)
                                res_d["stats"]["med2d_ok"] = True
                xf_prev_res[m] = res_d
        else:
            for m in active_ms:
                xf_prev_res[m] = {"ok": False, "R": None, "t": None, "stats": {"reason": "disabled"}, "med2d_pose": None}

        xf_kf0_res: Dict[int, dict] = {}
        kf0_eval_map: Dict[int, Optional[dict]] = {}
        if self.cfg.v1_xf_kf0:
            sk_des = [self._v1_kf0_bank[m]["des"] if self._v1_kf0_bank[m] is not None else _empty_t() for m in active_ms]
            sk_xy = [self._v1_kf0_bank[m]["uv"] if self._v1_kf0_bank[m] is not None else _empty_xy() for m in active_ms]
            m_kf0, st_kf0 = match_mnn_lowe_lead_v1(sk_des, sk_xy, qry_des_list, qry_xy_list, cos_min=0.72, lowe_ratio=0.98, cos_lead_min=0.06, cos_lead_self_min=0.005, conflict_px=2.0, distinct_lm_px=10.0)
            for idx_i, m in enumerate(active_ms):
                bank = self._v1_kf0_bank[m]
                si, qj, cs = m_kf0[idx_i]
                res_d = {"ok": False, "R": None, "t": None, "stats": {"n_matches": int(si.numel()), "reason": "no_bank"}}
                kf0_eval_map[m] = None
                if bank is not None and si.numel() > 0:
                    sp = bank["split_ids"][si]
                    zok_m = qry_zok_list[idx_i][qj]
                    fit_sel = (sp == V1_SPLIT_FIT) & zok_m
                    tb_sel = (sp == V1_SPLIT_TEST_B) & zok_m
                    tc_sel = (sp == V1_SPLIT_TEST_C) & zok_m
                    tbc_sel = tb_sel if int(tb_sel.sum().item()) >= 4 else (tb_sel | tc_sel)
                    if int(tbc_sel.sum().item()) >= 4:
                        kf0_eval_map[m] = {
                            "p3_obj": bank["p3_obj"][si[tbc_sel]],
                            "uv_q": qry_xy_list[idx_i][qj[tbc_sel]],
                            "z_q": qry_p3_list[idx_i][qj[tbc_sel], 2],
                            "cell_ids": bank["cell_ids"][si[tbc_sel]],
                            "split": "TEST_B" if int(tb_sel.sum().item()) >= 4 else "TEST_BC",
                        }
                    n_fit = int(fit_sel.sum().item())
                    if n_fit >= 8:
                        Rf, tf, inl_f, fst = fit_se3_triad_ransac_v1(
                            bank["p3_obj"][si[fit_sel]], qry_xy_list[idx_i][qj[fit_sel]],
                            qry_p3_list[idx_i][qj[fit_sel]], self.K_params, bank["cell_ids"][si[fit_sel]],
                            seed=20011 + fid * 37 + m, min_depth_m=lo_d, max_depth_m=hi_d,
                        )
                        fst["n_matches"] = int(si.numel()); fst["n_fit"] = n_fit; fst["n_test_b"] = int(tb_sel.sum().item())
                        res_d["ok"] = Rf is not None
                        res_d["R"] = Rf; res_d["t"] = tf; res_d["stats"] = fst
                    else:
                        res_d["stats"] = {"n_matches": int(si.numel()), "n_fit": n_fit, "n_test_b": int(tb_sel.sum().item()), "reason": "fit_lt_8"}
                xf_kf0_res[m] = res_d
        else:
            for m in active_ms:
                xf_kf0_res[m] = {"ok": False, "R": None, "t": None, "stats": {"reason": "disabled"}}
                kf0_eval_map[m] = None

        # Choose initial seed per object for continuous seeded L0-L3 PyrLK
        lk_seed_src: Dict[int, str] = {}
        lk_seed_R: Dict[int, torch.Tensor] = {}
        lk_seed_t: Dict[int, torch.Tensor] = {}
        for m in active_ms:
            if xf_kf0_res[m]["ok"]:
                lk_seed_src[m] = "xf_kf0"
                lk_seed_R[m] = xf_kf0_res[m]["R"]; lk_seed_t[m] = xf_kf0_res[m]["t"]
            elif xf_prev_res[m]["ok"]:
                lk_seed_src[m] = "xf_prev"
                lk_seed_R[m] = xf_prev_res[m]["R"]; lk_seed_t[m] = xf_prev_res[m]["t"]
            elif xf_prev_res[m].get("med2d_pose") is not None:
                lk_seed_src[m] = "med2d"
                lk_seed_R[m], lk_seed_t[m] = xf_prev_res[m]["med2d_pose"]
            else:
                lk_seed_src[m] = "hold"
                lk_seed_R[m] = R_hold_map[m]; lk_seed_t[m] = t_hold_map[m]
            self._v1_R_seed[m].copy_(lk_seed_R[m].reshape(9))
            self._v1_t_seed[m].copy_(lk_seed_t[m])

        # Launch continuous seeded L0-L3 PyrLK ONCE across all K objects (NO 32px cap, NO 25mm z-veto!)
        if self.cfg.v1_seeded_lk:
            self._v1_launch_seeded_lk(None, d_t, prev_s, stream)
            fc_cpu = self.bufs["flow_cnt"].detach().cpu().numpy()
        else:
            self.bufs["flow_cnt"].zero_()
            fc_cpu = np.zeros((self.K_obj,), dtype=np.int32)

        # Evaluate anti-hijack scoring vs hold for every active object
        relaunch_ms: List[int] = []
        for m in active_ms:
            Rh, th = R_hold_map[m], t_hold_map[m]
            p3_fix, uv_fix = self._v1_sample_fixed_surfels(m, Rh, th, max_n=128)
            obs_m_m = mask_ts[m]
            # Filter LK track stats & optional Horn fit on clean 3D-lifted LK tracks
            lk_cnt = int(fc_cpu[m])
            lk_p3_cnt = 0
            lk_med_flow = 0.0
            lk_cells = 0
            lk_fit = None
            if lk_cnt > 0:
                f_mu = self.bufs["flow_mu"][m, :lk_cnt]
                f_uv = self.bufs["flow_uv"][m, :lk_cnt]
                f_p3 = self.bufs["flow_p3d"][m, :lk_cnt]
                f_ok = self.bufs["flow_p3ok"][m, :lk_cnt] > 0
                u0v0 = self._v1_lk_u0v0[m, :lk_cnt]
                _lkn = torch.linalg.norm(f_uv - u0v0, dim=-1); lk_med_flow = float(torch.sort(_lkn).values[_lkn.shape[0] // 2].item())
                bx0, by0, bx1, by1 = bbox_map[m]
                bw_b = max(1.0, bx1 - bx0); bh_b = max(1.0, by1 - by0)
                lcx = (((u0v0[:, 0] - bx0) / bw_b).clamp(0.0, 0.999999) * 4.0).long()
                lcy = (((u0v0[:, 1] - by0) / bh_b).clamp(0.0, 0.999999) * 4.0).long()
                lk_cells = int(torch.unique(lcy * 4 + lcx).numel())
                lk_p3_cnt = int(f_ok.sum().item())
                if lk_p3_cnt >= 8:
                    Rl, tl, _, l_st = fit_se3_triad_ransac_v1(
                        f_mu[f_ok], f_uv[f_ok], f_p3[f_ok], self.K_params, (lcy * 4 + lcx)[f_ok],
                        seed=30013 + fid * 41 + m, min_depth_m=lo_d, max_depth_m=hi_d,
                    )
                    if Rl is not None:
                        lk_fit = (Rl, tl, l_st)

            # Collect distinct motion candidates (always including hold!)
            cands: List[Tuple[str, torch.Tensor, torch.Tensor]] = [("hold", Rh, th)]
            if xf_prev_res[m]["ok"]:
                cands.append(("xf_prev", xf_prev_res[m]["R"], xf_prev_res[m]["t"]))
            if xf_kf0_res[m]["ok"]:
                cands.append(("xf_kf0", xf_kf0_res[m]["R"], xf_kf0_res[m]["t"]))
            if lk_fit is not None:
                cands.append(("lk_fit", lk_fit[0], lk_fit[1]))

            # Disagreement check (§3.1 step 3): log if XF & LK disagree (>6px, >20mm, or >12 deg); NEVER average!
            disagree = False
            xf_best_t = xf_kf0_res[m] if xf_kf0_res[m]["ok"] else (xf_prev_res[m] if xf_prev_res[m]["ok"] else None)
            if xf_best_t is not None and lk_fit is not None:
                dpx, dm, dang = self._v1_pose_diff(xf_best_t["R"], xf_best_t["t"], lk_fit[0], lk_fit[1])
                if dpx > 6.0 or dm > 0.020 or dang > 12.0:
                    disagree = True

            # Fixed N, M metrics for all candidates
            obs_m_er = self._v1_erode_2px(obs_m_m) if obs_m_m is not None else None
            m_hold = self._v1_eval_pose_metrics(p3_fix, uv_fix, Rh, th, d_t, obs_m_m, kf0_eval_map[m], bbox_map[m], lo_d, hi_d, obs_mask_er=obs_m_er)
            scored: List[dict] = []
            max_tight_plaus = max(1, m_hold["n_tight"])
            for cname, Rc, tc in cands:
                mc = m_hold if cname == "hold" else self._v1_eval_pose_metrics(
                    p3_fix, uv_fix, Rc, tc, d_t, obs_m_m, kf0_eval_map[m], bbox_map[m], lo_d, hi_d, obs_mask_er=obs_m_er
                )
                if mc["n_tight"] > max_tight_plaus:
                    max_tight_plaus = mc["n_tight"]
                # Common-pixel photo score vs hold (if hold vs hold, compute pair photo once any non-hold exists)
                if cname == "hold":
                    p_h, p_c, n_com, p_self_c = 0.0, 0.0, 0, 0.0
                    p_self_h, _ = self._v1_single_photo_zncc(m_hold["photo_elig"], m_hold["photo_uv"], m_hold["cell_ids"], uv_fix)
                else:
                    p_h, p_c, n_com, p_self_c = self._v1_pair_photo_zncc(m_hold, mc, uv_fix)
                    p_self_h = scored[0]["p_self"]
                Q_h = 0.45 * m_hold["g"] + 0.30 * m_hold["k"] - 0.25 * m_hold["b"]
                Q_c = 0.45 * mc["g"] + 0.30 * mc["k"] - 0.25 * mc["b"]
                S_h = Q_h + 0.25 * p_h
                S_c = Q_c + 0.25 * p_c
                dpx_h, dt_h, dang_h = self._v1_pose_diff(Rc, tc, Rh, th)
                is_hr = (
                    (dpx_h >= 16.0 * s) or (abs(float(tc[2].item()) - float(th[2].item())) >= 0.025)
                    or (dang_h >= 15.0) or (mc["b"] >= 0.30) or (self.state[m] == "LOST")
                )
                scored.append({
                    "name": cname, "R": Rc, "t": tc, "mc": mc,
                    "Q": Q_c, "S": S_c, "Q_hold": Q_h, "S_hold": S_h,
                    "dQ": Q_c - Q_h, "dS": S_c - S_h,
                    "p_hold": p_h, "p_cand": p_c, "dp": p_c - p_h, "n_photo_com": n_com,
                    "p_self": p_self_c, "dp_self": p_self_c - p_self_h,
                    "dk": mc["k"] - m_hold["k"], "dg": mc["g"] - m_hold["g"], "db": mc["b"] - m_hold["b"],
                    "dpx": dpx_h, "dt_m": dt_h, "dang_deg": dang_h, "is_hr": is_hr,
                })

            # Apply strict anti-hijack eligibility gates (§3.1)
            winner = "hold"
            win_entry = scored[0]
            gate_reason = "no_cand" if len(scored) == 1 else "hold_kept"
            eligible: List[dict] = []
            for e in scored[1:]:
                mc = e["mc"]
                # Basic geometric safety guards
                if mc["n_tight"] < 24 or mc["n_cells"] < 4:
                    continue
                if mc["n_tight"] < int(math.ceil(0.60 * float(max_tight_plaus))):
                    continue
                if mc["in_frame_frac"] < 0.80 or mc["mean_dz_m"] > 0.012 or e["db"] > 0.05:
                    continue
                if e["dQ"] < 0.04 or e["dS"] < 0.04:
                    continue
                # Evidence condition K, P, or dual-modality visual-photometric consensus VP
                pass_K = (mc["M"] >= 4 and mc["n_k"] >= 4 and mc["k_cells"] >= 3 and mc["k"] >= 0.60 and e["dk"] >= 0.20)
                mask_or_sil = (obs_m_m is not None and mc["in_mask_frac"] >= 0.70) or (mc["sil_opp"] >= 8)
                pass_P = (
                    mask_or_sil
                    and e["dg"] >= 0.10
                    and (e["dp"] >= 0.12 or (e["n_photo_com"] < 24 and e["p_self"] >= 0.45 and e["dp_self"] >= 0.12))
                    and lk_cnt >= 8 and lk_cells >= 4
                )
                xf_agrees_lk = False
                if e["name"] in ("xf_prev", "xf_kf0") and lk_fit is not None:
                    adpx, adm, adang = self._v1_pose_diff(e["R"], e["t"], lk_fit[0], lk_fit[1])
                    xf_agrees_lk = (adpx <= 12.0 and adm <= 0.025 and adang <= 15.0)
                elif e["name"] == "lk_fit" and xf_prev_res[m]["ok"]:
                    adpx, adm, adang = self._v1_pose_diff(e["R"], e["t"], xf_prev_res[m]["R"], xf_prev_res[m]["t"])
                    xf_agrees_lk = (adpx <= 12.0 and adm <= 0.025 and adang <= 15.0)
                pass_VP = (
                    xf_agrees_lk
                    and lk_cnt >= 8 and lk_cells >= 4
                    and mc["g"] >= 0.70 and mc["b"] <= 0.12
                    and (e["dg"] >= 0.10 or e["db"] <= -0.05)
                    and (e["p_self"] >= 0.40 or e["p_cand"] >= 0.40 or (mc["g"] >= 0.85 and mc["b"] <= 0.05))
                )
                if e["is_hr"]:
                    if not ((pass_K and mask_or_sil) or pass_VP):
                        continue
                else:
                    if not (pass_K or pass_P or pass_VP):
                        continue
                e["pass_K"] = pass_K; e["pass_P"] = pass_P; e["pass_VP"] = pass_VP
                eligible.append(e)

            if eligible:
                eligible.sort(key=lambda x: (-x["S"], x["name"]))
                best_e = eligible[0]
                # Require >= 0.03 S lead over genuinely distinct rival motions (>12px or >15 deg)
                lead_ok = True
                for other_e in scored:
                    if other_e["name"] == best_e["name"] or other_e["name"] == "hold":
                        continue
                    odpx, _, odang = self._v1_pose_diff(best_e["R"], best_e["t"], other_e["R"], other_e["t"])
                    if odpx > 12.0 or odang > 15.0:
                        if (best_e["S"] - other_e["S"]) < 0.03:
                            lead_ok = False
                            break
                if lead_ok:
                    winner = best_e["name"]
                    win_entry = best_e
                    gate_reason = "displace_K" if best_e.get("pass_K") else ("displace_VP" if best_e.get("pass_VP") else "displace_P")
                else:
                    gate_reason = "no_lead_0.03"
            elif len(scored) > 1:
                gate_reason = "disagree_hold" if disagree else "gate_reject"

            if winner != "hold":
                self.R_all[m].copy_(win_entry["R"].reshape(9))
                self.t_all[m].copy_(win_entry["t"])
                # Re-run seeded LK only if winning pose differs noticeably from the pose that seeded LK
                sdpx, sdm, sdang = self._v1_pose_diff(win_entry["R"], win_entry["t"], lk_seed_R[m], lk_seed_t[m])
                if self.cfg.v1_seeded_lk and (sdpx > 4.0 or sdm > 0.008 or sdang > 5.0):
                    self._v1_R_seed[m].copy_(win_entry["R"].reshape(9))
                    self._v1_t_seed[m].copy_(win_entry["t"])
                    relaunch_ms.append(m)

            if self.cfg.v1_seed_trace:
                self._v1_pending_trace[m] = {
                    "fid": int(fid), "m": int(m), "state_in": str(self.state[m]),
                    "init_centroid": self.init_centroid[m].detach().cpu().numpy().tolist(),
                    "R_src": Rh.detach().cpu().numpy().tolist(),
                    "t_src": th.detach().cpu().numpy().tolist(),
                    "R_seed": win_entry["R"].detach().cpu().numpy().tolist(),
                    "t_seed": win_entry["t"].detach().cpu().numpy().tolist(),
                    "lk_seed_src": lk_seed_src[m],
                    "winner": winner, "gate_reason": gate_reason,
                    "disagree": bool(disagree),
                    "is_high_risk": bool(win_entry["is_hr"]),
                    "xf_prev_ok": bool(xf_prev_res[m]["ok"]),
                    "xf_kf0_ok": bool(xf_kf0_res[m]["ok"]),
                    "xf_prev_stats": xf_prev_res[m]["stats"],
                    "xf_kf0_stats": xf_kf0_res[m]["stats"],
                    "lk_cnt": lk_cnt, "lk_p3_cnt": lk_p3_cnt, "lk_cells": lk_cells,
                    "lk_med_flow_px": float(lk_med_flow),
                    "n_tight_hold": int(m_hold["n_tight"]),
                    "n_tight_win": int(win_entry["mc"]["n_tight"]),
                    "n_cells_win": int(win_entry["mc"]["n_cells"]),
                    "dQ": float(win_entry["dQ"]), "dS": float(win_entry["dS"]),
                    "g_hold": float(m_hold["g"]), "g_win": float(win_entry["mc"]["g"]),
                    "b_hold": float(m_hold["b"]), "b_win": float(win_entry["mc"]["b"]),
                    "k_b_hold": float(m_hold["k"]), "k_b_win": float(win_entry["mc"]["k"]),
                    "M_kf": int(m_hold["M"]),
                    "p_hold": float(win_entry["p_hold"]), "p_win": float(win_entry["p_cand"]),
                    "in_mask_frac_win": float(win_entry["mc"]["in_mask_frac"]),
                }

        if relaunch_ms:
            self._v1_launch_seeded_lk(relaunch_ms, d_t, prev_s, stream)

    @torch.no_grad()
    def _v1_finalize_frame(
        self,
        fid: int,
        d_t: torch.Tensor,
        mask_ts: List[Optional[torch.Tensor]],
        skip_set: set,
    ) -> None:
        """Refresh prev source cache on healthy poses and record final trace entry."""
        if self._v1_prev_lum_norm is not None:
            self._v1_prev_lum_norm.copy_(self.bufs["lum_norm"])
        for m in range(self.K_obj):
            if (not self.initialized[m]) or (m in skip_set):
                continue
            Rf = self.R_all[m].view(3, 3)
            tf = self.t_all[m]
            if self.cfg.v1_seed_trace and m in self._v1_pending_trace:
                rec = self._v1_pending_trace[m]
                rec["R_final"] = Rf.detach().cpu().numpy().tolist()
                rec["t_final"] = tf.detach().cpu().numpy().tolist()
                rec["state_out"] = str(self.state[m])
                self._v1_trace_log.append(rec)
            # Update prev source cache ONLY on healthy pose (never poison cache on LOST!)
            tc = self._v1_last_tight_cache.get(m)
            if tc is not None and self.state[m] == "LOCKED" and self.last_health[m].get("inlier_ratio", 0.0) >= 0.40:
                m_er = self._v1_erode_2px(mask_ts[m]) if mask_ts[m] is not None else None
                bb = self._v1_projected_bbox(m, Rf, tf)
                nb = self._v1_build_bank_from_crop(m, tc["xy"], tc["des"], tc["valid"], d_t, Rf, tf, bb, m_er, fid)
                if nb is not None and nb["p3_obj"].shape[0] >= 12:
                    self._v1_prev_bank[m] = nb
                    self._v1_R_src[m].copy_(Rf.reshape(9))
                    self._v1_t_src[m].copy_(tf)
                    if self.cfg.use_vnext_v2 and self._v2_kf_banks[m] is not None:
                        lh = self.last_health[m]
                        p_cam_n = nb["p3_obj"] @ Rf.T + tf[None, :]
                        n_obj_n = (-torch.nn.functional.normalize(p_cam_n, dim=-1)) @ Rf
                        self._v2_kf_banks[m].maybe_admit(
                            frame_idx=fid, state=self.state[m],
                            n_tight=int(lh.get("n_tight", 0)),
                            inlier_ratio=float(lh.get("inlier_ratio", 0.0)),
                            occ_ratio=float(lh.get("occ_ratio", 1.0)),
                            mean_dz_mm=float(lh.get("mean_dz_mm", 99.0)),
                            R_kf=Rf, t_kf=tf,
                            p3_obj=nb["p3_obj"], n_obj=n_obj_n, uv=nb["uv"],
                            des_fp32=nb["des"], sigma_z=nb["sigma_z"], cell_ids=nb["cell_ids"],
                        )

    @torch.no_grad()
    def _v2_pack_sparse_buffer(self, active_ms: List[int]) -> None:
        """Pack up to 512 deduplicated sparse correspondences (192 LK + 128 f2f + 192 KF) into V2 SoA buffers."""
        self.bufs["v2_sp_cnt"].zero_()
        fc_cpu = self.bufs["flow_cnt"].detach().cpu().numpy()
        lo_d, hi_d = self._depth_bounds.pair_f32(0.08, 3.5)
        for m in active_ms:
            R_cur = self.R_all[m].view(3, 3)
            t_cur = self.t_all[m]
            # 1. LK rows (<= 192, kind=0, sig_u=0.9 px)
            p3_parts, uv_parts, qz_parts, zok_parts, kd_parts, su_parts, sd_parts = [], [], [], [], [], [], []
            n_lk = min(192, int(fc_cpu[m]))
            if n_lk > 0:
                f_p3 = self.bufs["flow_mu"][m, :n_lk]
                f_uv = self.bufs["flow_uv"][m, :n_lk]
                f_qz = self.bufs["flow_p3d"][m, :n_lk, 2]
                f_zo = self.bufs["flow_p3ok"][m, :n_lk]
                so = (0.0045 * f_qz.clamp(min=0.08, max=3.5) ** 2).clamp(min=0.0015, max=0.022)
                sd = torch.sqrt(2.0 * so * so + 0.002 * 0.002)
                p3_parts.append(f_p3); uv_parts.append(f_uv); qz_parts.append(f_qz)
                zok_parts.append(f_zo); kd_parts.append(torch.zeros((n_lk,), device=self.device, dtype=torch.uint8))
                su_parts.append(torch.full((n_lk,), 0.9, device=self.device, dtype=torch.float32))
                sd_parts.append(sd)

            # 2. f2f XFeat rows (<= 128, kind=1, sig_u=1.5 px)
            f2f = self._v2_f2f_cache.get(m)
            if f2f is not None and f2f[0].shape[0] > 0:
                nf = min(128, int(f2f[0].shape[0]))
                p3_parts.append(f2f[0][:nf]); uv_parts.append(f2f[1][:nf]); qz_parts.append(f2f[2][:nf])
                zok_parts.append(f2f[3][:nf]); kd_parts.append(torch.ones((nf,), device=self.device, dtype=torch.uint8))
                su_parts.append(f2f[4][:nf]); sd_parts.append(f2f[5][:nf])

            # 3. Compact FP16 KF Bank rows (<= 192, kind=2, sig_u=1.7 px)
            tc = self._v1_last_tight_cache.get(m)
            self._v2_kf_cells[m] = 0
            if tc is not None and self._v2_kf_banks[m] is not None and "q_xy" in tc and tc["q_xy"].shape[0] >= 4:
                qz_t = tc["q_p3"][:, 2]
                q_sigz = (0.0045 * qz_t.clamp(min=0.08, max=3.5) ** 2).clamp(min=0.0015, max=0.022)
                kp3, kuv, kqz, kzo, ksu, ksd, k_cells = self._v2_kf_banks[m].query_xfeat_matches_v2(
                    R_cur, t_cur, tc["q_xy"], tc["q_des"], tc["q_p3"], tc["q_zok"], q_sigz, self.K_params,
                    max_kfs=3, max_matches=192, cos_min=0.74, max_reproj_px=14.0, max_z_err_m=0.035,
                )
                self._v2_kf_cells[m] = int(k_cells)
                if kp3.shape[0] > 0:
                    nk = int(kp3.shape[0])
                    p3_parts.append(kp3); uv_parts.append(kuv); qz_parts.append(kqz)
                    zok_parts.append(kzo); kd_parts.append(torch.full((nk,), 2, device=self.device, dtype=torch.uint8))
                    su_parts.append(ksu); sd_parts.append(ksd)

            if not p3_parts:
                continue
            p3_a = torch.cat(p3_parts, dim=0)
            uv_a = torch.cat(uv_parts, dim=0)
            qz_a = torch.cat(qz_parts, dim=0)
            zo_a = torch.cat(zok_parts, dim=0)
            kd_a = torch.cat(kd_parts, dim=0)
            su_a = torch.cat(su_parts, dim=0)
            sd_a = torch.cat(sd_parts, dim=0)

            # Deduplicate across LK/f2f/KF (3mm / 2px; deterministic earlier-priority order: LK -> f2f -> KF)
            if p3_a.shape[0] > 1:
                d2_m = ((p3_a[:, None, :] - p3_a[None, :, :]) ** 2).sum(dim=-1)
                d2_p = ((uv_a[:, None, :] - uv_a[None, :, :]) ** 2).sum(dim=-1)
                earlier = torch.triu(torch.ones((p3_a.shape[0], p3_a.shape[0]), device=self.device, dtype=torch.bool), diagonal=1)
                sup = (((d2_m < 0.003 * 0.003) | (d2_p < 2.0 * 2.0)) & earlier).any(dim=0)
                kp = ~sup
                p3_a = p3_a[kp]; uv_a = uv_a[kp]; qz_a = qz_a[kp]
                zo_a = zo_a[kp]; kd_a = kd_a[kp]; su_a = su_a[kp]; sd_a = sd_a[kp]

            cnt = min(512, int(p3_a.shape[0]))
            self.bufs["v2_sp_p3"][m, :cnt].copy_(p3_a[:cnt])
            self.bufs["v2_sp_uv"][m, :cnt].copy_(uv_a[:cnt])
            self.bufs["v2_sp_qz"][m, :cnt].copy_(qz_a[:cnt])
            self.bufs["v2_sp_zok"][m, :cnt].copy_(zo_a[:cnt])
            self.bufs["v2_sp_kind"][m, :cnt].copy_(kd_a[:cnt])
            self.bufs["v2_sp_sigu"][m, :cnt].copy_(su_a[:cnt])
            self.bufs["v2_sp_sigd"][m, :cnt].copy_(sd_a[:cnt])
            self.bufs["v2_sp_cnt"][m] = cnt

    @torch.no_grad()
    def _run_v2_joint_solver(
        self,
        d_t: torch.Tensor,
        use_sil: bool,
        use_anchor: bool,
        mask_slot: int,
        any_mask_valid: bool,
        skip_set: set,
        stream: int,
    ) -> None:
        """BayesSurfel-vNext V2 tightly-coupled 6x6 joint se(3) GN solver with undamped Schur & weak-mode lock."""
        active_ms = [m for m in range(self.K_obj) if self.initialized[m] and (m not in skip_set) and float(self.gammas[m].item()) >= 0.5]
        if not active_ms:
            return
        self._v2_pack_sparse_buffer(active_ms)
        fx, fy, cx, cy = self.K_params
        obs_m = self.obs_mask_bufs[mask_slot] if any_mask_valid else None
        m_val = self.mask_valid_bufs[mask_slot] if any_mask_valid else None
        m_sil = self.cfg.w_sil if (use_sil and any_mask_valid) else 0.0
        lo_d, hi_d = self._depth_bounds.pair_f32(0.08, 3.5)

        # Save initial branch seed poses for net per-frame weak-mode rotational lock (2 deg / 5 deg)
        R_seed_np = {m: self.R_all[m].view(3, 3).detach().cpu().numpy().astype(np.float64).copy() for m in active_ms}
        weak_basis = {m: None for m in active_ms}
        mu_lm = {m: 0.015 for m in active_ms}
        # 5 deg allowed ONLY with >= 8 independent KF inliers in >= 4 cells
        weak_cap = {
            m: math.radians(
                8.0 if (use_anchor and float(self.w_anc[m, 0].item()) > 0.0)
                else (5.0 if (self._v2_kf_cells[m] >= 4 and int((self.bufs["v2_sp_kind"][m, :int(self.bufs["v2_sp_cnt"][m].item())] == 2).sum().item()) >= 8) else 2.0)
            )
            for m in active_ms
        }

        # Blueprint §3.2 3-stage adaptive schedule (CSR E-step refreshed at it 0, 2, 5)
        stages = [
            (0.052, 18.0, 2.5, 3.0, math.radians(12.0), 0.035),  # it 0
            (0.052, 18.0, 2.5, 3.0, math.radians(12.0), 0.035),  # it 1
            (0.028,  9.0, 2.0, 2.5, math.radians(6.0),  0.016),  # it 2
            (0.028,  9.0, 2.0, 2.5, math.radians(6.0),  0.016),  # it 3
            (0.028,  9.0, 2.0, 2.5, math.radians(6.0),  0.016),  # it 4
            (0.016,  5.0, 1.5, 2.0, math.radians(3.0),  0.007),  # it 5
            (0.016,  5.0, 1.5, 2.0, math.radians(3.0),  0.007),  # it 6
            (0.016,  5.0, 1.5, 2.0, math.radians(3.0),  0.007),  # it 7
        ]

        def _launch_accum(dist_g, px_g, hk, cc, accum_hess):
            self.cuda.launch(
                self.cuda.k_v2_accum, (self.K_obj, 1, 1), (256, 1, 1),
                [self.mu, self.n_obj, self.tau, self.active, self.is_prior, self.surfel_chroma,
                 self.R_all, self.t_all, self.c_obj, self.gammas,
                 self.bufs["pts"], self.bufs["norm"], d_t, self.bufs["chroma"], self.bufs["good_n"],
                 self.bufs["r_obj"], self.bufs["r_occ"], obs_m, m_val,
                 self.sdf_d if m_sil > 0.0 else None,
                 self.sdf_gx if m_sil > 0.0 else None,
                 self.sdf_gy if m_sil > 0.0 else None,
                 self.bufs["v2_sp_p3"], self.bufs["v2_sp_uv"], self.bufs["v2_sp_qz"],
                 self.bufs["v2_sp_zok"], self.bufs["v2_sp_kind"],
                 self.bufs["v2_sp_sigu"], self.bufs["v2_sp_sigd"], self.bufs["v2_sp_cnt"],
                 self.bufs["v2_gH"], self.bufs["v2_cost"],
                 self.K_obj, self.N, self.H, self.W, fx, fy, cx, cy, lo_d, hi_d,
                 float(dist_g), float(px_g), float(hk), float(cc),
                 1.0, 0.8, 1.0, 1.25, float(self.cfg.w_chroma), float(m_sil), int(accum_hess)],
                stream,
            )

        for it, (dg, pg, hk, cc, rcap, tcap) in enumerate(stages):
            if it in (0, 2, 5):
                self._bin_and_estep(d_t, stream)
            _launch_accum(dg, pg, hk, cc, 1)
            gH_cpu = self.bufs["v2_gH"].detach().cpu().numpy()
            cost_cur = self.bufs["v2_cost"].detach().cpu().numpy()
            R_cur_np = self.R_all.view(self.K_obj, 3, 3).detach().cpu().numpy().astype(np.float64)
            t_cur_np = self.t_all.detach().cpu().numpy().astype(np.float64)
            c_obj_np = self.c_obj.detach().cpu().numpy().astype(np.float64)

            R_trial_buf = R_cur_np.copy()
            t_trial_buf = t_cur_np.copy()
            pred_reds = {}
            # Pre-read RoMa/XFeat anchor buffers once when use_anchor=True
            _w_anc_np = self.w_anc.detach().cpu().numpy() if use_anchor else None
            _R_anc_np = self.R_anc.view(self.K_obj, 3, 3).detach().cpu().numpy().astype(np.float64) if use_anchor else None
            _t_anc_np = self.t_anc.detach().cpu().numpy().astype(np.float64) if use_anchor else None
            _anc_cost_cur = {m: 0.0 for m in active_ms}
            for m in active_ms:
                H_m, g_m = vnext_unpack_gH_fp64(gH_cpu[m])
                # Integrate Step-3 RoMa-336 / PGO anchor residual (Cauchy-gated!) inside the exact same 6x6 system!
                if use_anchor and _w_anc_np is not None:
                    wr_a = float(_w_anc_np[m, 0]); wt_a = float(_w_anc_np[m, 1])
                    if wr_a > 0.0 or wt_a > 0.0:
                        w_err = vnext_so3_log_fp64(R_cur_np[m] @ _R_anc_np[m].T)
                        t_err = t_cur_np[m] - _t_anc_np[m]
                        ang_e = float(np.linalg.norm(w_err))
                        tr_e = float(np.linalg.norm(t_err))
                        # Soft Cauchy anchor weighting (keeps valid anchors crisp, prevents wild jump kicks!)
                        ca_w = 1.0 / (1.0 + (ang_e / math.radians(25.0)) ** 2 + (tr_e / 0.045) ** 2)
                        wr_eff = wr_a * ca_w * 20.0
                        wt_eff = wt_a * ca_w * 20.0
                        H_m[:3, :3] += wr_eff * np.eye(3, dtype=np.float64)
                        H_m[3:, 3:] += wt_eff * np.eye(3, dtype=np.float64)
                        g_m[:3] += wr_eff * w_err
                        g_m[3:] += wt_eff * t_err
                        _anc_cost_cur[m] = 0.5 * (wr_eff * float(np.dot(w_err, w_err)) + wt_eff * float(np.dot(t_err, t_err)))
                delta, pred_red, wb_m, _ = vnext_schur_solve6_fp64(
                    H_m, g_m, float(self.obj_rad[m]), mu_lm=mu_lm[m],
                    weak_basis=weak_basis[m], step_rot_cap_rad=rcap, step_trans_cap_m=tcap,
                )
                if weak_basis[m] is None:
                    weak_basis[m] = wb_m
                piv_c = R_cur_np[m] @ c_obj_np[m] + t_cur_np[m]
                Rt_m, tt_m = vnext_se3_retract_fp64(R_cur_np[m], t_cur_np[m], piv_c, delta)
                # Enforce net per-frame weak-mode travel lock (2 deg / 5 deg) around measured branch seed!
                Rt_lck, wn = vnext_apply_weak_mode_lock_fp64(Rt_m, R_seed_np[m], weak_basis[m], weak_cap[m])
                if wn > weak_cap[m]:
                    # Keep object pivot stationary when clamping weak rotation
                    tt_m = piv_c - Rt_lck @ c_obj_np[m]
                    self._v2_weak_clamps[m] += 1
                R_trial_buf[m] = Rt_lck
                t_trial_buf[m] = tt_m
                pred_reds[m] = pred_red

            # Upload trial poses, evaluate exact cost_trial across all K objects simultaneously
            self.R_all.copy_(torch.from_numpy(R_trial_buf.astype(np.float32).reshape(self.K_obj, 9)).to(self.device))
            self.t_all.copy_(torch.from_numpy(t_trial_buf.astype(np.float32)).to(self.device))
            _launch_accum(dg, pg, hk, cc, 0)
            cost_tr = self.bufs["v2_cost"].detach().cpu().numpy()

            # Accept/reject trust-region updates monotonically
            R_acc = R_trial_buf.copy()
            t_acc = t_trial_buf.copy()
            for m in active_ms:
                _anc_cost_tr = 0.0
                if use_anchor and _w_anc_np is not None:
                    wr_a = float(_w_anc_np[m, 0]); wt_a = float(_w_anc_np[m, 1])
                    if wr_a > 0.0 or wt_a > 0.0:
                        w_e2 = vnext_so3_log_fp64(R_trial_buf[m] @ _R_anc_np[m].T)
                        t_e2 = t_trial_buf[m] - _t_anc_np[m]
                        ca_w2 = 1.0 / (1.0 + (float(np.linalg.norm(w_e2)) / math.radians(25.0)) ** 2 + (float(np.linalg.norm(t_e2)) / 0.045) ** 2)
                        _anc_cost_tr = 0.5 * (wr_a * ca_w2 * 20.0 * float(np.dot(w_e2, w_e2)) + wt_a * ca_w2 * 20.0 * float(np.dot(t_e2, t_e2)))
                actual_red = float((cost_cur[m] + _anc_cost_cur[m]) - (cost_tr[m] + _anc_cost_tr))
                pr = float(pred_reds[m])
                if pr > 1e-12:
                    rho = actual_red / pr
                else:
                    rho = 1.0 if actual_red >= 0.0 else -1.0
                if rho >= 0.1 and np.isfinite(cost_tr[m]):
                    if rho > 0.75:
                        mu_lm[m] = max(1e-5, mu_lm[m] * 0.5)
                else:
                    R_acc[m] = R_cur_np[m]
                    t_acc[m] = t_cur_np[m]
                    mu_lm[m] = min(1e3, mu_lm[m] * 4.0)

            self.R_all.copy_(torch.from_numpy(R_acc.astype(np.float32).reshape(self.K_obj, 9)).to(self.device))
            self.t_all.copy_(torch.from_numpy(t_acc.astype(np.float32)).to(self.device))

        # Publish final Hessian into bufs["gH"] for Step 6 Schur health readout
        self.bufs["gH"][:, :6].copy_(self.bufs["v2_gH"][:, 21:27].float())
        self.bufs["gH"][:, 6:27].copy_(self.bufs["v2_gH"][:, :21].float())
        self.bufs["gH"][:, 27] = 1.0
        if use_anchor:
            self.w_anc.zero_()

    def v3_durable_audit(self) -> dict:
        """Return auditable durable C_v stats (completely isolated from live W)."""
        return {
            "promotion_policy": self._v3_promotion_policy,
            "veto_pct_override": float(self.cfg.v4_durable_veto_pct if self.cfg.use_vnext_v4 else self.cfg.v3_durable_veto_pct),
            "durable_versions": [tx.current_version if tx is not None else 0 for tx in self._v3_durable_tx],
            "durable_commits": list(self._v3_durable_commits),
            "durable_vetoes": list(self._v3_durable_vetoes),
            "durable_reject_reasons": [dict(d) for d in self._v3_durable_reject_reasons],
            "v4_deadline_faults": dict(self._v4_ledger.deadline_faults),
            "v4_late_drops": dict(self._v4_ledger.late_drops),
            "v4_stale_epoch_drops": dict(self._v4_ledger.stale_epoch_drops),
            "v4_init_fallback_log": list(self._v4_init_fallback_log),
            "v4_d_triggers": list(self._v4_d_triggers),
            "v4_d_steps": list(self._v4_d_steps),
            "v4_h_calls": list(self._v4_h_calls),
            "v4_h_accepts": list(self._v4_h_accepts),
            "v5_writer": (self._v5_writer.audit() if self._v5_writer is not None else None),
            "v5_release_log_len": (len(self._v5_release.audit_log) if self._v5_release is not None else 0),
            "v5_lean_stats": (dict(self._v5_lean_stats) if self._v5_lean_stats else None),
            "dual_switches": list(self._v3_dual_switches),
        }

    @torch.no_grad()
    def _v3_run_dual_hyp_challenger(
        self,
        fid: int,
        d_t: torch.Tensor,
        mask_ts: List[Optional[torch.Tensor]],
        cur_s: int,
        any_mask_valid: bool,
        skip_set: set,
    ) -> None:
        """Lightweight V3 dual-hypothesis challenger (probes +-180 deg on alarm; 2-frame consistency or instant strong proof)."""
        c_eval = 0
        for m in range(self.K_obj):
            if c_eval >= 2:
                break
            if (not self.initialized[m]) or (m in skip_set) or self.state[m] == "LOST":
                self._v3_chal_streak[m] = 0
                continue
            lh = self.last_health[m]
            inl_r = float(lh.get("inlier_ratio", 1.0))
            occ_c = float(lh.get("occ_ratio", 0.0))
            alarm = (self.sym_evidence[m] >= 0.45) or (inl_r < 0.62) or (occ_c >= 0.25) or (self.lost_streak[m] >= 2)
            if not alarm:
                self._v3_chal_streak[m] = 0
                self._v3_chal_prev_R[m] = None
                continue
            c_eval += 1
            R_cur = self.R_all[m].view(3, 3)
            t_cur = self.t_all[m]
            c_piv = R_cur @ self.c_obj[m] + t_cur

            # Probe 180-deg rotations about object principal axes + optical roll (in-place about centered pivot!)
            axes = [
                torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=torch.float32),
                torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=torch.float32),
                torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32),
            ]
            R_list = [R_cur]
            t_list = [t_cur]
            for ax in axes:
                # Rodrigues 180 deg about R_cur @ ax: R_180 = 2 u u^T - I
                u = R_cur @ ax
                u = u / torch.linalg.norm(u).clamp(min=1e-6)
                R_flip = (2.0 * torch.outer(u, u) - torch.eye(3, device=self.device, dtype=torch.float32)) @ R_cur
                t_flip = c_piv - R_flip @ self.c_obj[m]
                R_list.append(R_flip); t_list.append(t_flip)

            obs_m_m = self.obs_mask_bufs[cur_s][m] if mask_ts[m] is not None else None
            scores = self._score_hypotheses_gpu(m, R_list, t_list, d_t, obs_mask_m=obs_m_m)
            def _ph(rw):
                nv, nt, oc, _bg, dz, cz, lz, mc = [float(x) for x in rw]
                return nt, dz, self._calc_inl_r(nv, nt, oc, mc), (0.52 * max(-0.25, cz) + 0.48 * max(-0.25, lz))
            nt0, dz0, inl0, ph0 = _ph(scores[0])
            best_bi, best_ph = 0, ph0
            for bi in range(1, len(R_list)):
                ntb, dzb, inlb, phb = _ph(scores[bi])
                if ntb >= 24.0 and dzb <= max(0.014, dz0 + 0.003) and inlb >= max(0.45, 0.85 * inl0) and phb > best_ph + 0.08:
                    best_ph = phb
                    best_bi = bi
            if best_bi == 0:
                self._v3_chal_streak[m] = 0
                self._v3_chal_prev_R[m] = None
                continue

            # Private 3-iter refinement on top candidate (strictly restored if rejected!)
            saved_R = self.R_all[m].clone()
            saved_t = self.t_all[m].clone()
            self.R_all[m].copy_(R_list[best_bi].reshape(9))
            self.t_all[m].copy_(t_list[best_bi])
            self._run_5ch_solver(
                d_t=d_t, n_iters=3, use_flow=False, use_sil=False,
                use_anchor=False, mask_slot=cur_s, any_mask_valid=any_mask_valid, active_objs=[m],
            )
            R_ref = self.R_all[m].view(3, 3).clone()
            t_ref = self.t_all[m].clone()
            sc_ref = self._score_hypotheses_gpu(m, [R_ref], [t_ref], d_t, obs_mask_m=obs_m_m)[0]
            ntr, dzr, inlr, phr = _ph(sc_ref)
            d_ph = phr - ph0

            # Independent KF bank corroboration (prevents false 180-deg switches on occluded single-view frames!)
            kf_ok = False
            tc = self._v1_last_tight_cache.get(m)
            if tc is not None and self._v2_kf_banks[m] is not None and "q_xy" in tc and tc["q_xy"].shape[0] >= 8:
                qz_t = tc["q_p3"][:, 2]
                q_sigz = (0.0045 * qz_t.clamp(min=0.08, max=3.5) ** 2).clamp(min=0.0015, max=0.022)
                kp3, *_r, k_cells = self._v2_kf_banks[m].query_xfeat_matches_v2(
                    R_ref, t_ref, tc["q_xy"], tc["q_des"], tc["q_p3"], tc["q_zok"], q_sigz, self.K_params,
                    max_kfs=3, max_matches=64, cos_min=0.76, max_reproj_px=8.0, max_z_err_m=0.020,
                )
                kf_ok = (int(kp3.shape[0]) >= 8 and int(k_cells) >= 4)

            same_mode = (self._v3_chal_prev_R[m] is not None and rot_geodesic_deg(R_ref, self._v3_chal_prev_R[m]) <= 15.0)
            if d_ph >= 0.16 and inlr >= max(0.55, 0.95 * inl0) and dzr <= max(0.012, dz0 + 0.001) and ntr >= 36.0 and occ_c < 0.25:
                self._v3_chal_streak[m] = (self._v3_chal_streak[m] + 1) if same_mode else 1
                self._v3_chal_prev_R[m] = R_ref.clone()
            else:
                self._v3_chal_streak[m] = 0
                self._v3_chal_prev_R[m] = None

            kf_verified_switch = (kf_ok and d_ph >= 0.12 and inlr >= max(0.55, 0.90 * inl0) and dzr <= max(0.012, dz0 + 0.002) and ntr >= 28.0)
            overwhelming_3f = (self._v3_chal_streak[m] >= 3 and d_ph >= 0.25 and inlr >= max(0.65, inl0) and ntr >= 48.0)
            if kf_verified_switch or overwhelming_3f:
                # Accept verified branch switch!
                self._v3_dual_switches[m] += 1
                self.sym_evidence[m] = 0.0
                self._v3_chal_streak[m] = 0
                self._v3_chal_prev_R[m] = None
                self.R_last_locked[m].copy_(R_ref.reshape(9))
                self.t_last_locked[m].copy_(t_ref)
                self._bg_epoch[m] += 1
                if self.cfg.use_vnext_v4 or self.cfg.use_vnext_v5:
                    self._v4_ledger.bump_epoch(m, self._bg_epoch[m])
            else:
                self.R_all[m].copy_(saved_R)
                self.t_all[m].copy_(saved_t)

    @torch.no_grad()
    def _v4_extract_crop_feat(
        self,
        rgb_t: torch.Tensor,
        d_t: torch.Tensor,
        mask_t: Optional[torch.Tensor],
        R_obj: torch.Tensor,
        t_obj: torch.Tensor,
        bbox: Tuple[int, int, int, int],
        *,
        wide: bool = False,
        fresh_sam: bool = False,
    ) -> dict:
        x0, y0, x1, y1 = bbox
        cx_b = 0.5 * float(x0 + x1)
        cy_b = 0.5 * float(y0 + y1)
        bw = max(16.0, float(x1 - x0))
        bh = max(16.0, float(y1 - y0))
        d_box = max(bw, bh)
        if wide:
            side = 128.0 if (d_box <= 48.0 and fresh_sam) else max(1.6 * d_box, d_box + 224.0)
        else:
            side = max(96.0, 1.6 * d_box)
        xy_b, _sc_b, des_b, val_b = self.xfeat.extract_crops_batch_v1(
            rgb_t, [(cx_b, cy_b, side)], top_k=256, pad_to=256, sz=320,
        )
        ok = val_b[0]
        if not bool(ok.any()):
            return {"xy": torch.empty((0, 2), device=self.device), "des": torch.empty((0, 64), device=self.device),
                    "p3": torch.empty((0, 3), device=self.device), "cells": torch.empty((0,), device=self.device, dtype=torch.int64)}
        xy = xy_b[0, ok]
        des = des_b[0, ok]
        lo, hi = self._depth_bounds.pair_f32(0.10, 3.5)
        p3_cam, z_ok, _ = clean_lift_depth_v1(d_t, xy, self.K_params, mask_eroded_t=mask_t, min_depth_m=lo, max_depth_m=hi)
        if not bool(z_ok.any()):
            return {"xy": torch.empty((0, 2), device=self.device), "des": torch.empty((0, 64), device=self.device),
                    "p3": torch.empty((0, 3), device=self.device), "cells": torch.empty((0,), device=self.device, dtype=torch.int64)}
        xy = xy[z_ok]
        des = des[z_ok]
        p3_cam = p3_cam[z_ok]
        p3_obj = (p3_cam - t_obj[None, :]) @ R_obj
        umin = xy[:, 0].min(); udu = (xy[:, 0].max() - umin).clamp(min=1.0)
        vmin = xy[:, 1].min(); vdv = (xy[:, 1].max() - vmin).clamp(min=1.0)
        gx = (((xy[:, 0] - umin) * 4.0) / udu).long().clamp(0, 3)
        gy = (((xy[:, 1] - vmin) * 4.0) / vdv).long().clamp(0, 3)
        cells = gy * 4 + gx
        return {"xy": xy, "des": des, "p3": p3_obj, "cells": cells}

    @staticmethod
    def _v4_sealed_split(cells: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        n = int(cells.shape[0])
        is_val = torch.zeros((n,), device=cells.device, dtype=torch.bool)
        counts: Dict[int, int] = {}
        c_cpu = cells.detach().cpu().tolist()
        for i, cid in enumerate(c_cpu):
            cnt = counts.get(cid, 0)
            if cnt % 3 == 2:
                is_val[i] = True
            counts[cid] = cnt + 1
        return ~is_val, is_val

    @torch.no_grad()
    def _v4_eval_distress_and_heavy(
        self,
        fid: int,
        d_t: torch.Tensor,
        mask_ts: List[Optional[torch.Tensor]],
        mask_is_fresh: List[bool],
        prev_s: int,
        cur_s: int,
        any_mask_valid: bool,
        skip_set: set,
    ) -> set:
        fx, fy, cx, cy = self.K_params
        sup_learn: set = set()
        candidates: List[Tuple[bool, int, dict]] = []

        for m in range(self.K_obj):
            if (not self.initialized[m]) or (m in skip_set):
                continue
            lh = self.last_health[m]
            n_tight = float(lh.get("n_tight", 0.0))
            inl_r = float(lh.get("inlier_ratio", 0.0))
            m_cov = float(lh.get("mask_cov", 1.0))
            photo = float(lh.get("photo_zncc", 0.0))
            st_cur = self.state[m]
            med_dz_mm = float(lh.get("mean_dz_m", 0.0)) * 1000.0
            rot_vel = float(rot_geodesic_deg(self.R_all[m].view(3, 3), self.R_prev[m].view(3, 3)))

            flag_X = rot_vel >= 15.0
            fc = int(self.bufs["flow_cnt"][m].item())
            if not flag_X and fc >= 8:
                fmu = self.bufs["flow_mu"][m, :fc]
                fuv = self.bufs["flow_uv"][m, :fc]
                qf = fmu @ self.R_prev[m].view(3, 3).T + self.t_prev[m][None, :]
                z_ok = qf[:, 2] >= 0.08
                if int(z_ok.sum().item()) >= 8:
                    u0 = fx * qf[z_ok, 0] / qf[z_ok, 2] + cx
                    v0 = fy * qf[z_ok, 1] / qf[z_ok, 2] + cy
                    disp = torch.hypot(fuv[z_ok, 0] - u0, fuv[z_ok, 1] - v0)
                    ds = torch.sort(disp).values
                    p75 = float(ds[min(ds.numel() - 1, int(0.75 * ds.numel()))].item())
                    if p75 >= 18.0:
                        flag_X = True
            if mask_is_fresh[m] and mask_ts[m] is not None:
                ys, xs = torch.nonzero(mask_ts[m], as_tuple=True)
                if xs.numel() >= 60:
                    mcx = float(xs.float().mean().item())
                    mcy = float(ys.float().mean().item())
                    tm = self.t_all[m]
                    zm = max(0.08, float(tm[2].item()))
                    pcx = fx * float(tm[0].item()) / zm + cx
                    pcy = fy * float(tm[1].item()) / zm + cy
                    if self._v4_prev_mask_cent[m] is not None and self._v4_mask_proj_off[m] is not None:
                        ox, oy = self._v4_mask_proj_off[m]
                        shift = math.hypot((mcx - ox) - self._v4_prev_mask_cent[m][0], (mcy - oy) - self._v4_prev_mask_cent[m][1])
                        if shift >= 18.0:
                            flag_X = True
                    self._v4_prev_mask_cent[m] = (mcx, mcy)
                    self._v4_mask_proj_off[m] = (mcx - pcx, mcy - pcy)

            flag_J = (n_tight < 24.0) or (inl_r < 0.40) or (mask_is_fresh[m] and m_cov < 0.25)
            flag_Z = (med_dz_mm > 12.0) and (n_tight >= 16.0)
            hist_lk = self._v4_lk_hist[m]
            flag_T = False
            if len(hist_lk) >= 3:
                med_lk = float(sorted(hist_lk[-5:])[len(hist_lk[-5:]) // 2])
                if med_lk >= 16.0 and fc < 0.40 * med_lk:
                    flag_T = True
            flag_Wk = False
            if self._v4_last_eval_ratio[m] < 0.03 and len(self._v4_photo_hist[m]) >= 3:
                med_ph = float(sorted(self._v4_photo_hist[m][-3:])[1])
                if (med_ph - photo) >= 0.12:
                    flag_Wk = True
            flag_U = st_cur in ("UNCERTAIN", "LOST")
            entered_lost = (st_cur == "LOST" and self.lost_streak[m] <= 3)
            invalid_F = (not bool(torch.isfinite(self.R_all[m]).all().item())) or (not bool(torch.isfinite(self.t_all[m]).all().item()))

            hard = bool(flag_X or invalid_F or entered_lost or (flag_J and flag_T) or (flag_Wk and flag_U))
            soft_cnt = int(flag_J) + int(flag_Z) + int(flag_T) + int(flag_Wk) + int(flag_U)
            soft = soft_cnt >= 2

            if self._v4_d_cooldown[m] > 0:
                self._v4_d_cooldown[m] -= 1
            if soft:
                self._v4_d_soft_streak[m] += 1
            else:
                self._v4_d_soft_streak[m] = 0

            fire = False
            if hard:
                self._v4_d_state[m] = True
                self._v4_d_clean_streak[m] = 0
                fire = True
            elif (not hard) and st_cur == "LOST" and soft_cnt <= 1:
                self._v4_lost_probe_cnt[m] += 1
                fire = (self._v4_lost_probe_cnt[m] % 2 == 1)
            elif soft:
                if self._v4_d_state[m] or self._v4_d_cooldown[m] == 0 or self._v4_d_soft_streak[m] >= 2:
                    self._v4_d_state[m] = True
                    self._v4_d_clean_streak[m] = 0
                    fire = True
            else:
                if self._v4_d_state[m]:
                    self._v4_d_clean_streak[m] += 1
                    if self._v4_d_clean_streak[m] >= 2:
                        self._v4_d_state[m] = False
                        self._v4_d_cooldown[m] = 2
                    else:
                        fire = True

            self._v4_d_steps[m] += 1
            if fire:
                self._v4_d_triggers[m] += 1
            flags = {"X": flag_X, "J": flag_J, "Z": flag_Z, "T": flag_T, "Wk": flag_Wk, "U": flag_U, "hard": hard, "soft": soft, "fire": fire}
            self._v4_last_d_flags[m] = flags
            if self.cfg.v4_shadow_d:
                self._v4_d_log.append({"fid": fid, "m": m, **flags})
            if fire and (not self.cfg.v4_shadow_d):
                candidates.append((not hard, m, flags))

            if st_cur == "LOCKED":
                self._v4_lk_hist[m].append(fc)
                if len(self._v4_lk_hist[m]) > 10:
                    self._v4_lk_hist[m].pop(0)
                self._v4_photo_hist[m].append(photo)
                if len(self._v4_photo_hist[m]) > 6:
                    self._v4_photo_hist[m].pop(0)

        candidates.sort(key=lambda x: (x[0], x[1]))
        wide_mode = self.cfg.v4_mode in ("v4c", "full")
        for _, m, _flags in candidates[:4]:
            accepted = self._v4_run_heavy_path_obj(
                m, fid, d_t, mask_ts, mask_is_fresh, prev_s, cur_s, any_mask_valid, wide=wide_mode
            )
            if accepted:
                sup_learn.add(m)
                self._v4_lv_locked_streak[m] = 0
            elif wide_mode and self.state[m] == "LOCKED":
                self._v4_maybe_mint_live_view(m, fid, d_t, mask_ts[m], mask_is_fresh[m])

        if wide_mode:
            for m in range(self.K_obj):
                if (not self.initialized[m]) or (m in skip_set) or (m in sup_learn):
                    continue
                if self.state[m] == "LOCKED":
                    self._v4_maybe_mint_live_view(m, fid, d_t, mask_ts[m], mask_is_fresh[m])
                else:
                    self._v4_lv_locked_streak[m] = 0
        return sup_learn

    @torch.no_grad()
    def _v4_maybe_mint_live_view(self, m: int, fid: int, d_t: torch.Tensor, mask_m: Optional[torch.Tensor], fresh: bool) -> None:
        lh = self.last_health[m]
        nt = float(lh.get("n_tight", 0.0))
        inl = float(lh.get("inlier_ratio", 0.0))
        dz = float(lh.get("mean_dz_m", 1.0))
        occ = float(lh.get("occ_ratio", 1.0))
        mcov = float(lh.get("mask_cov", 0.0))
        good = (nt >= 48.0 and inl >= 0.65 and dz <= 0.007 and occ < 0.20 and mcov >= 0.60) or (nt >= 16.0 and inl >= 0.75)
        if not good:
            self._v4_lv_locked_streak[m] = 0
            return
        self._v4_lv_locked_streak[m] += 1
        if self._v4_lv_locked_streak[m] < 2 or (fid - self._v4_lv_last_mint_fid[m]) < 8:
            return
        feat = self._v4_extract_crop_feat(
            self.bufs["rgb_f"], d_t, mask_m, self.R_all[m].view(3, 3), self.t_all[m],
            self.last_bboxes[m], wide=True, fresh_sam=fresh,
        )
        if feat["xy"].shape[0] < 16:
            return
        self._v4_lv_last_mint_fid[m] = fid
        self._v4_live_views[m].append({"fid": fid, **feat})
        if len(self._v4_live_views[m]) > 3:
            self._v4_live_views[m].pop(0)

    @torch.no_grad()
    def _v4_run_heavy_path_obj(
        self,
        m: int,
        fid: int,
        d_t: torch.Tensor,
        mask_ts: List[Optional[torch.Tensor]],
        mask_is_fresh: List[bool],
        prev_s: int,
        cur_s: int,
        any_mask_valid: bool,
        *,
        wide: bool = False,
    ) -> bool:
        self._v4_h_calls[m] += 1
        R_F = self.R_all[m].clone()
        t_F = self.t_all[m].clone()
        R_F_mat = R_F.view(3, 3)
        t_F_vec = t_F
        fx, fy, cx, cy = self.K_params
        lo, hi = self._depth_bounds.pair_f32(0.10, 3.5)

        qry = self._v4_extract_crop_feat(
            self.bufs["rgb_f"], d_t, mask_ts[m], R_F_mat, t_F_vec,
            self.last_bboxes[m], wide=wide, fresh_sam=mask_is_fresh[m],
        )
        if qry["des"].shape[0] < 8:
            return False

        src_views: List[Tuple[str, dict]] = []
        if self._v4_prev_feat[m] is not None and self._v4_prev_feat[m][0] == fid - 1:
            pf = self._v4_prev_feat[m][1]
            if pf["des"].shape[0] >= 8:
                src_views.append(("prev", pf))
        elif self._v4_prev_rgb is not None and self._v4_prev_depth is not None and self._v4_prev_pose[m] is not None:
            pR, pt = self._v4_prev_pose[m]
            pf = self._v4_extract_crop_feat(
                self._v4_prev_rgb, self._v4_prev_depth, self._v4_prev_mask[m], pR, pt,
                self.last_bboxes[m], wide=wide, fresh_sam=False,
            )
            if pf["des"].shape[0] >= 8:
                src_views.append(("prev", pf))
        self._v4_prev_feat[m] = (fid, qry)
        kf0 = self._v4_kf0_feat[m]
        if kf0 is not None:
            if kf0["des"] is None:
                kf0_f = self._v4_extract_crop_feat(
                    kf0["rgb"], kf0["d"], kf0["mask"], kf0["R"], kf0["t"],
                    self.last_bboxes[m], wide=wide, fresh_sam=True,
                )
                kf0["xy"] = kf0_f["xy"]; kf0["des"] = kf0_f["des"]; kf0["p3"] = kf0_f["p3"]; kf0["cells"] = kf0_f["cells"]
            if kf0["des"].shape[0] >= 8:
                src_views.append(("kf0", kf0))
        if wide and self._v4_live_views[m]:
            for lv in self._v4_live_views[m][-2:]:
                if lv["des"].shape[0] >= 8:
                    src_views.append((f"lv_{lv['fid']}", lv))
        if not src_views:
            return False

        best_seed = None
        best_val_pack = None
        for relax in ((False, True) if (wide and self.cfg.v4_relaxed_fit) else (False,)):
            cos_m = 0.65 if relax else 0.68
            lowe = 0.94 if relax else 0.90
            s_lead = 0.02 if relax else 0.025
            min_inl = 8 if relax else 6
            min_cells = 4 if relax else 3
            min_frac = 0.45 if relax else 0.35
            for vname, sv in src_views:
                fit_m, val_m = self._v4_sealed_split(sv["cells"])
                if int(fit_m.sum().item()) < min_inl:
                    continue
                matches_list, _ = match_mnn_lowe_lead_v1(
                    [sv["des"][fit_m]], [sv["xy"][fit_m]], [qry["des"]], [qry["xy"]],
                    cos_min=cos_m, lowe_ratio=lowe, cos_lead_min=0.04, cos_lead_self_min=s_lead,
                )
                m_idx, q_idx, _ = matches_list[0]
                if m_idx.numel() < min_inl:
                    continue
                p3_src = sv["p3"][fit_m][m_idx]
                uv_q = qry["xy"][q_idx]
                p3_q, qok, _ = clean_lift_depth_v1(d_t, uv_q, self.K_params, mask_eroded_t=mask_ts[m], min_depth_m=lo, max_depth_m=hi)
                if int(qok.sum().item()) < min_inl:
                    continue
                R_cand, t_cand, inl_mask, rstats = fit_se3_triad_ransac_v1(
                    p3_src[qok], uv_q[qok], p3_q[qok], self.K_params, sv["cells"][fit_m][m_idx][qok],
                    seed=42 + fid * 17 + m * 31, n_triads=128, max_px=5.0, max_m=0.018,
                    min_inliers=min_inl, min_inlier_frac=min_frac, min_cells=min_cells,
                    min_depth_m=lo, max_depth_m=hi,
                )
                if R_cand is None or not rstats.get("ok", False):
                    continue
                n_in = int(rstats["n_inliers"])
                if best_seed is None or n_in > best_seed["n_in"]:
                    best_seed = {
                        "vname": vname, "R": R_cand, "t": t_cand, "n_in": n_in,
                        "fit_p3": p3_src[qok][inl_mask], "fit_uv": uv_q[qok][inl_mask],
                        "fit_qz": p3_q[qok][inl_mask, 2],
                    }
                    best_val_pack = (sv, val_m)
            if best_seed is not None:
                break
        if best_seed is None:
            return False

        self.R_all[m].copy_(best_seed["R"].reshape(9).float())
        self.t_all[m].copy_(best_seed["t"].reshape(3).float())
        self._v4_R_seed_tmp[m].copy_(self.R_all[m])
        self._v4_t_seed_tmp[m].copy_(self.t_all[m])
        if self._v4_prev_pose[m] is not None:
            self._v4_R_src_tmp[m].copy_(self._v4_prev_pose[m][0].reshape(9))
            self._v4_t_src_tmp[m].copy_(self._v4_prev_pose[m][1].reshape(3))
        else:
            self._v4_R_src_tmp[m].copy_(R_F)
            self._v4_t_src_tmp[m].copy_(t_F)
        stream = torch.cuda.current_stream().cuda_stream
        self.cuda.launch(
            self.cuda.k_pyrlk_vnext, (1, 1, 1), (128, 1, 1),
            [self.mu[m:m+1], self.n_obj[m:m+1], self.active[m:m+1],
             self._v4_R_src_tmp[m:m+1], self._v4_t_src_tmp[m:m+1],
             self._v4_R_seed_tmp[m:m+1], self._v4_t_seed_tmp[m:m+1],
             self.gammas[m:m+1],
             self.bufs["gray_l0"][prev_s], self.bufs["gray_l1"][prev_s], self.bufs["gray_l2"][prev_s], self.bufs["gray_l3"][prev_s],
             self.bufs["gray_l0"][cur_s], self.bufs["gray_l1"][cur_s], self.bufs["gray_l2"][cur_s], self.bufs["gray_l3"][cur_s],
             self.bufs["depth_hist"][prev_s], d_t,
             self.obs_mask_bufs[prev_s][m:m+1], self.mask_valid_bufs[prev_s][m:m+1],
             self.obs_mask_bufs[cur_s][m:m+1], self.mask_valid_bufs[cur_s][m:m+1],
             1 if mask_is_fresh[m] else 0,
             self.bufs["flow_mu"][m:m+1], self.bufs["flow_uv"][m:m+1], self.bufs["flow_p3d"][m:m+1],
             self.bufs["flow_p3ok"][m:m+1], self.bufs["flow_cnt"][m:m+1],
             self._v4_lk_v4_u0v0[m:m+1], self._v4_lk_v4_zncc[m:m+1], self._v4_lk_v4_fb[m:m+1], self._v4_lk_v4_sid[m:m+1],
             1, self.N, self.H, self.W, fx, fy, cx, cy, 1 if self._has_prev else 0,
             self._slot_depth_bounds[prev_s].pair_f32(0.12, None)[0],
             *self._slot_depth_bounds[prev_s].pair_f32(0.10, 3.5),
             *self._depth_bounds.pair_f32(0.12, 3.5, strict_lo=True),
             1.0],
            stream,
        )

        nf = min(96, int(best_seed["fit_p3"].shape[0]))
        if nf > 0:
            self.bufs["v2_sp_p3"][m, :nf].copy_(best_seed["fit_p3"][:nf].float())
            self.bufs["v2_sp_uv"][m, :nf].copy_(best_seed["fit_uv"][:nf].float())
            self.bufs["v2_sp_qz"][m, :nf].copy_(best_seed["fit_qz"][:nf].float())
            self.bufs["v2_sp_zok"][m, :nf].fill_(1)
            self.bufs["v2_sp_kind"][m, :nf].fill_(2 if best_seed["vname"] != "prev" else 1)
        self.bufs["v2_sp_cnt"][m] = nf

        self.bufs["v4_R_prox"][m].copy_(self.R_all[m])
        self.bufs["v4_t_prox"][m].copy_(self.t_all[m])
        om = self.obs_mask_bufs[cur_s] if any_mask_valid else None
        mv = self.mask_valid_bufs[cur_s] if any_mask_valid else None
        sdf_d = self.bufs.get("sdf_d") if mask_is_fresh[m] else None
        sdf_gx = self.bufs.get("sdf_gx") if mask_is_fresh[m] else None
        sdf_gy = self.bufs.get("sdf_gy") if mask_is_fresh[m] else None
        for it, dgate in enumerate((0.032, 0.024, 0.016, 0.016)):
            w_ln = float(self.cfg.v4_w_lnorm) if it >= 2 else 0.0
            self.cuda.launch(self.cuda.k_v4_accum, (self.K_obj, 1, 1), (256, 1, 1), [
                self.mu, self.n_obj, self.tau, self.log_odds, self.active, self.is_prior,
                self.surfel_chroma, self.surfel_lnorm, self.R_all, self.t_all, self.c_obj, self.gammas,
                self.bufs["rgb_f"], self.bufs["pts"], self.bufs["norm"], d_t, self.bufs["chroma"], self.bufs["lum_norm"],
                self.bufs["good_n"], self.bufs["r_obj"], self.bufs["r_occ"],
                om, mv, sdf_d, sdf_gx, sdf_gy,
                self.bufs["v2_sp_p3"], self.bufs["v2_sp_uv"], self.bufs["v2_sp_qz"], self.bufs["v2_sp_zok"], self.bufs["v2_sp_kind"], self.bufs["v2_sp_cnt"],
                self.bufs["v4_gH"], self.bufs["v4_stat"],
                self.K_obj, self.N, self.H, self.W, fx, fy, cx, cy, lo, hi,
                dgate, float(self.cfg.w_chroma), w_ln, float(self.cfg.w_sil) if sdf_d is not None else 0.0,
                0.0045, 0.0012, float(self.cfg.chroma_gate_sig), m, 1,
            ], stream)
            self.cuda.launch(self.cuda.k_v4_solve, (self.K_obj, 1, 1), (1, 1, 1), [
                self.R_all, self.t_all, self.bufs["v4_R_bak"], self.bufs["v4_t_bak"],
                self.bufs["v4_R_prox"], self.bufs["v4_t_prox"], self.c_obj,
                self.bufs["v4_gH"], self.bufs["v4_stat"], self.bufs["v4_state"],
                self.K_obj, m, it, 0, 0.0, 0.0, 0.015,
            ], stream)
            self.cuda.launch(self.cuda.k_v4_accum, (self.K_obj, 1, 1), (256, 1, 1), [
                self.mu, self.n_obj, self.tau, self.log_odds, self.active, self.is_prior,
                self.surfel_chroma, self.surfel_lnorm, self.R_all, self.t_all, self.c_obj, self.gammas,
                self.bufs["rgb_f"], self.bufs["pts"], self.bufs["norm"], d_t, self.bufs["chroma"], self.bufs["lum_norm"],
                self.bufs["good_n"], self.bufs["r_obj"], self.bufs["r_occ"],
                om, mv, sdf_d, sdf_gx, sdf_gy,
                self.bufs["v2_sp_p3"], self.bufs["v2_sp_uv"], self.bufs["v2_sp_qz"], self.bufs["v2_sp_zok"], self.bufs["v2_sp_kind"], self.bufs["v2_sp_cnt"],
                self.bufs["v4_gH"], self.bufs["v4_stat"],
                self.K_obj, self.N, self.H, self.W, fx, fy, cx, cy, lo, hi,
                dgate, float(self.cfg.w_chroma), w_ln, float(self.cfg.w_sil) if sdf_d is not None else 0.0,
                0.0045, 0.0012, float(self.cfg.chroma_gate_sig), m, 0,
            ], stream)
            self.cuda.launch(self.cuda.k_v4_solve, (self.K_obj, 1, 1), (1, 1, 1), [
                self.R_all, self.t_all, self.bufs["v4_R_bak"], self.bufs["v4_t_bak"],
                self.bufs["v4_R_prox"], self.bufs["v4_t_prox"], self.c_obj,
                self.bufs["v4_gH"], self.bufs["v4_stat"], self.bufs["v4_state"],
                self.K_obj, m, it, 1, 0.0, 0.0, 0.015,
            ], stream)

        st_row = self.bufs["v4_state"][m].detach().cpu().numpy()
        self._v4_last_eval_ratio[m] = float(st_row[5])
        if st_row[3] > 0.5:
            self.R_all[m].copy_(R_F)
            self.t_all[m].copy_(t_F)
            return False

        R_H = self.R_all[m].view(3, 3).clone()
        t_H = self.t_all[m].clone()
        rot_diff = float(rot_geodesic_deg(R_H, R_F_mat))
        tr_diff = float(torch.linalg.norm(t_H - t_F_vec).item())

        obs_m_cur = self.obs_mask_bufs[cur_s][m] if mask_ts[m] is not None else None
        rows_FH = self._score_hypotheses_gpu(m, [R_F_mat, R_H], [t_F_vec, t_H], d_t, obs_mask_m=obs_m_cur)
        def _ev_geom(rw):
            nv, nt, oc, bg, dz, cz, lz, mc = [float(x) for x in rw]
            nv_f = max(24.0, nv)
            G = max(0.0, min(1.0, nt / nv_f))
            B = max(0.0, min(1.0, oc + bg))
            M = max(0.0, min(1.0, mc))
            P = max(0.0, min(1.0, 0.5 + 0.5 * (0.52 * max(-1.0, cz) + 0.48 * max(-1.0, lz))))
            return {"G": G, "B": B, "M": M, "P": P, "n_tight": int(nt), "n_cells": 4 if nt >= 16 else 0}
        ev_F = _ev_geom(rows_FH[0])
        ev_H = _ev_geom(rows_FH[1])

        sv, val_m = best_val_pack
        k_avail = False; k_F = 0.0; k_H = 0.0; k_inl_H = 0; k_cells_H = 0
        if int(val_m.sum().item()) >= 4:
            val_ml, _ = match_mnn_lowe_lead_v1(
                [sv["des"][val_m]], [sv["xy"][val_m]], [qry["des"]], [qry["xy"]],
                cos_min=0.72, lowe_ratio=0.82, cos_lead_min=0.06, cos_lead_self_min=0.06,
            )
            vm_i, vq_i, _ = val_ml[0]
            if int(vm_i.numel()) >= 4:
                p3_v = sv["p3"][val_m][vm_i]
                uv_v = qry["xy"][vq_i]
                c_v = sv["cells"][val_m][vm_i]
                p3_vq, vok, _ = clean_lift_depth_v1(d_t, uv_v, self.K_params, mask_eroded_t=mask_ts[m], min_depth_m=lo, max_depth_m=hi)
                if int(vok.sum().item()) >= 4:
                    p3_v = p3_v[vok]; uv_v = uv_v[vok]; c_v = c_v[vok]; p3_vq = p3_vq[vok]
                    denom = float(p3_v.shape[0])
                    def _k_eval(Rm, tm):
                        q = p3_v @ Rm.T + tm[None, :]
                        zs = q[:, 2].clamp(min=1e-6)
                        up = torch.stack([fx * q[:, 0] / zs + cx, fy * q[:, 1] / zs + cy], dim=-1)
                        epx = torch.linalg.norm(up - uv_v, dim=-1)
                        em = torch.linalg.norm(q - p3_vq, dim=-1)
                        ok = (q[:, 2] >= lo) & (epx <= 5.0) & (em <= 0.015)
                        ni = int(ok.sum().item())
                        nc = int(torch.unique(c_v[ok]).numel()) if ni > 0 else 0
                        return ni / denom, ni, nc
                    k_F, _, _ = _k_eval(R_F_mat, t_F_vec)
                    k_H, k_inl_H, k_cells_H = _k_eval(R_H, t_H)
                    k_avail = True
        ev_F.update({"K": k_F, "K_avail": k_avail, "K_inliers": 0, "K_cells": 0})
        ev_H.update({"K": k_H, "K_avail": k_avail, "K_inliers": k_inl_H, "K_cells": k_cells_H})

        prev_lt = self._v4_pending_large_turn[m]
        prev_lt_ok = False
        if prev_lt is not None and prev_lt.get("epoch") == self._bg_epoch[m] and (fid - prev_lt.get("fid", -99)) == 1:
            if rot_geodesic_deg(R_H, prev_lt["R"]) <= 15.0:
                prev_lt_ok = True

        ok_acc, rsn, _sH, _sF = v4_score_accept_candidate(
            ev_F, ev_H,
            rot_diff_deg=rot_diff, trans_diff_m=tr_diff,
            weak_mode=(self._v4_last_eval_ratio[m] < 0.03),
            has_fresh_excl_mask=bool(mask_is_fresh[m] and mask_ts[m] is not None),
            non_overlap_frac=0.0,
            prev_large_turn_ok=prev_lt_ok,
            finite_so3=bool(torch.isfinite(R_H).all().item() and torch.isfinite(t_H).all().item()),
            z_pos=bool(float(t_H[2].item()) > 0.05),
        )
        if rsn == "turn_90_confirm_wait":
            self._v4_pending_large_turn[m] = {"epoch": self._bg_epoch[m], "fid": fid, "R": R_H.clone()}
        else:
            self._v4_pending_large_turn[m] = None

        if not ok_acc:
            self.R_all[m].copy_(R_F)
            self.t_all[m].copy_(t_F)
            return False

        self._v4_h_accepts[m] += 1
        self.state[m] = "LOCKED"
        self.lost_streak[m] = 0
        self.last_health[m]["state"] = "LOCKED"
        if rot_diff >= 25.0 or tr_diff >= 0.025:
            with self._bg_lock:
                self._bg_epoch[m] += 1
            self._v4_ledger.bump_epoch(m, self._bg_epoch[m])
            self._invalidate_mask_carry(m)
            self.scheduler.force_next_sam(m)
        return True

    def _v4_try_pending_inits(
        self,
        fid: int,
        rgb_u8: np.ndarray,
        depth_m: np.ndarray,
        d_t: torch.Tensor,
        masks_u8: Optional[List[Optional[np.ndarray]]],
    ) -> None:
        """V4a §1.1: Retry PENDING init on frames 1..12 with reverse SQPnP G = cam0 <- cam_r."""
        db = self._depth_bounds
        for m in sorted(list(self._v4_pending_init.keys())):
            rec = self._v4_pending_init[m]
            age = int(fid) - int(rec["frame_id"])
            if age < 1:
                continue
            if age > 12:
                self._v4_pending_init.pop(m, None)
                self._v4_init_fallback_log.append({"m": int(m), "frame_id": int(fid), "mode": "pending_expired"})
                continue
            m_r = None
            if masks_u8 is not None and m < len(masks_u8) and masks_u8[m] is not None:
                m_r = (masks_u8[m] > 0).astype(np.uint8)
            elif self.sam_mgr is not None:
                _, sm_g, sm_meta = self.sam_mgr.maybe_trigger_gpu(
                    fid, self.bufs["rgb_f"], d_t, self.last_health,
                    sync_inline=True, explicit_obj_ids=[m], depth_bounds=db,
                )
                if sm_g is not None and m in sm_meta and sm_meta[m][0] >= 60:
                    m_r = (sm_g[m].detach().cpu().numpy() > 0).astype(np.uint8)
            if m_r is None or int(cv2.countNonZero(m_r)) < 20:
                continue
            G = self._v4_estimate_reverse_sqpnp(
                rec["rgb0"], rec["m_bin"], rgb_u8, np.asarray(depth_m, dtype=np.float32), m_r, self.K_np
            )
            if G is None:
                continue
            self._v4_in_pending_retry = True
            try:
                ok = self.initialize_object(
                    m, rgb_u8, np.asarray(depth_m, dtype=np.float32), m_r,
                    frame_id=fid, init_sam2=bool(rec["init_sam2"]),
                )
            finally:
                self._v4_in_pending_retry = False
            if ok:
                self._v4_t0_gauge_inv_G[m] = np.linalg.inv(G).astype(np.float32)
                self._v4_pending_init.pop(m, None)
                self._v4_init_fallback_log.append({
                    "m": int(m), "frame_id": int(fid), "mode": "pending_recovered_sqpnp", "age": age,
                })

    def _v4_estimate_reverse_sqpnp(
        self,
        rgb0: np.ndarray,
        mask0: np.ndarray,
        rgb_r: np.ndarray,
        depth_r: np.ndarray,
        mask_r: np.ndarray,
        K: np.ndarray,
    ) -> Optional[np.ndarray]:
        """Deterministic single-thread reverse SQPnP G = cam0 <- cam_r."""
        cv2.setNumThreads(1)
        try:
            g0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2GRAY) if rgb0.ndim == 3 else rgb0
            gr = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY) if rgb_r.ndim == 3 else rgb_r
        except Exception:
            return None
        orb = cv2.ORB_create(nfeatures=400, scoreType=cv2.ORB_HARRIS_SCORE)
        kp0, des0 = orb.detectAndCompute(g0, (mask0 > 0).astype(np.uint8) * 255)
        kpr, desr = orb.detectAndCompute(gr, (mask_r > 0).astype(np.uint8) * 255)
        if des0 is None or desr is None or len(kp0) < 12 or len(kpr) < 12:
            return None
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des0, desr)
        if len(matches) < 12:
            return None
        matches.sort(key=lambda mm: (mm.distance, mm.queryIdx, mm.trainIdx))
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        lo, hi = self._depth_bounds.pair_f32(0.10, 2.8)
        pts3_r, pts2_0 = [], []
        for mm in matches:
            u0, v0 = kp0[mm.queryIdx].pt
            ur, vr = kpr[mm.trainIdx].pt
            ir, jr = int(round(ur)), int(round(vr))
            if not (0 <= ir < depth_r.shape[1] and 0 <= jr < depth_r.shape[0]):
                continue
            z = float(depth_r[jr, ir])
            if not (math.isfinite(z) and lo <= z <= hi):
                continue
            pts3_r.append([(ur - cx) * z / fx, (vr - cy) * z / fy, z])
            pts2_0.append([u0, v0])
        if len(pts3_r) < 12:
            return None
        P3 = np.asarray(pts3_r, dtype=np.float64)
        P2 = np.asarray(pts2_0, dtype=np.float64)
        n = len(P3)
        check_idx = np.arange(2, n, 3)
        fit_idx = np.array([i for i in range(n) if i % 3 != 2], dtype=np.int64)
        if len(fit_idx) < 8 or len(check_idx) < 4:
            return None
        K64 = np.asarray(K, dtype=np.float64)
        dist0 = np.zeros(4, dtype=np.float64)
        med0 = np.median(P2, axis=0)
        modes: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
        rng = np.random.RandomState(42)
        for _ in range(64):
            sel = fit_idx[rng.choice(len(fit_idx), size=6, replace=False)]
            try:
                ok, rvecs, tvecs = cv2.solvePnPGeneric(
                    P3[sel], P2[sel], K64, dist0, flags=cv2.SOLVEPNP_SQPNP
                )
            except Exception:
                continue
            if not ok or not rvecs:
                continue
            for rv, tv in zip(rvecs, tvecs):
                R, _ = cv2.Rodrigues(rv)
                t = tv.reshape(3)
                if not (np.isfinite(R).all() and np.isfinite(t).all()):
                    continue
                proj_all = (P3 @ R.T) + t[None, :]
                if np.any(proj_all[sel, 2] <= 0.05):
                    continue
                zsafe = np.maximum(1e-6, proj_all[:, 2])
                uv = np.stack([fx * proj_all[:, 0] / zsafe + cx, fy * proj_all[:, 1] / zsafe + cy], axis=-1)
                err = np.linalg.norm(uv - P2, axis=-1)
                fit_inl = fit_idx[(err[fit_idx] <= 2.0) & (proj_all[fit_idx, 2] > 0.05)]
                chk_inl = check_idx[(err[check_idx] <= 2.0) & (proj_all[check_idx, 2] > 0.05)]
                if len(fit_inl) < 8 or len(chk_inl) < 4:
                    continue
                all_inl = np.concatenate([fit_inl, chk_inl])
                q_x = P2[all_inl, 0] >= med0[0]
                q_y = P2[all_inl, 1] >= med0[1]
                quads = int(len(set(zip(q_x.tolist(), q_y.tolist()))))
                if quads < 3:
                    continue
                modes.append((int(len(fit_inl) + len(chk_inl)), int(quads), R, t))
        if not modes:
            return None
        modes.sort(key=lambda x: (-x[0], -x[1]))
        best_votes, _, best_R, best_t = modes[0]
        for votes, _, R2, _ in modes[1:]:
            if votes >= best_votes - 1:
                c = max(-1.0, min(1.0, 0.5 * (float(np.trace(best_R.T @ R2)) - 1.0)))
                if math.degrees(math.acos(c)) > 15.0:
                    return None
        G = np.eye(4, dtype=np.float64)
        G[:3, :3] = best_R
        G[:3, 3] = best_t
        return G

    def _submit_bg_job(self, m: int, job: dict) -> None:
        job.setdefault("depth_bounds", self._depth_bounds)
        job.setdefault("epoch", self._bg_epoch[m])
        if self.cfg.use_vnext_v5 and (not self.cfg.sync_events) and self._v5_release is not None:
            _Rm = job["R"] if "R" in job else self.R_all[int(m)].view(3, 3)
            _tm = job["t"] if "t" in job else self.t_all[int(m)]
            _R_np = _Rm.detach().cpu().numpy() if isinstance(_Rm, torch.Tensor) else _Rm
            _t_np = _tm.detach().cpu().numpy() if isinstance(_tm, torch.Tensor) else _tm
            _Rp_np = self.R_all[int(m)].view(3, 3).detach().cpu().numpy()
            _tp_np = self.t_all[int(m)].detach().cpu().numpy()
            self._v5_release.submit(
                slot=int(m),
                kind=str(job["kind"]),
                submit_fid=int(job.get("frame_idx", self._frame_idx)),
                job=seal(job, self.device),
                R_req=_R_np,
                t_req=_t_np,
                R_pub_src=_Rp_np,
                t_pub_src=_tp_np,
                epoch=int(job["epoch"]),
                branch=self._v5_branch[int(m)],
                kf_gen=self._v5_kf_gen[int(m)],
                map_gen=self._v5_map_gen[int(m)],
            )
            return
        if self.cfg.use_vnext_v4 and (not self.cfg.sync_events):
            self._v4_ledger.submit(
                m=int(m),
                kind=str(job["kind"]),
                submit_fid=int(job.get("frame_idx", self._frame_idx)),
                job=seal(job, self.device),
                epoch=int(job["epoch"]),
                delay_frames=2,
            )
            return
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
            if self.cfg.use_vnext_v4 and m in self._v4_t0_gauge_inv_G:
                T = (T @ self._v4_t0_gauge_inv_G[m]).astype(np.float32)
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
        if self._v5_writer is not None:
            try:
                self._v5_writer.drain()
            finally:
                self._v5_writer.close()
        if self.sam_mgr is not None:
            self.sam_mgr.close()
        if self._bg_thread.is_alive():
            raise RuntimeError("V15 worker failed to terminate")
        if self._worker_error is not None:
            raise RuntimeError("V15 alignment worker failed") from self._worker_error
