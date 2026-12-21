"""BayesSurfel-PGO v14.0 — Clean-Room Single-Commit Frozen All-33 Real Benchmark.

Upgrades over v13.2 (closing ALL Astra Ultra timing & multi-object entry findings):
  1. Immutable Fixed-Origin FIFO Camera Arrival Pacer:
       - Binds each frame index `frame_idx` permanently to `t_arr(i) = t_origin + (i - base_idx) * period_s`.
       - NEVER resets or skips `t_sched` while retaining the same frame ID (exact FIFO arrival-to-pose latency!).
       - Reports steady-state `e2e` (service), FIFO `arrival_to_pose`, `queue_delay_mean_ms`, `queue_delay_max_ms`,
         `late_start_frames`, and separate `entry_frame_ms` / `n_entry_frames` / `n_entries_total`!
  2. Multi-Object Joint Disjoint Entrant Initialization on YCBMultiTrack:
       - Waits for nominal camera arrival BEFORE performing mid-sequence entry work.
       - Calls `sam.init_objects_from_masks(...)` so simultaneous entrants resolve overlapping pixels BEFORE SAM2
         conditioning memory or surfel pool initialization.
  3. True Foreground-Only Stream Sync + Paired Stage Timings + XFeat Lock Skip Telemetry.
  4. Non-Destructive Run Preservation & Strict 30s Worker Teardown.
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import gc
import hashlib
import json
import math
import os

# Force-pin CPU thread pools BEFORE importing numpy/torch/cv2 (overrides inherited OPENBLAS_NUM_THREADS=12!)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import subprocess
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch

cv2.setNumThreads(4)
torch.set_num_threads(4)
try:
    from threadpoolctl import threadpool_limits as _tp_limits
    _tp_limits(limits=4)
except Exception:
    pass

from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
from bayessurfel.real_tracker import RealWorldBayesSurfelTracker
from bayessurfel.surfel_pool import estimate_depth_normals_and_edges
from bayessurfel.roma_pgo import FastRoMaMatcher
from bayessurfel.sam2_online import AsyncSAM2Worker, OnlineMultiObjSAM2Tracker
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbineoat_eval import YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc

ROOT_HO3D = os.path.join(_REPO_ROOT, "datasets/HO3D_v3/evaluation")
ROOT_EOAT = os.path.join(_REPO_ROOT, "datasets/YCBInEOAT")
ROOT_YMT = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Real")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")
STD5_SEQS = {"bleach0", "cracker_box_reorient", "mustard0", "sugar_box1", "tomato_soup_can_yalehand0"}


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_tree(root_dir: str, exts: Tuple[str, ...] = (".py", ".yaml", ".yml")) -> str:
    h = hashlib.sha256()
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Required pinned runtime directory missing: {root_dir}")
    rels = []
    for cur, dirs, fns in os.walk(root_dir):
        dirs[:] = sorted([d for d in dirs if d != "__pycache__"])
        for fn in sorted(fns):
            if any(fn.endswith(e) for e in exts):
                full = os.path.join(cur, fn)
                rels.append((os.path.relpath(full, root_dir), full))
    rels.sort()
    for rel, full in rels:
        h.update(rel.encode("utf-8") + b"\0")
        h.update(_sha256_file(full).encode("ascii") + b"\n")
    return h.hexdigest()


def collect_code_hashes() -> Dict[str, str]:
    """Sec 6.5: Pin complete runtime dependency closure (all tracker modules, xfeat_fast, SAM2/RoMa packages & weights)."""
    files = [
        os.path.join(_REPO_ROOT, "bayessurfel/__init__.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/cuda_kernels.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/surfel_pool.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/layered_em.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/lie.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/async_semantics.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/foundationpose_5090.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/real_cuda_map.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/real_tracker.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/pgo_tracker.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/roma_pgo.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/xfeat_anchor.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/sam2_online.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/ho3d_eval.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/ycbineoat_eval.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/ycbmultitrack_eval.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/xfeat_fast/__init__.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/xfeat_fast/interpolator.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/xfeat_fast/model.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/xfeat_fast/xfeat.py"),
        os.path.join(_REPO_ROOT, "tests/test_v14_adversarial_suite.py"),
        os.path.join(_REPO_ROOT, "weights/xfeat.pt"),
        os.path.join(_REPO_ROOT, "weights/sam2/sam2.1_hiera_tiny.pt"),
        os.path.join(_REPO_ROOT, "weights/sam2/sam2.1_hiera_t.yaml"),
        os.path.join(_REPO_ROOT, "weights/roma/roma_outdoor.pth"),
        os.path.join(_REPO_ROOT, "weights/roma/dinov2_vitl14_pretrain.pth"),
        os.path.abspath(__file__),
    ]
    out = {}
    for p in files:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required pinned runtime dependency missing: {p}")
        rel_k = os.path.basename(p)
        if "/xfeat_fast/" in p:
            rel_k = "xfeat_fast/" + rel_k
        elif p.endswith("/bayessurfel/__init__.py"):
            rel_k = "bayessurfel/__init__.py"
        elif "/weights/" in p:
            rel_k = "weights/" + os.path.relpath(p, os.path.join(_REPO_ROOT, "weights"))
        out[rel_k] = _sha256_file(p)
    out["tree:third_party/sam2_pkg/sam2"] = _sha256_tree(os.path.join(_REPO_ROOT, "third_party/sam2_pkg/sam2"))
    out["tree:third_party/roma_pkg/romatch"] = _sha256_tree(os.path.join(_REPO_ROOT, "third_party/roma_pkg/romatch"))
    return out


def collect_runtime_env() -> Dict[str, object]:
    """Sec 6.5: Record exact Python, PyTorch, CUDA, cuDNN, OpenCV, and NumPy versions."""
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "torch_cuda": str(getattr(torch.version, "cuda", None)),
        "cudnn": int(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "cv2": str(cv2.__version__),
        "numpy": str(np.__version__),
        "gpu_name": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None,
    }


def gpu_telemetry() -> dict:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
            text=True, timeout=3.0,
        ).strip()
        parts = [x.strip() for x in raw.split(",")]
        return {"gpu": parts[0], "util": parts[1], "mem_used": parts[2], "mem_total": parts[3], "temp_c": parts[4]}
    except Exception as e:
        return {"error": str(e)}


def deterministic_centered_model_pts(seq: YCBInEOATSequence) -> Tuple[np.ndarray, bool, List[float]]:
    """Pure deterministic CAD bbox midpoint centering ONLY for meshes with >30mm origin offset (003_cracker_box)."""
    mid = 0.5 * (seq.bmin + seq.bmax)
    shifted = bool(np.linalg.norm(mid) > 0.030)
    pts = (seq.model_pts - mid[None, :]).astype(np.float32) if shifted else seq.model_pts
    return pts, shifted, [round(float(x) * 1000.0, 2) for x in mid]


def ho3d_frame0_bbox_from_gt3d(seq: HO3DSequence, sn: str, t0: int) -> Tuple[float, float, float, float]:
    """2D prompt box projected from dataset meta objCorners3D (ZERO CAD mesh passed to tracker!)."""
    import pickle
    meta_path = os.path.join(ROOT_HO3D, sn, "meta", f"{seq.frame_ids[t0]}.pkl")
    with open(meta_path, "rb") as f:
        m = pickle.load(f)
    corners = np.asarray(m["objCorners3D"], dtype=np.float64).copy()
    corners[:, 1] *= -1.0
    corners[:, 2] *= -1.0
    K = seq.K.astype(np.float64)
    uv = (K @ corners.T).T
    uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-4)
    x0 = max(0.0, float(uv[:, 0].min()) - 6.0)
    y0 = max(0.0, float(uv[:, 1].min()) - 6.0)
    x1 = min(639.0, float(uv[:, 0].max()) + 6.0)
    y1 = min(479.0, float(uv[:, 1].max()) + 6.0)
    return (x0, y0, x1, y1)


def _stats_ms(arr: List[float], budget_ms: float) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {
            "n": 0, "mean_ms": None, "mean_ms_exact": None, "med_ms": None,
            "p95_ms": None, "p95_ms_exact": None, "p99_ms": None,
            "service_rate_hz": None, "over_budget_pct": None, "over_budget_pct_exact": None,
        }
    mean_v = float(a.mean())
    p95_v = float(np.percentile(a, 95))
    ob_v = float((a > budget_ms).mean() * 100.0)
    return {
        "n": int(a.size),
        "mean_ms": round(mean_v, 2),
        "mean_ms_exact": mean_v,
        "med_ms": round(float(np.median(a)), 2),
        "p95_ms": round(p95_v, 2),
        "p95_ms_exact": p95_v,
        "p99_ms": round(float(np.percentile(a, 99)), 2),
        "service_rate_hz": round(1000.0 / max(mean_v, 1e-3), 1),
        "over_budget_pct": round(ob_v, 2),
        "over_budget_pct_exact": ob_v,
    }


def _worker_stats(trk: BayesSurfelPGOTracker) -> dict:
    pgo_ms = list(trk.worker_pgo_ms_hist)
    rel_ms = list(trk.worker_reloc_ms_hist)
    lags_h = list(trk.actual_lag_hist)
    lags_a = list(trk.actual_lag_applied_hist)
    pgo_m = float(np.mean(pgo_ms)) if pgo_ms else None
    pgo_p95 = float(np.percentile(pgo_ms, 95)) if pgo_ms else None
    rel_m = float(np.mean(rel_ms)) if rel_ms else None
    rel_p95 = float(np.percentile(rel_ms, 95)) if rel_ms else None
    lh_m = float(np.mean(lags_h)) if lags_h else None
    la_m = float(np.mean(lags_a)) if lags_a else None
    return {
        "pgo_n": len(pgo_ms),
        "worker_pgo_mean_ms": round(pgo_m, 1) if pgo_m is not None else None,
        "worker_pgo_mean_ms_exact": pgo_m,
        "worker_pgo_p95_ms": round(pgo_p95, 1) if pgo_p95 is not None else None,
        "worker_pgo_p95_ms_exact": pgo_p95,
        "reloc_n": len(rel_ms),
        "worker_reloc_mean_ms": round(rel_m, 1) if rel_m is not None else None,
        "worker_reloc_mean_ms_exact": rel_m,
        "worker_reloc_p95_ms": round(rel_p95, 1) if rel_p95 is not None else None,
        "lag_harvested_n": len(lags_h),
        "actual_lag_harvested_mean_f": round(lh_m, 2) if lh_m is not None else None,
        "actual_lag_harvested_mean_f_exact": lh_m,
        "lag_applied_n": len(lags_a),
        "actual_lag_applied_mean_f": round(la_m, 2) if la_m is not None else None,
        "actual_lag_applied_mean_f_exact": la_m,
        "jobs_submitted": int(sum(trk.async_jobs_submitted)),
        "jobs_applied": int(sum(trk.async_jobs_applied)),
        "jobs_superseded": int(sum(trk.jobs_superseded)),
        "reloc_overwritten": int(sum(trk.reloc_overwritten)),
        "pgo_skipped_busy": int(sum(trk.pgo_skipped_busy)),
        "xfeat_lock_skips": int(sum(trk.xfeat_lock_skips)),
        "worker_stream_faulted": bool(getattr(trk, "_worker_stream_faulted", False)),
        "last_worker_sync_error": getattr(trk, "_last_worker_sync_error", None),
        "last_worker_error": getattr(trk, "_last_worker_error", None),
    }


class FixedOriginFIFOPacer:
    """Immutable fixed-origin FIFO camera arrival pacer.

    Frame index `frame_idx` is permanently bound to `t_arr(frame_idx) = t_origin + (frame_idx - base_idx) * period_s`.
    NEVER resets or advances the scheduled arrival clock while keeping the same frame ID!
    """

    def __init__(
        self, camera_hz: float, base_idx: int = 0,
        clock_fn=time.perf_counter, sleep_fn=time.sleep,
        t_origin: Optional[float] = None,
    ):
        self.period_s = 1.0 / camera_hz if camera_hz > 0 else 0.0
        self.base_idx = int(base_idx)
        self._clock = clock_fn
        self._sleep = sleep_fn
        self.t_origin = float(t_origin) if t_origin is not None else self._clock()
        self.late_start_frames = 0

    def arrival_time(self, frame_idx: int) -> float:
        return self.t_origin + float(frame_idx - self.base_idx) * self.period_s

    def wait_for_frame(self, frame_idx: int) -> Tuple[float, float, float]:
        if self.period_s <= 0.0:
            now = self._clock()
            return now, now, 0.0
        t_arr = self.arrival_time(frame_idx)
        now = self._clock()
        if now < t_arr:
            self._sleep(t_arr - now)
            t_start = self._clock()
        else:
            t_start = now
        q_s = max(0.0, t_start - t_arr)
        if q_s > self.period_s:
            self.late_start_frames += 1
        return t_arr, t_start, q_s * 1000.0


def _save_timing_trace(
    save_dir: str, prefix: str, t_origin: float,
    frame_ids: List[int], t_arrs: List[float], t_starts: List[float], t_dones: List[float],
    ran_sams: List[bool], is_entries: List[bool],
    sam_ages: Optional[List[int]] = None,
    pose_available: Optional[List[bool]] = None,
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    payload = {
        "frame_idx": np.asarray(frame_ids, dtype=np.int32),
        "t_arr_ms": (np.asarray(t_arrs, dtype=np.float64) - t_origin) * 1000.0,
        "t_start_ms": (np.asarray(t_starts, dtype=np.float64) - t_origin) * 1000.0,
        "t_done_ms": (np.asarray(t_dones, dtype=np.float64) - t_origin) * 1000.0,
        "ran_sam": np.asarray(ran_sams, dtype=np.uint8),
        "is_entry": np.asarray(is_entries, dtype=np.uint8),
    }
    if sam_ages is not None:
        payload["sam_age"] = np.asarray(sam_ages, dtype=np.int32)
    if pose_available is not None:
        payload["pose_available"] = np.asarray(pose_available, dtype=np.uint8)
    np.savez_compressed(os.path.join(save_dir, f"{prefix}_timings.npz"), **payload)


def _async_sam_stats(async_sam: Optional[AsyncSAM2Worker], ages: List[int], val_rejects: int) -> dict:
    if async_sam is None:
        return {"sam_mode": "sync"}
    wms = list(async_sam.worker_ms_hist)
    w_mean = float(np.mean(wms)) if wms else 0.0
    w_p95 = float(np.percentile(wms, 95)) if wms else 0.0
    age_m = float(np.mean(ages)) if ages else 0.0
    return {
        "sam_mode": "async_worker_max_age_2",
        "sam_worker_mean_ms": round(w_mean, 2),
        "sam_worker_mean_ms_exact": w_mean,
        "sam_worker_p95_ms": round(w_p95, 2),
        "sam_worker_p95_ms_exact": w_p95,
        "sam_submitted": int(async_sam.submitted),
        "sam_completed": int(async_sam.completed),
        "sam_skipped_busy": int(async_sam.skipped_busy),
        "sam_stale_drops": int(async_sam.stale_drops),
        "sam_live_val_rejects": int(val_rejects),
        "sam_async_age_mean": round(age_m, 2),
        "sam_async_age_mean_exact": age_m,
    }


def _sync_sam_mask_provenance(
    sam: OnlineMultiObjSAM2Tracker,
    obj_ids: List[int],
    masks_step: List[Optional[np.ndarray]],
) -> Dict[int, str]:
    """P1-F: Translate synchronous SAM2 mask presence/absence reasons into explicit tracker provenance.
    ALWAYS emits `SOURCE_SAM_PRESENT` for every positive mask (even subthreshold!) and emits `SOURCE_SAM_ABSENT`
    STRICTLY when the source explicitly reported `ABSENT` AND the mask is empty!"""
    prov: Dict[int, str] = {}
    reasons = getattr(sam, "last_mask_reasons", None)
    for m in obj_ids:
        mk = masks_step[m] if (0 <= m < len(masks_step)) else None
        if mk is not None and int(cv2.countNonZero(mk)) > 0:
            prov[m] = "SOURCE_SAM_PRESENT"
            continue
        rsn = str(reasons[m]) if (reasons is not None and 0 <= m < len(reasons)) else "ABSENT"
        if rsn == "LOST_OWNERSHIP":
            prov[m] = "SOURCE_SAM_LOST_OWNERSHIP"
        elif rsn == "REJECTED_EXPLODED":
            prov[m] = "SOURCE_SAM_EXPLODED"
        elif rsn == "INVALID_NONFINITE":
            prov[m] = "SOURCE_SAM_INVALID"
        elif rsn == "UNSAMPLED":
            prov[m] = "UNSAMPLED"
        elif rsn == "ABSENT":
            prov[m] = "SOURCE_SAM_ABSENT"
        else:
            prov[m] = "SOURCE_SAM_PRESENT"
    return prov


def try_init_simultaneous_entrants(
    raw_entrants: Dict[int, np.ndarray],
    rgb: np.ndarray,
    dep: np.ndarray,
    fi: int,
    sam: OnlineMultiObjSAM2Tracker,
    trk: BayesSurfelPGOTracker,
    main_stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], List[float]]:
    """P0-H atomic multi-pass simultaneous-entrant initialization with full rollback across SAM and tracker!

    Encloses SAM initialization and ALL ownership re-arbitration retry passes inside ONE single transaction:
    if ANY exception occurs during SAM publication, geometry preparation, tracker init, stream sync, or a
    subsequent retry pass, BOTH `sam` and `trk` roll back EVERY entrant touched across ALL passes cleanly!
    """
    committed_poses: Dict[int, np.ndarray] = {}
    committed_masks: Dict[int, np.ndarray] = {}
    init_ms_list: List[float] = []
    raw_clean: Dict[int, np.ndarray] = {int(m): (mk > 0).astype(np.uint8) for m, mk in raw_entrants.items()}
    remaining: Dict[int, np.ndarray] = dict(raw_clean)
    claimed_union: Optional[np.ndarray] = None
    prev_attempted_px: Dict[int, int] = {}

    _res_fn = getattr(sam, "resolve_disjoint_masks", OnlineMultiObjSAM2Tracker.resolve_disjoint_masks)
    sam_snap0 = None
    trk_tx0 = None
    all_touched: Set[int] = set()
    touched_list: List[int] = []

    try:
        sam_snap0 = sam.snapshot_state() if hasattr(sam, "snapshot_state") else None
        trk_tx0 = trk.begin_entrant_tx() if (trk is not None and hasattr(trk, "begin_entrant_tx")) else None
        for _round in range(max(1, len(raw_clean) + 2)):
            if not remaining:
                break
            pass_in: Dict[int, np.ndarray] = {}
            for m, mk in remaining.items():
                eff_mk = mk.copy()
                if claimed_union is not None:
                    eff_mk[claimed_union] = 0
                if int(cv2.countNonZero(eff_mk)) >= 16:
                    pass_in[m] = eff_mk
            if not pass_in:
                break

            # P0-7: ROI-cropped exact branch-and-bound per overlapping connected component using the REAL
            # surfel initializer's erosion, depth-range, and metric-stride grid sampling preparation (non-mutating)!
            # 1. Exact feasibility matches RealWorldBayesSurfelTracker.initialize_object (closes 416/16/16 8-site strips!).
            # 2. Tight component ROI cropping + fixed-priority branch-and-bound runs 8 overlapping 640x480 entrants in <3 ms!
            dropped_sub16: Dict[int, np.ndarray] = {}
            active_in = dict(pass_in)
            raw_px_map = {m: int(cv2.countNonZero(mk)) for m, mk in active_in.items()}
            H_ent, W_ent = dep.shape[:2] if dep is not None else next(iter(active_in.values())).shape[:2]

            # Prepare filtered depth & normals ONCE per entry frame on the authoritative tracker device (ZERO silent raw fallback!)
            dep_init_np: Optional[np.ndarray] = None
            d_filt_t: Optional[torch.Tensor] = None
            pts_nrm_cache = None
            has_real_inner = (trk is not None) and hasattr(trk, "inner") and hasattr(trk.inner, "prepare_init_mask_geom_on_device")
            fx_init, fy_init, cx_init, cy_init = 500.0, 500.0, 0.5 * float(W_ent), 0.5 * float(H_ent)
            if dep is not None:
                dep_init_np = dep
                if has_real_inner:
                    fx_init, fy_init, cx_init, cy_init = [float(x) for x in trk.inner.K_params]
                    _, d_filt_t = trk.inner._preprocess_rgbd(rgb, dep)
                    pts_nrm_cache = estimate_depth_normals_and_edges(d_filt_t, trk.inner.K_t)
                    dep_init_np = None  # Device-side authoritative path uses d_filt_t + pts_nrm_cache directly!
            geom_plan_cache: Dict[Tuple[int, int, bytes], Tuple[bool, Optional[dict]]] = {}

            def _is_geom_feasible_roi(mk_roi: np.ndarray, ry0: int, rx0: int, dep_roi: Optional[np.ndarray]) -> Tuple[bool, int]:
                cnt = int(cv2.countNonZero(mk_roi))
                if cnt < 16:
                    return False, cnt
                if dep is None:
                    return True, cnt
                key_g = (int(ry0), int(rx0), mk_roi.tobytes())
                cached = geom_plan_cache.get(key_g)
                if cached is not None:
                    return cached[0], cnt
                if has_real_inner and d_filt_t is not None:
                    # Authoritative device-side CUDA geometry & stride plan (0.000 divergence from surfel_pool init!)
                    ok_g, _, plan_g, _ = trk.inner.prepare_init_mask_geom_on_device(
                        mk_roi, d_filt_t, pts_normals_cache=pts_nrm_cache, ry0=ry0, rx0=rx0,
                    )
                    geom_plan_cache[key_g] = (ok_g, plan_g)
                    return ok_g, cnt
                if dep_roi is None:
                    return True, cnt
                ok_g, _, _ = RealWorldBayesSurfelTracker.prepare_init_mask_geom(
                    mk_roi, dep_roi, fx_init, fy_init, cx_init, cy_init, ry0=ry0, rx0=rx0,
                )
                geom_plan_cache[key_g] = (ok_g, None)
                return ok_g, cnt

            # Compute per-entrant bounding boxes ONCE (O(K) fast overlap graph + ROI cropping!)
            act_ids = sorted(active_in.keys())
            bboxes: Dict[int, Tuple[int, int, int, int]] = {}
            for m in act_ids:
                bx, by, bw, bh = cv2.boundingRect(active_in[m])
                bboxes[m] = (bx, by, bx + bw, by + bh)
            adj: Dict[int, Set[int]] = {m: set() for m in act_ids}
            for i_a in range(len(act_ids)):
                ma = act_ids[i_a]
                ax0, ay0, ax1, ay1 = bboxes[ma]
                for i_b in range(i_a + 1, len(act_ids)):
                    mb = act_ids[i_b]
                    bx0, by0, bx1, by1 = bboxes[mb]
                    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                    if ix1 > ix0 and iy1 > iy0:
                        if np.any((active_in[ma][iy0:iy1, ix0:ix1] > 0) & (active_in[mb][iy0:iy1, ix0:ix1] > 0)):
                            adj[ma].add(mb)
                            adj[mb].add(ma)

            visited_cc: Set[int] = set()
            use_std_res = (
                _res_fn is OnlineMultiObjSAM2Tracker.resolve_disjoint_masks
                or getattr(_res_fn, "__func__", None) is OnlineMultiObjSAM2Tracker.resolve_disjoint_masks
            )
            for root_m in act_ids:
                if root_m in visited_cc:
                    continue
                comp: List[int] = []
                stack = [root_m]
                visited_cc.add(root_m)
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for nb in adj[u]:
                        if nb not in visited_cc:
                            visited_cc.add(nb)
                            stack.append(nb)
                comp.sort()
                # Crop entire component to its tight union ROI (e.g. 21x38 instead of 480x640 -> >100x faster!)
                rx0 = min(bboxes[k][0] for k in comp)
                ry0 = min(bboxes[k][1] for k in comp)
                rx1 = max(bboxes[k][2] for k in comp)
                ry1 = max(bboxes[k][3] for k in comp)
                comp_roi = {k: active_in[k][ry0:ry1, rx0:rx1] for k in comp}
                dep_raw_roi = dep[ry0:ry1, rx0:rx1] if dep is not None else None
                dep_init_roi = dep_init_np[ry0:ry1, rx0:rx1] if dep_init_np is not None else None

                if use_std_res:
                    pre_disj = OnlineMultiObjSAM2Tracker.resolve_disjoint_masks(comp_roi, depth_m=dep_raw_roi)
                else:
                    pre_full = _res_fn({k: active_in[k] for k in comp}, depth_m=dep)
                    pre_disj = {k: pre_full[k][ry0:ry1, rx0:rx1] for k in comp}
                infeasible_ids = [k for k in comp if not _is_geom_feasible_roi(pre_disj[k], ry0, rx0, dep_init_roi)[0]]
                if not infeasible_ids:
                    continue
                if len(comp) == 1:
                    dm = comp[0]
                    dropped_sub16[dm] = raw_clean[dm]
                    active_in.pop(dm, None)
                    continue

                if use_std_res:
                    # Fixed-priority branch-and-bound in resolve_disjoint_masks priority order (EXACT for K<=5 within the
                    # production tracker's 5-object limit; budget-bounded heuristic at node_budget=256 for K>5 to guarantee
                    # O(1) bounded entry latency!). Priority order `(not depth_ok, med_z, raw_area, m)` is invariant across
                    # subsets, so owned pixels depend only on the union of earlier included entrants.
                    bin_roi = {k: (comp_roi[k] > 0) for k in comp}
                    med_z_c: Dict[int, float] = {}
                    dok_c: Dict[int, bool] = {k: True for k in comp}
                    if dep_raw_roi is not None:
                        vd_r = (dep_raw_roi > 0.10) & (dep_raw_roi < 2.8)
                        for k in comp:
                            zm = dep_raw_roi[bin_roi[k] & vd_r]
                            if zm.size < 12:
                                dok_c[k] = False
                                med_z_c[k] = 1e9
                            else:
                                med_z_c[k] = float(np.median(zm))
                    order = [k for k in sorted(comp, key=lambda m: (0 if dok_c[m] else 1, med_z_c.get(m, 1e6), raw_px_map[m], m)) if dok_c[k]]
                    n_ord = len(order)
                    # Suffix union masks so we know in O(1) if skipping order[idx] can possibly help any later entrant
                    suf_union = [None] * (n_ord + 1)
                    empty_roi = np.zeros((ry1 - ry0, rx1 - rx0), dtype=bool)
                    suf_union[n_ord] = empty_roi
                    for idx_s in range(n_ord - 1, -1, -1):
                        suf_union[idx_s] = suf_union[idx_s + 1] | bin_roi[order[idx_s]]

                    best_key = None
                    best_keep: List[int] = []
                    node_budget = [256]

                    def _bnb(idx: int, claimed: np.ndarray, chosen: List[int], tot_cnt: int, tot_raw: int) -> None:
                        nonlocal best_key, best_keep
                        if node_budget[0] <= 0:
                            return
                        if best_key is not None and (len(chosen) + (n_ord - idx)) < best_key[0]:
                            return
                        if idx == n_ord:
                            if chosen:
                                ck = (len(chosen), tot_cnt, tot_raw, tuple(-k for k in sorted(chosen)))
                                if best_key is None or ck > best_key:
                                    best_key = ck
                                    best_keep = list(chosen)
                            return
                        node_budget[0] -= 1
                        k_cur = order[idx]
                        own_b = bin_roi[k_cur] & (~claimed)
                        ok_k, cnt_k = _is_geom_feasible_roi(own_b.astype(np.uint8), ry0, rx0, dep_init_roi)
                        if ok_k:
                            chosen.append(k_cur)
                            _bnb(idx + 1, claimed | own_b, chosen, tot_cnt + cnt_k, tot_raw + raw_px_map[k_cur])
                            chosen.pop()
                            # Only branch on skipping k_cur if own_b actually blocks at least one later entrant
                            # AND skipping still has enough remaining items to beat or tie best_key!
                            if (idx + 1 < n_ord) and np.any(own_b & suf_union[idx + 1]):
                                if best_key is None or (len(chosen) + (n_ord - idx - 1)) >= best_key[0]:
                                    _bnb(idx + 1, claimed, chosen, tot_cnt, tot_raw)
                        else:
                            _bnb(idx + 1, claimed, chosen, tot_cnt, tot_raw)

                    _bnb(0, empty_roi, [], 0, 0)
                    keep_set = set(best_keep)
                    for dm in comp:
                        if dm not in keep_set:
                            dropped_sub16[dm] = raw_clean[dm]
                            active_in.pop(dm, None)
                elif len(comp) <= 6:
                    best_subset_key = None
                    best_keep_ids: Optional[Set[int]] = None
                    n_c = len(comp)
                    for mask_bits in range((1 << n_c) - 1, 0, -1):
                        trial_ids = [comp[bi] for bi in range(n_c) if (mask_bits >> bi) & 1]
                        if len(trial_ids) == n_c:
                            continue
                        if best_subset_key is not None and len(trial_ids) < best_subset_key[0]:
                            continue
                        trial_in = {k: active_in[k] for k in trial_ids}
                        trial_full = _res_fn(trial_in, depth_m=dep)
                        trial_disj = {k: trial_full[k][ry0:ry1, rx0:rx1] for k in trial_ids}
                        feas_all = True
                        tot_cnt = 0
                        for k in trial_ids:
                            ok_k, cnt_k = _is_geom_feasible_roi(trial_disj[k], ry0, rx0, dep_init_roi)
                            if not ok_k:
                                feas_all = False
                                break
                            tot_cnt += cnt_k
                        if feas_all:
                            cand_key = (
                                len(trial_ids),
                                tot_cnt,
                                sum(raw_px_map[k] for k in trial_ids),
                                tuple(-k for k in sorted(trial_ids)),
                            )
                            if best_subset_key is None or cand_key > best_subset_key:
                                best_subset_key = cand_key
                                best_keep_ids = set(trial_ids)
                    keep_set = best_keep_ids if best_keep_ids is not None else set()
                    for dm in comp:
                        if dm not in keep_set:
                            dropped_sub16[dm] = raw_clean[dm]
                            active_in.pop(dm, None)
                else:
                    sub_in = dict(comp_roi)
                    while len(sub_in) > 0:
                        cur_disj = _res_fn(sub_in, depth_m=dep_raw_roi)
                        bad_ids = [k for k in sorted(sub_in.keys()) if not _is_geom_feasible_roi(cur_disj[k], ry0, rx0, dep_init_roi)[0]]
                        if not bad_ids:
                            break
                        best_drop_score = None
                        weak_m = bad_ids[0]
                        for cand_drop in sorted(sub_in.keys()):
                            trial_in = {k: v for k, v in sub_in.items() if k != cand_drop}
                            if not trial_in:
                                d_score = (0, 0, -raw_px_map[cand_drop], -cand_drop)
                            else:
                                trial_disj = _res_fn(trial_in, depth_m=dep_raw_roi)
                                viable_cnts = []
                                for k in trial_in:
                                    ok_k, cnt_k = _is_geom_feasible_roi(trial_disj[k], ry0, rx0, dep_init_roi)
                                    if ok_k:
                                        viable_cnts.append(cnt_k)
                                d_score = (len(viable_cnts), sum(viable_cnts), -raw_px_map[cand_drop], -cand_drop)
                            if best_drop_score is None or d_score > best_drop_score:
                                best_drop_score = d_score
                                weak_m = cand_drop
                        dropped_sub16[weak_m] = raw_clean[weak_m]
                        sub_in.pop(weak_m, None)
                        active_in.pop(weak_m, None)
            if not active_in:
                break

            pass_ids = sorted(active_in.keys())
            for _pid in pass_ids:
                if _pid not in all_touched:
                    all_touched.add(_pid)
                    touched_list.append(_pid)
            # P1-3: Defer incumbent trusted-history reconciliation until tracker geometry actually commits!
            _has_deferred_reconcile = hasattr(sam, "reconcile_incumbents_with_masks")
            if _has_deferred_reconcile:
                sam_inits = sam.init_objects_from_masks(
                    active_in, rgb, frame_id=fi, depth_m=dep, reconcile_incumbents=False
                )
            else:
                sam_inits = sam.init_objects_from_masks(active_in, rgb, frame_id=fi, depth_m=dep)
            failed_full_unclipped: Set[int] = set()
            retry_candidates: Dict[int, np.ndarray] = dict(dropped_sub16)
            for dm in dropped_sub16:
                prev_attempted_px.setdefault(dm, 0)
            any_failed_released_pixels = False

            # P0-10: Encompassing entrant transaction — if ANY exception occurs after SAM init (e.g. during
            # surfel initialization or stream sync), atomically roll back EVERY entrant touched in this pass
            # across BOTH `sam` and `trk` before re-raising!
            pass_committed: List[int] = []
            try:
                for m in pass_ids:
                    avail_px = int(cv2.countNonZero(active_in[m]))
                    m_sam0 = sam_inits.get(m)
                    got_px = int(cv2.countNonZero(m_sam0)) if m_sam0 is not None else 0
                    was_clipped = (got_px < avail_px)
                    if m_sam0 is None or got_px < 16:
                        sam.clear_object(m)
                        any_failed_released_pixels = True
                        retry_candidates[m] = raw_clean[m]
                        prev_attempted_px[m] = 0
                        continue
                    ti0 = time.perf_counter()
                    if has_real_inner and d_filt_t is not None:
                        ok_fin, _, plan_fin, _ = trk.inner.prepare_init_mask_geom_on_device(
                            m_sam0, d_filt_t, pts_normals_cache=pts_nrm_cache, ry0=0, rx0=0,
                        )
                        Tp0 = (
                            trk.initialize_object(m, rgb, dep, m_sam0, geom_plan=plan_fin, d_t_precomputed=d_filt_t)
                            if ok_fin else None
                        )
                    else:
                        Tp0 = trk.initialize_object(m, rgb, dep, m_sam0)
                    if main_stream is not None:
                        main_stream.synchronize()
                    if Tp0 is None:
                        # Winner failed geometry -> atomic rollback & release its claimed pixels!
                        sam.clear_object(m)
                        if hasattr(trk, "clear_object"):
                            trk.clear_object(m)
                        any_failed_released_pixels = True
                        if was_clipped:
                            retry_candidates[m] = raw_clean[m]
                            prev_attempted_px[m] = got_px
                        else:
                            failed_full_unclipped.add(m)
                        continue
                    init_ms_list.append((time.perf_counter() - ti0) * 1000.0)
                    committed_poses[m] = Tp0
                    committed_masks[m] = m_sam0
                    pass_committed.append(m)
                    if claimed_union is None:
                        claimed_union = (m_sam0 > 0)
                    else:
                        claimed_union = claimed_union | (m_sam0 > 0)
            except BaseException:
                raise

            if (not any_failed_released_pixels) or (not retry_candidates):
                break

            # Verify ownership actually grows for at least one retry candidate after excluding failed_full_unclipped!
            next_pass_in: Dict[int, np.ndarray] = {}
            for m, mk in retry_candidates.items():
                eff_mk = mk.copy()
                if claimed_union is not None:
                    eff_mk[claimed_union] = 0
                if int(cv2.countNonZero(eff_mk)) >= 16:
                    next_pass_in[m] = eff_mk
            if not next_pass_in:
                break
            next_disjoint = _res_fn(next_pass_in, depth_m=dep)
            any_grew = any(
                int(cv2.countNonZero(next_disjoint[m])) > prev_attempted_px.get(m, 0)
                for m in next_disjoint
            )
            if not any_grew:
                break
            remaining = retry_candidates

        # P1-3 & P0-9B: Reconcile incumbent SAM history ONLY against geometry-committed entrants AND execute final
        # atomic tracker publication INSIDE the rollback-protected transaction block!
        if committed_masks and hasattr(sam, "reconcile_incumbents_with_masks"):
            sam.reconcile_incumbents_with_masks(committed_masks)
        if trk is not None and hasattr(trk, "commit_entrant_tx"):
            trk.commit_entrant_tx(committed_poses, trk_tx0)

    except BaseException:
        # P0-5B: Zero-allocation independent subsystem restoration; NEVER allocate `sorted(all_touched)` in except
        # and NEVER let SAM restoration failure skip tracker restoration; fault tracker permanently if either fails!
        sam_rb_err = None
        try:
            if sam_snap0 is not None and hasattr(sam, "restore_state"):
                sam.restore_state(sam_snap0)
            elif touched_list:
                for k in touched_list:
                    sam.clear_object(k)
        except BaseException as _exc_sam:
            sam_rb_err = _exc_sam
        trk_rb_err = None
        if trk is not None and (trk_tx0 is not None or touched_list):
            try:
                if hasattr(trk, "rollback_entrant_tx"):
                    trk.rollback_entrant_tx(touched_list, trk_tx0)
                elif hasattr(trk, "clear_object"):
                    for k in touched_list:
                        trk.clear_object(k)
            except BaseException as _exc_trk:
                trk_rb_err = _exc_trk
        if (sam_rb_err is not None or trk_rb_err is not None) and (trk is not None):
            if hasattr(trk, "_mark_faulted_noalloc"):
                trk._mark_faulted_noalloc()
            else:
                trk._faulted = True
        committed_poses.clear()
        committed_masks.clear()
        if trk_rb_err is not None:
            raise trk_rb_err
        if sam_rb_err is not None:
            raise sam_rb_err
        raise

    return committed_poses, committed_masks, init_ms_list


def eval_ho3d_seq(
    sn: str, eng, xf, rm, sam: OnlineMultiObjSAM2Tracker, cfg: BayesSurfelPGOConfig,
    sam_stride: int = 3, camera_hz: float = 30.0, save_dir: Optional[str] = None,
    async_sam: Optional[AsyncSAM2Worker] = None,
    fg_stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[dict, List[float], List[float], List[float], List[float], List[float]]:
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    # Reporting-1: Preload ALL physical input frames (0..num_frames-1) so delayed-entry HO3D sequences emit
    # unavailable timing rows on the original fixed-origin 30 Hz clock before initialization!
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, t0)

    main_stream = fg_stream if fg_stream is not None else torch.cuda.current_stream()
    if async_sam is not None:
        async_sam.flush()
        async_sam.reset_stats()
    main_stream.synchronize()
    # P1-3: Bind startup clock strictly to physical Frame-0 camera arrival BEFORE initialization!
    pacer = FixedOriginFIFOPacer(camera_hz, base_idx=0)
    with torch.cuda.stream(main_stream):
        sam.reset(1)
        trk = BayesSurfelPGOTracker(seq.K, 480, 640, 1, cfg=cfg, cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)
        try:
            e2e_ms, trk_ms, arr_from_t0_ms, arr_steady_ms, sam_fg_ms, q_ms_list = [], [], [], [], [], []
            arr_all_inputs_ms: List[float] = []
            tf_ids, tf_arr, tf_start, tf_done, tf_sam, tf_ent, tf_age, tf_avail = [], [], [], [], [], [], [], []
            # Emit unavailable rows for any physical input frames preceding the first eligible prompt t0!
            for fi_pre in range(t0):
                t_arr_p, t_start_p, _ = pacer.wait_for_frame(fi_pre)
                t_done_p = time.perf_counter()
                arr_all_inputs_ms.append((t_done_p - t_arr_p) * 1000.0)
                tf_ids.append(fi_pre); tf_arr.append(t_arr_p); tf_start.append(t_start_p); tf_done.append(t_done_p)
                tf_sam.append(False); tf_ent.append(False); tf_age.append(0); tf_avail.append(False)

            t_arr0, t_start0, _ = pacer.wait_for_frame(t0)
            m0 = sam.init_object_from_bbox(0, rgbs[t0], bb0, frame_id=t0)
            Tp0 = trk.initialize_object(0, rgbs[t0], deps[t0], m0)
            if Tp0 is None:
                sam.clear_object(0)
                raise AssertionError(f"HO3D {sn} Frame-{t0} initialization failed!")
            main_stream.synchronize()
            t_init_done = time.perf_counter()
            init_ms = (t_init_done - t_start0) * 1000.0
            arr_all_inputs_ms.append((t_init_done - t_arr0) * 1000.0)
            Toff = np.linalg.inv(Tp0) @ seq.gt_poses[t0]

            raw_preds = [Tp0]
            masks_log = [m0] if (save_dir and sn == "AP12") else None
            tf_ids.append(t0); tf_arr.append(t_arr0); tf_start.append(t_start0); tf_done.append(t_init_done)
            tf_sam.append(True); tf_ent.append(True); tf_age.append(0); tf_avail.append(True)
            async_ages: List[int] = []
            sam_val_rejects = 0
            inl_masked, inl_bridged = [], []
            budget_ms = 1000.0 / camera_hz if camera_hz > 0 else 33.33
            startup_drained = False
            startup_backlog_frames = 0
            ev_s0, ev_s1, ev_t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

            for fi in range(t0 + 1, seq.num_frames):
                t_arr, t_start, q_ms = pacer.wait_for_frame(fi)
                if (not startup_drained) and (q_ms <= 1.0):
                    startup_drained = True
                if not startup_drained:
                    startup_backlog_frames += 1
                ev_s0.record(main_stream)
                t_sam_fg0 = time.perf_counter()
                sam_age = 0
                if async_sam is not None:
                    pkg = async_sam.poll_latest(fi, max_age=2)
                    if pkg is not None:
                        w_masks, n_rej = trk.warp_and_validate_async_masks(pkg, deps[fi], active_obj_ids=[0], max_age=2)
                        sam_val_rejects += n_rej
                        mk = w_masks[0]
                        ran_sam = mk is not None
                        if ran_sam:
                            sam_age = int(pkg["age"])
                            async_ages.append(sam_age)
                    else:
                        mk = None
                        ran_sam = False
                else:
                    ran_sam = (((fi - t0) % sam_stride) == 0)
                    mk = sam.track_objects(rgbs[fi], frame_id=fi, depth_m=deps[fi])[0] if ran_sam else None
                    sync_prov = _sync_sam_mask_provenance(sam, [0], [mk]) if ran_sam else None
                t_sam_fg_ms = (time.perf_counter() - t_sam_fg0) * 1000.0
                ev_s1.record(main_stream)
                poses, info = trk.step(
                    rgbs[fi], deps[fi], [mk],
                    mask_provenance=(sync_prov if (async_sam is None and ran_sam) else None),
                )
                ev_t1.record(main_stream)
                ev_t1.synchronize()
                if async_sam is not None and (((fi - t0) + 1) % sam_stride == 0):
                    async_sam.submit(fi, rgbs[fi], [0], deps[fi])
                t_done = time.perf_counter()

                svc_ms = (t_done - t_start) * 1000.0
                a_ms = (t_done - t_arr) * 1000.0
                e2e_ms.append(svc_ms)
                arr_from_t0_ms.append(a_ms)
                arr_all_inputs_ms.append(a_ms)
                if startup_drained:
                    arr_steady_ms.append(a_ms)
                q_ms_list.append(q_ms)
                trk_ms.append(info["ms"])
                sam_fg_ms.append(t_sam_fg_ms if ran_sam else 0.0)
                tf_ids.append(fi); tf_arr.append(t_arr); tf_start.append(t_start); tf_done.append(t_done)
                tf_sam.append(ran_sam); tf_ent.append(False); tf_age.append(sam_age); tf_avail.append(True)
                if info.get("channel_stats", {}).get("has_frame_mask", False):
                    inl_masked.append(float(info["inliers"][0]))
                else:
                    inl_bridged.append(float(info["inliers"][0]))
                raw_preds.append(poses[0])
                if masks_log is not None:
                    masks_log.append(mk if mk is not None else masks_log[-1])

            if async_sam is not None:
                async_sam.flush()
            sam_stats = _async_sam_stats(async_sam, async_ages, sam_val_rejects)
            kfs_n = len(trk.keyframes[0])
            relocs_n = int(trk.reloc_count[0])
            unflips_n = int(trk.unflip_hits[0])
            surf_born = int(trk.inner.total_surfels_born[0])
            trace_copy = list(trk.decision_trace) if cfg.record_trace else None
            # P1-3: Join worker & run final teardown stream sync BEFORE collecting definitive worker stats / fault check!
            trk.close()
            wstats = _worker_stats(trk)
            if wstats.get("worker_stream_faulted"):
                raise RuntimeError(f"Benchmark run invalidated by permanent worker stream fault: {wstats.get('last_worker_sync_error')}")
        finally:
            trk.close()

    # Evaluation scoring strictly OUTSIDE timed replay loop!
    preds = [p @ Toff for p in raw_preds]
    valid_idx = [ri for ri in range(len(raw_preds)) if seq.valid_gt[t0 + ri]]
    pv = [preds[ri] for ri in valid_idx]
    gv = [seq.gt_poses[t0 + ri] for ri in valid_idx]
    add, adds, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts)
    if not arr_steady_ms:
        arr_steady_ms = list(arr_from_t0_ms)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, f"ho3d_v14_{sn}.npy"), np.asarray(preds, dtype=np.float32))
        _save_timing_trace(save_dir, f"ho3d_v14_{sn}", pacer.t_origin, tf_ids, tf_arr, tf_start, tf_done, tf_sam, tf_ent, sam_ages=tf_age, pose_available=tf_avail)
        if masks_log is not None:
            packed = np.stack([np.packbits((m > 0).astype(np.uint8).ravel()) for m in masks_log], axis=0)
            np.savez_compressed(os.path.join(save_dir, f"ho3d_v14_{sn}_masks.npz"), masks_packed=packed, H=480, W=640)
        if trace_copy is not None:
            json.dump(trace_copy, open(os.path.join(save_dir, f"ho3d_v14_{sn}_trace.json"), "w"), indent=2)

    out = {
        "sequence": sn, "object": seq.obj_name,
        "num_frames": seq.num_frames, "n_eval_frames": len(valid_idx),
        "init_protocol": "zero_cad_mesh_gt3d_bbox_projected_frame0_prompt_causal_sam2",
        "init_ms": round(init_ms, 1),
        "init_ms_exact": float(init_ms),
        "startup_backlog_frames": int(startup_backlog_frames),
        "sam2_stride": sam_stride, "camera_hz": camera_hz,
        "add_auc": round(compute_bop_auc(add, 0.1), 2),
        "adds_auc": round(compute_bop_auc(adds, 0.1), 2),
        "add_auc_exact": float(compute_bop_auc(add, 0.1)),
        "adds_auc_exact": float(compute_bop_auc(adds, 0.1)),
        "med_rot_deg": round(float(np.median(rot)), 2),
        "med_trans_mm": round(float(np.median(trn)), 2),
        "med_rot_deg_exact": float(np.median(rot)),
        "med_trans_mm_exact": float(np.median(trn)),
        "kfs": kfs_n, "relocs": relocs_n, "unflips": unflips_n, "surfels_born": surf_born,
        "masked_inl_mean": round(float(np.mean(inl_masked)), 1) if inl_masked else None,
        "bridged_inl_mean": round(float(np.mean(inl_bridged)), 1) if inl_bridged else None,
        "e2e": _stats_ms(e2e_ms, budget_ms),
        "arrival_to_pose": _stats_ms(arr_steady_ms, budget_ms),
        "arrival_to_pose_from_t0": _stats_ms(arr_from_t0_ms, budget_ms),
        "arrival_to_pose_all_inputs": _stats_ms(arr_all_inputs_ms, budget_ms),
        "queue_delay_mean_ms": round(float(np.mean(q_ms_list)), 2) if q_ms_list else 0.0,
        "queue_delay_max_ms": round(float(np.max(q_ms_list)), 2) if q_ms_list else 0.0,
        "late_start_frames": int(pacer.late_start_frames),
        "sam_fg_poll_warp_ms_mean": round(float(np.mean([x for x in sam_fg_ms if x > 0])), 2) if any(x > 0 for x in sam_fg_ms) else 0.0,
        "sam_async": sam_stats,
        "trk": _stats_ms(trk_ms, budget_ms),
        "worker": wstats,
    }
    return out, e2e_ms, trk_ms, arr_steady_ms, arr_from_t0_ms, arr_all_inputs_ms


def eval_ycbineoat_seq_fair(
    sn: str, eng, xf, rm, sam: OnlineMultiObjSAM2Tracker, cfg: BayesSurfelPGOConfig,
    sam_stride: int = 3, camera_hz: float = 30.0, save_dir: Optional[str] = None,
    async_sam: Optional[AsyncSAM2Worker] = None,
    fg_stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[dict, List[float], List[float], List[float], List[float], List[float]]:
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(i) for i in range(seq.num_frames)]
    deps = [seq.get_depth(i) for i in range(seq.num_frames)]
    m0_ds = seq.get_mask(0)
    assert m0_ds is not None

    main_stream = fg_stream if fg_stream is not None else torch.cuda.current_stream()
    if async_sam is not None:
        async_sam.flush()
        async_sam.reset_stats()
    main_stream.synchronize()
    # P1-3: Bind startup clock strictly to Frame-0 camera arrival BEFORE initialization!
    pacer = FixedOriginFIFOPacer(camera_hz, base_idx=0)
    t_init0 = pacer.t_origin
    with torch.cuda.stream(main_stream):
        sam.reset(1)
        m0 = sam.init_object_from_mask(0, rgbs[0], m0_ds, frame_id=0)
        trk = BayesSurfelPGOTracker(seq.K, 480, 640, 1, cfg=cfg, cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)
        try:
            Tp0 = trk.initialize_object(0, rgbs[0], deps[0], m0)
            if Tp0 is None:
                sam.clear_object(0)
                raise AssertionError(f"YCBInEOAT {sn} Frame-0 initialization failed!")
            main_stream.synchronize()
            t_init_done = time.perf_counter()
            init_ms = (t_init_done - t_init0) * 1000.0
            Toff = np.linalg.inv(Tp0) @ seq.gt_poses[0]

            raw_preds = [Tp0]
            e2e_ms, trk_ms, arr_from_t0_ms, arr_steady_ms, sam_fg_ms, q_ms_list = [], [], [], [], [], []
            arr_all_inputs_ms: List[float] = [init_ms]
            tf_ids, tf_arr, tf_start, tf_done, tf_sam, tf_ent, tf_age, tf_avail = [0], [t_init0], [t_init0], [t_init_done], [True], [True], [0], [True]
            async_ages: List[int] = []
            sam_val_rejects = 0
            inl_masked, inl_bridged = [], []
            budget_ms = 1000.0 / camera_hz if camera_hz > 0 else 33.33
            startup_drained = False
            startup_backlog_frames = 0
            ev_s0, ev_s1, ev_t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

            for i in range(1, seq.num_frames):
                t_arr, t_start, q_ms = pacer.wait_for_frame(i)
                if (not startup_drained) and (q_ms <= 1.0):
                    startup_drained = True
                if not startup_drained:
                    startup_backlog_frames += 1
                ev_s0.record(main_stream)
                t_sam_fg0 = time.perf_counter()
                sam_age = 0
                if async_sam is not None:
                    pkg = async_sam.poll_latest(i, max_age=2)
                    if pkg is not None:
                        w_masks, n_rej = trk.warp_and_validate_async_masks(pkg, deps[i], active_obj_ids=[0], max_age=2)
                        sam_val_rejects += n_rej
                        mk = w_masks[0]
                        ran_sam = mk is not None
                        if ran_sam:
                            sam_age = int(pkg["age"])
                            async_ages.append(sam_age)
                    else:
                        mk = None
                        ran_sam = False
                else:
                    ran_sam = (i % sam_stride == 0)
                    mk = sam.track_objects(rgbs[i], frame_id=i, depth_m=deps[i])[0] if ran_sam else None
                    sync_prov = _sync_sam_mask_provenance(sam, [0], [mk]) if ran_sam else None
                t_sam_fg_ms = (time.perf_counter() - t_sam_fg0) * 1000.0
                ev_s1.record(main_stream)
                poses, info = trk.step(
                    rgbs[i], deps[i], [mk],
                    mask_provenance=(sync_prov if (async_sam is None and ran_sam) else None),
                )
                ev_t1.record(main_stream)
                ev_t1.synchronize()
                if async_sam is not None and ((i + 1) % sam_stride == 0):
                    async_sam.submit(i, rgbs[i], [0], deps[i])
                t_done = time.perf_counter()

                svc_ms = (t_done - t_start) * 1000.0
                a_ms = (t_done - t_arr) * 1000.0
                e2e_ms.append(svc_ms)
                arr_from_t0_ms.append(a_ms)
                arr_all_inputs_ms.append(a_ms)
                if startup_drained:
                    arr_steady_ms.append(a_ms)
                q_ms_list.append(q_ms)
                trk_ms.append(info["ms"])
                sam_fg_ms.append(t_sam_fg_ms if ran_sam else 0.0)
                tf_ids.append(i); tf_arr.append(t_arr); tf_start.append(t_start); tf_done.append(t_done)
                tf_sam.append(ran_sam); tf_ent.append(False); tf_age.append(sam_age); tf_avail.append(True)
                if info.get("channel_stats", {}).get("has_frame_mask", False):
                    inl_masked.append(float(info["inliers"][0]))
                else:
                    inl_bridged.append(float(info["inliers"][0]))
                raw_preds.append(poses[0])

            if async_sam is not None:
                async_sam.flush()
            sam_stats = _async_sam_stats(async_sam, async_ages, sam_val_rejects)
            kfs_n = len(trk.keyframes[0])
            relocs_n = int(trk.reloc_count[0])
            unflips_n = int(trk.unflip_hits[0])
            surf_born = int(trk.inner.total_surfels_born[0])
            trace_copy = list(trk.decision_trace) if cfg.record_trace else None
            # P1-3: Join worker & run final teardown stream sync BEFORE collecting definitive worker stats / fault check!
            trk.close()
            wstats = _worker_stats(trk)
            if wstats.get("worker_stream_faulted"):
                raise RuntimeError(f"Benchmark run invalidated by permanent worker stream fault: {wstats.get('last_worker_sync_error')}")
        finally:
            trk.close()

    # Evaluation scoring strictly OUTSIDE timed replay loop!
    preds = [p @ Toff for p in raw_preds]
    eval_idx = [i for i in range(seq.num_frames) if seq.gt_poses[i] is not None]
    pv = [preds[i] for i in eval_idx]
    gv = [seq.gt_poses[i] for i in eval_idx]
    add_raw, adds_raw, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts)
    pts_ctr, is_shifted, bmid_mm = deterministic_centered_model_pts(seq)
    add_ctr, adds_ctr, _, _ = compute_add_adds_batch(pv, gv, pts_ctr)
    if not arr_steady_ms:
        arr_steady_ms = list(arr_from_t0_ms)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, f"eoat_v14_{sn}.npy"), np.asarray(preds, dtype=np.float32))
        _save_timing_trace(save_dir, f"eoat_v14_{sn}", pacer.t_origin, tf_ids, tf_arr, tf_start, tf_done, tf_sam, tf_ent, sam_ages=tf_age, pose_available=tf_avail)
        if trace_copy is not None:
            json.dump(trace_copy, open(os.path.join(save_dir, f"eoat_v14_{sn}_trace.json"), "w"), indent=2)

    out = {
        "sequence": sn, "object": seq.obj_name, "is_std5": sn in STD5_SEQS,
        "num_frames": seq.num_frames, "n_eval_frames": len(eval_idx),
        "init_protocol": "frame0_dataset_mask_only_causal_sam2",
        "init_ms": round(init_ms, 1),
        "init_ms_exact": float(init_ms),
        "startup_backlog_frames": int(startup_backlog_frames),
        "sam2_stride": sam_stride, "camera_hz": camera_hz,
        "add_auc": round(compute_bop_auc(add_ctr, 0.1), 2),
        "adds_auc": round(compute_bop_auc(adds_ctr, 0.1), 2),
        "add_auc_raw_mesh": round(compute_bop_auc(add_raw, 0.1), 2),
        "adds_auc_raw_mesh": round(compute_bop_auc(adds_raw, 0.1), 2),
        "add_auc_exact": float(compute_bop_auc(add_ctr, 0.1)),
        "adds_auc_exact": float(compute_bop_auc(adds_ctr, 0.1)),
        "add_auc_raw_mesh_exact": float(compute_bop_auc(add_raw, 0.1)),
        "adds_auc_raw_mesh_exact": float(compute_bop_auc(adds_raw, 0.1)),
        "mesh_centered": is_shifted, "mesh_bmid_mm": bmid_mm,
        "med_rot_deg": round(float(np.median(rot)), 2),
        "med_trans_mm": round(float(np.median(trn)), 2),
        "med_rot_deg_exact": float(np.median(rot)),
        "med_trans_mm_exact": float(np.median(trn)),
        "kfs": kfs_n, "relocs": relocs_n, "unflips": unflips_n, "surfels_born": surf_born,
        "masked_inl_mean": round(float(np.mean(inl_masked)), 1) if inl_masked else None,
        "bridged_inl_mean": round(float(np.mean(inl_bridged)), 1) if inl_bridged else None,
        "e2e": _stats_ms(e2e_ms, budget_ms),
        "arrival_to_pose": _stats_ms(arr_steady_ms, budget_ms),
        "arrival_to_pose_from_t0": _stats_ms(arr_from_t0_ms, budget_ms),
        "arrival_to_pose_all_inputs": _stats_ms(arr_all_inputs_ms, budget_ms),
        "queue_delay_mean_ms": round(float(np.mean(q_ms_list)), 2) if q_ms_list else 0.0,
        "queue_delay_max_ms": round(float(np.max(q_ms_list)), 2) if q_ms_list else 0.0,
        "late_start_frames": int(pacer.late_start_frames),
        "sam_fg_poll_warp_ms_mean": round(float(np.mean([x for x in sam_fg_ms if x > 0])), 2) if any(x > 0 for x in sam_fg_ms) else 0.0,
        "sam_async": sam_stats,
        "trk": _stats_ms(trk_ms, budget_ms),
        "worker": wstats,
    }
    return out, e2e_ms, trk_ms, arr_steady_ms, arr_from_t0_ms, arr_all_inputs_ms


def eval_ymt_seq_fair(
    sn: str, eng, xf, rm, sam: OnlineMultiObjSAM2Tracker, cfg: BayesSurfelPGOConfig,
    sam_stride: int = 3, camera_hz: float = 30.0, save_dir: Optional[str] = None,
    async_sam: Optional[AsyncSAM2Worker] = None,
    fg_stream: Optional[torch.cuda.Stream] = None,
) -> Tuple[dict, List[float], List[float], List[float], List[float], List[float]]:
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    K_obj = len(seq.objects)
    rgbs = [seq.get_rgb(i) for i in range(seq.num_frames)]
    deps = [seq.get_depth(i) for i in range(seq.num_frames)]

    # P1-3 & P0-5b: Preload ALL evaluation GT poses AND ALL candidate entry masks (compact bitpacked) into RAM BEFORE
    # timed replay! Zero disk I/O during timed loop AND failed entries NEVER lose retry candidates on later frames!
    gt_poses_ram: List[List[Optional[np.ndarray]]] = [
        [seq.get_gt_pose(fi, o) if seq.observable[o][fi] else None for fi in range(seq.num_frames)]
        for o in seq.objects
    ]
    entry_masks_packed: Dict[int, Dict[int, np.ndarray]] = {}
    for m, o in enumerate(seq.objects):
        for fi in range(seq.num_frames):
            if seq.observable[o][fi]:
                m_t0 = seq.get_mask(fi, o)
                if m_t0 is not None and int(cv2.countNonZero(m_t0)) >= 400:
                    entry_masks_packed.setdefault(fi, {})[m] = np.packbits((m_t0 > 0).astype(np.uint8).ravel())

    main_stream = fg_stream if fg_stream is not None else torch.cuda.current_stream()
    if async_sam is not None:
        async_sam.flush()
        async_sam.reset_stats()
    main_stream.synchronize()
    with torch.cuda.stream(main_stream):
        sam.reset(K_obj)
        trk = BayesSurfelPGOTracker(seq.K, 480, 640, K_obj, cfg=cfg, cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)
        try:
            inited = [False] * K_obj
            init_frame_of = [-1] * K_obj
            raw_poses = [np.repeat(np.eye(4, dtype=np.float32)[None], seq.num_frames, axis=0) for _ in range(K_obj)]
            has_pred = [[False] * seq.num_frames for _ in range(K_obj)]

            e2e_ms, trk_ms, arr_from_t0_ms, arr_steady_ms, sam_fg_ms, q_ms_list = [], [], [], [], [], []
            arr_all_inputs_ms: List[float] = []
            tf_ids, tf_arr, tf_start, tf_done, tf_sam, tf_ent, tf_age, tf_avail = [], [], [], [], [], [], [], []
            async_ages: List[int] = []
            sam_val_rejects = 0
            init_obj_ms_list, entry_frame_ms_list = [], []
            n_entry_frames = 0
            budget_ms = 1000.0 / camera_hz if camera_hz > 0 else 33.33
            # P1-3: Bind startup pacer strictly to first camera arrival (frame 0) BEFORE any entry/tracking!
            pacer = FixedOriginFIFOPacer(camera_hz, base_idx=0)
            startup_drained = False
            startup_backlog_frames = 0
            ev_s0, ev_s1, ev_t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

            for fi in range(seq.num_frames):
                rgb, dep = rgbs[fi], deps[fi]
                t_arr, t_start, q_ms = pacer.wait_for_frame(fi)

                # Collect ALL uninitialized simultaneous entrants on frame fi from preloaded RAM (ZERO disk I/O!)
                raw_entrants: Dict[int, np.ndarray] = {}
                cand_map = entry_masks_packed.get(fi)
                if cand_map:
                    for m, packed_m in cand_map.items():
                        if not inited[m]:
                            raw_entrants[m] = np.unpackbits(packed_m)[: 480 * 640].reshape(480, 640)

                newly_inited: List[int] = []
                entrant_masks: Dict[int, np.ndarray] = {}
                had_entry_work = False
                if raw_entrants:
                    had_entry_work = True
                    n_entry_frames += 1
                    if async_sam is not None:
                        async_sam.flush()
                    main_stream.synchronize()
                    t_ef0 = time.perf_counter()
                    c_poses, c_masks, c_ms = try_init_simultaneous_entrants(
                        raw_entrants, rgb, dep, fi, sam, trk, main_stream=main_stream
                    )
                    init_obj_ms_list.extend(c_ms)
                    for m in sorted(c_poses.keys()):
                        inited[m] = True
                        init_frame_of[m] = fi
                        newly_inited.append(m)
                        entrant_masks[m] = c_masks[m]
                        raw_poses[m][fi] = c_poses[m]
                        has_pred[m][fi] = True
                    main_stream.synchronize()
                    t_ef_done = time.perf_counter()
                    entry_only_ms = (t_ef_done - t_ef0) * 1000.0

                active_existing = [m for m in range(K_obj) if inited[m] and (m not in newly_inited)]
                if not active_existing:
                    # Reporting-1: ALWAYS emit a timing row & all-inputs latency entry even on delayed-entry idle frames!
                    if had_entry_work:
                        entry_frame_ms_list.append(entry_only_ms)
                        arr_all_inputs_ms.append((t_ef_done - t_arr) * 1000.0)
                        tf_ids.append(fi); tf_arr.append(t_arr); tf_start.append(t_start); tf_done.append(t_ef_done)
                        tf_sam.append(True); tf_ent.append(True); tf_age.append(0); tf_avail.append(bool(newly_inited))
                    else:
                        t_idle_done = time.perf_counter()
                        arr_all_inputs_ms.append((t_idle_done - t_arr) * 1000.0)
                        tf_ids.append(fi); tf_arr.append(t_arr); tf_start.append(t_start); tf_done.append(t_idle_done)
                        tf_sam.append(False); tf_ent.append(False); tf_age.append(0); tf_avail.append(False)
                    continue

                if (not startup_drained) and (q_ms <= 1.0):
                    startup_drained = True
                if (not startup_drained) and (not had_entry_work):
                    startup_backlog_frames += 1

                ev_s0.record(main_stream)
                t_sam_fg0 = time.perf_counter()
                sam_age = 0
                sync_prov_ymt: Optional[Dict[int, str]] = None
                if async_sam is not None and (not had_entry_work):
                    pkg = async_sam.poll_latest(fi, max_age=2)
                    if pkg is not None:
                        w_masks, n_rej = trk.warp_and_validate_async_masks(pkg, dep, active_obj_ids=active_existing, max_age=2)
                        sam_val_rejects += n_rej
                        masks_step = [w_masks[m] if m in active_existing else None for m in range(K_obj)]
                        ran_sam = any(masks_step[m] is not None for m in active_existing)
                        if ran_sam:
                            sam_age = int(pkg["age"])
                            async_ages.append(sam_age)
                    else:
                        masks_step = [None] * K_obj
                        ran_sam = False
                else:
                    ran_sam = had_entry_work or ((fi % sam_stride) == 0)
                    if ran_sam:
                        sam_out = sam.track_objects(
                            rgb, obj_ids=active_existing, frame_id=fi, depth_m=dep,
                            entrant_masks=entrant_masks if entrant_masks else None,
                        )
                        masks_step = [sam_out[m] if m in active_existing else None for m in range(K_obj)]
                        sync_prov_ymt = _sync_sam_mask_provenance(sam, active_existing, masks_step)
                    else:
                        masks_step = [None] * K_obj
                t_sam_fg_ms = (time.perf_counter() - t_sam_fg0) * 1000.0
                ev_s1.record(main_stream)

                poses, info = trk.step(
                    rgb, dep, masks_step,
                    skip_obj_ids=newly_inited if newly_inited else None,
                    mask_provenance=sync_prov_ymt,
                )
                ev_t1.record(main_stream)
                ev_t1.synchronize()
                all_active_after = [m for m in range(K_obj) if inited[m]]
                if async_sam is not None and (not had_entry_work) and ((fi + 1) % sam_stride == 0):
                    async_sam.submit(fi, rgb, all_active_after, dep)
                t_done = time.perf_counter()

                tot_service_ms = (t_done - t_start) * 1000.0
                a_ms = (t_done - t_arr) * 1000.0
                arr_all_inputs_ms.append(a_ms)
                tf_ids.append(fi); tf_arr.append(t_arr); tf_start.append(t_start); tf_done.append(t_done)
                tf_sam.append(ran_sam); tf_ent.append(had_entry_work); tf_age.append(sam_age); tf_avail.append(True)
                if had_entry_work:
                    entry_frame_ms_list.append(tot_service_ms)
                else:
                    e2e_ms.append(tot_service_ms)
                    arr_from_t0_ms.append(a_ms)
                    if startup_drained:
                        arr_steady_ms.append(a_ms)
                    q_ms_list.append(q_ms)
                    trk_ms.append(info["ms"])
                    sam_fg_ms.append(t_sam_fg_ms if ran_sam else 0.0)

                for m in active_existing:
                    raw_poses[m][fi] = poses[m]
                    has_pred[m][fi] = True

            if async_sam is not None:
                async_sam.flush()
            sam_stats = _async_sam_stats(async_sam, async_ages, sam_val_rejects)
            kfs_list = [int(len(trk.keyframes[m])) for m in range(K_obj)]
            relocs_list = [int(trk.reloc_count[m]) for m in range(K_obj)]
            unflips_list = [int(trk.unflip_hits[m]) for m in range(K_obj)]
            born_list = [int(trk.inner.total_surfels_born[m]) for m in range(K_obj)]
            trace_copy = list(trk.decision_trace) if cfg.record_trace else None
            # P1-3: Join worker & run final teardown stream sync BEFORE collecting definitive worker stats / fault check!
            trk.close()
            wstats = _worker_stats(trk)
            if wstats.get("worker_stream_faulted"):
                raise RuntimeError(f"Benchmark run invalidated by permanent worker stream fault: {wstats.get('last_worker_sync_error')}")
        finally:
            trk.close()

    # P1-3 & P0-5b: Compute ALL GT alignment & ADD/ADD-S strictly OUTSIDE timed replay loop!
    # Include ALL observable GT object-frames in scoring denominator (missed predictions count as 0 AUC)!
    all_poses = [np.repeat(np.eye(4, dtype=np.float32)[None], seq.num_frames, axis=0) for _ in range(K_obj)]
    obj_res = {}
    for m, o in enumerate(seq.objects):
        preds_eval_m, gts_eval_m = [], []
        n_missed_obs = 0
        fi0 = init_frame_of[m]
        Toff_m = (np.linalg.inv(raw_poses[m][fi0]) @ gt_poses_ram[m][fi0]) if (fi0 >= 0 and gt_poses_ram[m][fi0] is not None) else None
        for fi in range(seq.num_frames):
            is_obs = bool(seq.observable[o][fi] and gt_poses_ram[m][fi] is not None)
            if Toff_m is not None and fi >= fi0 and has_pred[m][fi]:
                Tp = raw_poses[m][fi] @ Toff_m
                all_poses[m][fi] = Tp
                if is_obs:
                    preds_eval_m.append(Tp)
                    gts_eval_m.append(gt_poses_ram[m][fi])
            elif is_obs:
                n_missed_obs += 1
        add, adds, rot, trn = compute_add_adds_batch(preds_eval_m, gts_eval_m, seq.model_pts[o])
        if n_missed_obs > 0:
            add = np.concatenate([add, np.full((n_missed_obs,), 1.0, dtype=np.float64)])
            adds = np.concatenate([adds, np.full((n_missed_obs,), 1.0, dtype=np.float64)])
            rot = np.concatenate([rot, np.full((n_missed_obs,), 180.0, dtype=np.float64)])
            trn = np.concatenate([trn, np.full((n_missed_obs,), 1000.0, dtype=np.float64)])
        obj_res[o] = {
            "n_eval": int(len(add)),
            "n_missed_obs": int(n_missed_obs),
            "add_auc": round(compute_bop_auc(add, 0.1), 2),
            "adds_auc": round(compute_bop_auc(adds, 0.1), 2),
            "add_auc_exact": float(compute_bop_auc(add, 0.1)),
            "adds_auc_exact": float(compute_bop_auc(adds, 0.1)),
            "med_rot_deg": round(float(np.median(rot)), 2) if len(rot) > 0 else 180.0,
            "med_trans_mm": round(float(np.median(trn)), 2) if len(trn) > 0 else 1000.0,
            "kfs": kfs_list[m],
            "relocs": relocs_list[m],
            "unflips": unflips_list[m],
            "surfels_born": born_list[m],
        }
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            np.save(os.path.join(save_dir, f"ymt_v14_{sn}__{o}.npy"), all_poses[m])
    if save_dir:
        _save_timing_trace(save_dir, f"ymt_v14_{sn}", pacer.t_origin, tf_ids, tf_arr, tf_start, tf_done, tf_sam, tf_ent, sam_ages=tf_age, pose_available=tf_avail)
        if trace_copy is not None:
            json.dump(trace_copy, open(os.path.join(save_dir, f"ymt_v14_{sn}_trace.json"), "w"), indent=2)
    if not arr_steady_ms:
        arr_steady_ms = list(arr_from_t0_ms)

    out = {
        "sequence": sn, "K_obj": K_obj, "objects_list": list(seq.objects),
        "num_frames": seq.num_frames,
        "n_visible_obj_frames": int(sum(v["n_eval"] for v in obj_res.values())),
        "init_protocol": "prompted_first_entry_dataset_mask_only_multiobj_causal_sam2",
        "init_obj_ms_mean": round(float(np.mean(init_obj_ms_list)), 1) if init_obj_ms_list else None,
        "entry_frame_ms_mean": round(float(np.mean(entry_frame_ms_list)), 1) if entry_frame_ms_list else None,
        "n_entry_frames": int(n_entry_frames),
        "n_entries_total": int(len(init_obj_ms_list)),
        "startup_backlog_frames": int(startup_backlog_frames),
        "sam2_stride": sam_stride, "camera_hz": camera_hz,
        "seq_add_auc_exact": float(np.mean([v.get("add_auc_exact", v["add_auc"]) for v in obj_res.values()])),
        "seq_adds_auc_exact": float(np.mean([v.get("adds_auc_exact", v["adds_auc"]) for v in obj_res.values()])),
        "seq_add_auc": round(float(np.mean([v.get("add_auc_exact", v["add_auc"]) for v in obj_res.values()])), 2),
        "seq_adds_auc": round(float(np.mean([v.get("adds_auc_exact", v["adds_auc"]) for v in obj_res.values()])), 2),
        "e2e": _stats_ms(e2e_ms, budget_ms),
        "arrival_to_pose": _stats_ms(arr_steady_ms, budget_ms),
        "arrival_to_pose_from_t0": _stats_ms(arr_from_t0_ms, budget_ms),
        "arrival_to_pose_all_inputs": _stats_ms(arr_all_inputs_ms, budget_ms),
        "queue_delay_mean_ms": round(float(np.mean(q_ms_list)), 2) if q_ms_list else 0.0,
        "queue_delay_max_ms": round(float(np.max(q_ms_list)), 2) if q_ms_list else 0.0,
        "late_start_frames": int(pacer.late_start_frames),
        "sam_fg_poll_warp_ms_mean": round(float(np.mean([x for x in sam_fg_ms if x > 0])), 2) if any(x > 0 for x in sam_fg_ms) else 0.0,
        "sam_async": sam_stats,
        "trk": _stats_ms(trk_ms, budget_ms),
        "worker": wstats,
        "objects": obj_res,
    }
    return out, e2e_ms, trk_ms, arr_steady_ms, arr_from_t0_ms, arr_all_inputs_ms


def _safe_mean(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(x) for x in vals if x is not None]
    return round(float(np.mean(clean)), 2) if clean else None


def _agg_bench(
    vals: List[dict], pooled_e2e: List[float], pooled_trk: List[float], pooled_arr: List[float],
    budget_ms: float, is_ymt: bool = False, is_eoat: bool = False,
    pooled_arr_from_t0: Optional[List[float]] = None,
    pooled_arr_all_inputs: Optional[List[float]] = None,
) -> dict:
    if not vals:
        return {}
    out = {
        "n_seqs": len(vals),
        "total_input_frames": int(sum(v["num_frames"] for v in vals)),
        "pooled_e2e": _stats_ms(pooled_e2e, budget_ms),
        "pooled_arrival_to_pose": _stats_ms(pooled_arr, budget_ms),
        "pooled_arrival_to_pose_from_t0": _stats_ms(pooled_arr_from_t0 if pooled_arr_from_t0 is not None else pooled_arr, budget_ms),
        "pooled_arrival_to_pose_all_inputs": _stats_ms(pooled_arr_all_inputs if pooled_arr_all_inputs is not None else pooled_arr, budget_ms),
        "pooled_trk": _stats_ms(pooled_trk, budget_ms),
        "total_late_start_frames": int(sum(v.get("late_start_frames", 0) for v in vals)),
        "total_startup_backlog_frames": int(sum(v.get("startup_backlog_frames", 0) for v in vals)),
        "seq_avg_e2e_mean_ms": _safe_mean([v["e2e"].get("mean_ms_exact", v["e2e"]["mean_ms"]) for v in vals]),
        "seq_avg_e2e_p95_ms": _safe_mean([v["e2e"].get("p95_ms_exact", v["e2e"]["p95_ms"]) for v in vals]),
        "seq_avg_over_budget_pct": _safe_mean([v["e2e"].get("over_budget_pct_exact", v["e2e"]["over_budget_pct"]) for v in vals]),
        "worker_pgo_mean_ms": _safe_mean([v["worker"].get("worker_pgo_mean_ms_exact", v["worker"]["worker_pgo_mean_ms"]) for v in vals]),
        "worker_pgo_p95_ms": _safe_mean([v["worker"].get("worker_pgo_p95_ms_exact", v["worker"]["worker_pgo_p95_ms"]) for v in vals]),
        "worker_reloc_mean_ms": _safe_mean([v["worker"].get("worker_reloc_mean_ms_exact", v["worker"]["worker_reloc_mean_ms"]) for v in vals]),
        "actual_lag_harvested_mean_f": _safe_mean([v["worker"].get("actual_lag_harvested_mean_f_exact", v["worker"]["actual_lag_harvested_mean_f"]) for v in vals]),
        "actual_lag_applied_mean_f": _safe_mean([v["worker"].get("actual_lag_applied_mean_f_exact", v["worker"]["actual_lag_applied_mean_f"]) for v in vals]),
        "total_jobs_superseded": int(sum(v["worker"]["jobs_superseded"] for v in vals)),
        "total_reloc_overwritten": int(sum(v["worker"]["reloc_overwritten"] for v in vals)),
        "total_pgo_skipped_busy": int(sum(v["worker"]["pgo_skipped_busy"] for v in vals)),
        "total_xfeat_lock_skips": int(sum(v["worker"].get("xfeat_lock_skips", 0) for v in vals)),
        "sam_worker_mean_ms": _safe_mean([v.get("sam_async", {}).get("sam_worker_mean_ms_exact", v.get("sam_async", {}).get("sam_worker_mean_ms")) for v in vals]),
        "sam_worker_p95_ms": _safe_mean([v.get("sam_async", {}).get("sam_worker_p95_ms_exact", v.get("sam_async", {}).get("sam_worker_p95_ms")) for v in vals]),
        "sam_async_age_mean": _safe_mean([v.get("sam_async", {}).get("sam_async_age_mean_exact", v.get("sam_async", {}).get("sam_async_age_mean")) for v in vals]),
        "total_sam_stale_drops": int(sum(v.get("sam_async", {}).get("sam_stale_drops", 0) for v in vals)),
        "total_sam_skipped_busy": int(sum(v.get("sam_async", {}).get("sam_skipped_busy", 0) for v in vals)),
        "total_sam_live_val_rejects": int(sum(v.get("sam_async", {}).get("sam_live_val_rejects", 0) for v in vals)),
    }
    if is_ymt:
        all_objs = [ov for v in vals for ov in v["objects"].values()]
        uniq_objs = sorted({o for v in vals for o in v["objects"].keys()})
        out["n_obj_seq_instances"] = len(all_objs)
        out["n_unique_objects"] = len(uniq_objs)
        out["total_visible_obj_frames"] = int(sum(v["n_visible_obj_frames"] for v in vals))
        obj_add_ex = float(np.mean([x.get("add_auc_exact", x["add_auc"]) for x in all_objs]))
        obj_adds_ex = float(np.mean([x.get("adds_auc_exact", x["adds_auc"]) for x in all_objs]))
        seq_add_ex = float(np.mean([float(np.mean([ov.get("add_auc_exact", ov["add_auc"]) for ov in v["objects"].values()])) for v in vals]))
        seq_adds_ex = float(np.mean([float(np.mean([ov.get("adds_auc_exact", ov["adds_auc"]) for ov in v["objects"].values()])) for v in vals]))
        out["obj_mean_add_auc"] = round(obj_add_ex, 2)
        out["obj_mean_adds_auc"] = round(obj_adds_ex, 2)
        out["obj_mean_add_auc_exact"] = obj_add_ex
        out["obj_mean_adds_auc_exact"] = obj_adds_ex
        out["seq_mean_add_auc"] = round(seq_add_ex, 2)
        out["seq_mean_adds_auc"] = round(seq_adds_ex, 2)
        out["seq_mean_add_auc_exact"] = seq_add_ex
        out["seq_mean_adds_auc_exact"] = seq_adds_ex
    else:
        out["total_eval_frames"] = int(sum(v["n_eval_frames"] for v in vals))
        add_ex = float(np.mean([v.get("add_auc_exact", v["add_auc"]) for v in vals]))
        adds_ex = float(np.mean([v.get("adds_auc_exact", v["adds_auc"]) for v in vals]))
        out["mean_add_auc"] = round(add_ex, 2)
        out["mean_adds_auc"] = round(adds_ex, 2)
        out["mean_add_auc_exact"] = add_ex
        out["mean_adds_auc_exact"] = adds_ex
        out["mean_rot_deg"] = round(float(np.mean([v.get("med_rot_deg_exact", v["med_rot_deg"]) for v in vals])), 2)
        out["mean_trans_mm"] = round(float(np.mean([v.get("med_trans_mm_exact", v["med_trans_mm"]) for v in vals])), 2)
        out["init_ms_mean"] = _safe_mean([v.get("init_ms_exact", v["init_ms"]) for v in vals])
        if is_eoat:
            raw_add_ex = float(np.mean([v.get("add_auc_raw_mesh_exact", v["add_auc_raw_mesh"]) for v in vals]))
            raw_adds_ex = float(np.mean([v.get("adds_auc_raw_mesh_exact", v["adds_auc_raw_mesh"]) for v in vals]))
            out["mean_add_auc_raw_mesh"] = round(raw_add_ex, 2)
            out["mean_adds_auc_raw_mesh"] = round(raw_adds_ex, 2)
            out["mean_add_auc_raw_mesh_exact"] = raw_add_ex
            out["mean_adds_auc_raw_mesh_exact"] = raw_adds_ex
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam-stride", type=int, default=3)
    ap.add_argument("--camera-hz", type=float, default=30.0)
    ap.add_argument("--out-dir", default=os.path.join(_REPO_ROOT, "results/v14_3_frozen"))
    ap.add_argument("--only", default="", help="Optional comma-separated subset of sequence names")
    ap.add_argument("--trace", action="store_true", help="Record per-job decision traces")
    ap.add_argument("--sync-sam", action="store_true", help="Disable async SAM2 worker (synchronous fallback)")
    ap.add_argument("--allow-overwrite", action="store_true", help="Allow writing into an existing scratch dir")
    args = ap.parse_args()

    if os.path.exists(args.out_dir) and (not args.allow_overwrite):
        raise SystemExit(f"Refusing to overwrite existing frozen directory {args.out_dir}! Pass a fresh --out-dir.")
    os.makedirs(args.out_dir, exist_ok=True)
    pose_dir = os.path.join(args.out_dir, "poses")
    out_json = os.path.join(args.out_dir, "v14_all33_fair_wallclock.json")
    only_set: Optional[Set[str]] = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else None

    eng = FusedBayesSurfelCUDA()
    xf = GPUXFeatAnchor.get()
    rm = FastRoMaMatcher.get(res=336)
    sam = OnlineMultiObjSAM2Tracker(K_obj=3)
    async_sam: Optional[AsyncSAM2Worker] = None if args.sync_sam else AsyncSAM2Worker(sam)
    # Dedicated hardware high-priority non-blocking CUDA stream for foreground tracking (preempts background RoMa/SAM2!)
    fg_stream: Optional[torch.cuda.Stream] = torch.cuda.Stream(device="cuda", priority=-1) if torch.cuda.is_available() else None
    # Reporting-2: Explicit startup warmup OUTSIDE `assert` (never stripped by `python -O`!)
    # Warms up foreground CUDA stream, SAM2 bbox/mask init, AsyncSAM2Worker stream, and tracker init/step kernels
    # before timed replay begins so sequence #1 (AP10) never absorbs one-time CUDA JIT latency!
    _w_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    _w_dep = np.full((480, 640), 0.70, dtype=np.float32)
    _w_mk = np.zeros((480, 640), dtype=np.uint8); _w_mk[180:300, 260:380] = 1
    _w_K = np.array([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    _w_stream = fg_stream if fg_stream is not None else torch.cuda.current_stream()
    with torch.cuda.stream(_w_stream):
        sam.reset(1)
        _ = sam.init_object_from_bbox(0, _w_rgb, (260.0, 180.0, 380.0, 300.0), frame_id=0)
        sam.reset(1)
        sam.init_object_from_mask(0, _w_rgb, _w_mk, frame_id=0)
        _w_trk = BayesSurfelPGOTracker(_w_K, 480, 640, 1, cfg=BayesSurfelPGOConfig(async_pgo=True, enable_roma=True, enable_xfeat=True), cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)
        try:
            _w_trk.initialize_object(0, _w_rgb, _w_dep, _w_mk)
            _w_trk.step(_w_rgb, _w_dep, [_w_mk])
        finally:
            _w_trk.close()
    _w_stream.synchronize()
    if async_sam is not None:
        if not async_sam.warmup_sync(1, _w_rgb, [0], _w_dep):
            raise RuntimeError("AsyncSAM2Worker warmup did not execute!")
        async_sam.flush()
        async_sam.reset_stats()
    sam.reset(3)
    cfg = BayesSurfelPGOConfig(
        async_pgo=True, realtime_wallclock=True, enable_lag_comp=True, enable_unflip=True,
        record_trace=bool(args.trace),
    )
    budget_ms = 1000.0 / args.camera_hz

    res = {
        "version": f"{BayesSurfelPGOTracker.VERSION} (Clean-Room Single-Hash Frozen, {args.camera_hz:.0f}Hz Fixed-Origin FIFO Wall-Clock, {'Sync' if args.sync_sam else 'Async-Decoupled'} Causal SAM2.1-Tiny s={args.sam_stride})",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": collect_code_hashes(),
        "runtime_env": collect_runtime_env(),
        "tracker_config": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__},
        "gpu_start": gpu_telemetry(),
        "protocol": {
            "camera_hz": args.camera_hz,
            "pacer_mode": "immutable_fixed_origin_fifo_startup_bound",
            "sam2_stride": args.sam_stride,
            "sam2_mode": "sync" if args.sync_sam else "async_worker_max_age_2_3d_warp_live_depth_validated",
            "auc_threshold_m": 0.10,
            "gt_masks_after_init": False,
            "zero_disk_io_during_timed_loop": True,
            "per_frame_timings_saved": True,
            "all_inputs_arrival_published": True,
            "ymt_missed_obs_penalized_in_denominator": True,
            "ymt_scoring_convention": "2048-pt uniform vertex stride, pred->GT nearest-neighbor ADD-S, exact analytical CDF integral (1/0.1)*mean(max(0, 0.1-err)); differs slightly from public Point2Pose reference implementation",
            "ho3d_cad_mesh_input": False,
            "ho3d_frame0_prompt_source": "gt_objCorners3D_projected_2d_bbox",
            "hidden_done_wait": False,
            "foreground_only_stream_sync": True,
            "foreground_high_priority_stream": fg_stream is not None,
            "cpu_thread_pinning": {
                "torch_num_threads": int(torch.get_num_threads()),
                "cv2_num_threads": int(cv2.getNumThreads()),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            },
            "clean_room_distinct_dir": args.out_dir,
            "subset_only": sorted(only_set) if only_set else None,
        },
        "ho3d_v3": {"per_seq": {}, "summary": {}},
        "ycbineoat": {"per_seq": {}, "summary_all9": {}, "summary_std5": {}},
        "ycbmultitrack_real": {"per_seq": {}, "summary": {}},
    }

    try:
        # 1. HO3D-v3
        ho3d_seqs = sorted([d for d in os.listdir(ROOT_HO3D) if os.path.isdir(f"{ROOT_HO3D}/{d}/rgb")])
        if only_set is not None:
            ho3d_seqs = [s for s in ho3d_seqs if s in only_set]
        if ho3d_seqs:
            print(f"\n================ [1/3] HO3D-v3 ({len(ho3d_seqs)} seqs, {BayesSurfelPGOTracker.VERSION}, s={args.sam_stride} @ {args.camera_hz:.0f}Hz) ================", flush=True)
            h_e2e, h_trk, h_arr, h_arr0, h_all = [], [], [], [], []
            for sn in ho3d_seqs:
                r, em, tm, am, am0, aall = eval_ho3d_seq(
                    sn, eng, xf, rm, sam, cfg, sam_stride=args.sam_stride, camera_hz=args.camera_hz, save_dir=pose_dir, async_sam=async_sam, fg_stream=fg_stream
                )
                gc.collect()
                res["ho3d_v3"]["per_seq"][sn] = r
                h_e2e.extend(em); h_trk.extend(tm); h_arr.extend(am); h_arr0.extend(am0); h_all.extend(aall)
                print(
                    f"  [HO3D {sn:6s}] ADD={r['add_auc']:5.2f}% ADD-S={r['adds_auc']:5.2f}% rot={r['med_rot_deg']:5.1f}d trn={r['med_trans_mm']:4.1f}mm | "
                    f"E2E={r['e2e']['mean_ms']:4.1f}ms (P95={r['e2e']['p95_ms']:4.1f}ms, ArrP95={r['arrival_to_pose']['p95_ms']:4.1f}ms, AllP95={r['arrival_to_pose_all_inputs']['p95_ms']:4.1f}ms, >33ms={r['arrival_to_pose']['over_budget_pct']:4.1f}%) | "
                    f"kfs={r['kfs']:2d} rel={r['relocs']} uf={r['unflips']} born={r['surfels_born']} sup={r['worker']['jobs_superseded']}",
                    flush=True,
                )
            res["ho3d_v3"]["summary"] = _agg_bench(
                list(res["ho3d_v3"]["per_seq"].values()), h_e2e, h_trk, h_arr, budget_ms,
                pooled_arr_from_t0=h_arr0, pooled_arr_all_inputs=h_all,
            )
            res["ho3d_v3"]["gpu_after"] = gpu_telemetry()
            hs = res["ho3d_v3"]["summary"]
            print(f">>> HO3D-v3 ({len(ho3d_seqs)}): ADD={hs['mean_add_auc']:.2f}% | ADD-S={hs['mean_adds_auc']:.2f}% | Pooled E2E={hs['pooled_e2e']['mean_ms']:.2f}ms (P95={hs['pooled_e2e']['p95_ms']:.1f}ms, ArrP95={hs['pooled_arrival_to_pose']['p95_ms']:.1f}ms, AllP95={hs['pooled_arrival_to_pose_all_inputs']['p95_ms']:.1f}ms)", flush=True)
            json.dump(res, open(out_json, "w"), indent=2)

        # 2. YCBInEOAT
        eoat_seqs = sorted([d for d in os.listdir(ROOT_EOAT) if os.path.isdir(f"{ROOT_EOAT}/{d}/annotated_poses")])
        if only_set is not None:
            eoat_seqs = [s for s in eoat_seqs if s in only_set]
        if eoat_seqs:
            print(f"\n================ [2/3] YCBInEOAT ({len(eoat_seqs)} seqs, {BayesSurfelPGOTracker.VERSION}, s={args.sam_stride} @ {args.camera_hz:.0f}Hz) ================", flush=True)
            e_e2e, e_trk, e_arr, e_arr0, e_all = [], [], [], [], []
            e5_e2e, e5_trk, e5_arr, e5_arr0, e5_all = [], [], [], [], []
            for sn in eoat_seqs:
                r, em, tm, am, am0, aall = eval_ycbineoat_seq_fair(
                    sn, eng, xf, rm, sam, cfg, sam_stride=args.sam_stride, camera_hz=args.camera_hz, save_dir=pose_dir, async_sam=async_sam, fg_stream=fg_stream
                )
                gc.collect()
                res["ycbineoat"]["per_seq"][sn] = r
                e_e2e.extend(em); e_trk.extend(tm); e_arr.extend(am); e_arr0.extend(am0); e_all.extend(aall)
                if sn in STD5_SEQS:
                    e5_e2e.extend(em); e5_trk.extend(tm); e5_arr.extend(am); e5_arr0.extend(am0); e5_all.extend(aall)
                print(
                    f"  [EOAT {sn:28s}] ADD={r['add_auc']:5.2f}% (raw={r['add_auc_raw_mesh']:5.2f}%) ADD-S={r['adds_auc']:5.2f}% rot={r['med_rot_deg']:4.1f}d trn={r['med_trans_mm']:4.1f}mm | "
                    f"E2E={r['e2e']['mean_ms']:4.1f}ms (P95={r['e2e']['p95_ms']:4.1f}ms, ArrP95={r['arrival_to_pose']['p95_ms']:4.1f}ms, AllP95={r['arrival_to_pose_all_inputs']['p95_ms']:4.1f}ms) | kfs={r['kfs']:2d} born={r['surfels_born']}",
                    flush=True,
                )
            all9 = list(res["ycbineoat"]["per_seq"].values())
            std5 = [v for v in all9 if v["is_std5"]]
            res["ycbineoat"]["summary_all9"] = _agg_bench(
                all9, e_e2e, e_trk, e_arr, budget_ms, is_eoat=True,
                pooled_arr_from_t0=e_arr0, pooled_arr_all_inputs=e_all,
            )
            if std5:
                res["ycbineoat"]["summary_std5"] = _agg_bench(
                    std5, e5_e2e, e5_trk, e5_arr, budget_ms, is_eoat=True,
                    pooled_arr_from_t0=e5_arr0, pooled_arr_all_inputs=e5_all,
                )
            res["ycbineoat"]["gpu_after"] = gpu_telemetry()
            e9 = res["ycbineoat"]["summary_all9"]
            print(f">>> YCBInEOAT ({len(eoat_seqs)}): ADD={e9['mean_add_auc']:.2f}% (raw={e9['mean_add_auc_raw_mesh']:.2f}%) | ADD-S={e9['mean_adds_auc']:.2f}% | Pooled E2E={e9['pooled_e2e']['mean_ms']:.2f}ms (P95={e9['pooled_e2e']['p95_ms']:.1f}ms, ArrP95={e9['pooled_arrival_to_pose']['p95_ms']:.1f}ms, AllP95={e9['pooled_arrival_to_pose_all_inputs']['p95_ms']:.1f}ms)", flush=True)
            json.dump(res, open(out_json, "w"), indent=2)

        # 3. YCBMultiTrack-Real
        ymt_seqs = sorted([d for d in os.listdir(ROOT_YMT) if os.path.isdir(f"{ROOT_YMT}/{d}/rgb")])
        if only_set is not None:
            ymt_seqs = [s for s in ymt_seqs if s in only_set]
        if ymt_seqs:
            print(f"\n================ [3/3] YCBMultiTrack-Real ({len(ymt_seqs)} seqs, {BayesSurfelPGOTracker.VERSION}, s={args.sam_stride} @ {args.camera_hz:.0f}Hz) ================", flush=True)
            y_e2e, y_trk, y_arr, y_arr0, y_all = [], [], [], [], []
            for sn in ymt_seqs:
                r, em, tm, am, am0, aall = eval_ymt_seq_fair(
                    sn, eng, xf, rm, sam, cfg, sam_stride=args.sam_stride, camera_hz=args.camera_hz, save_dir=pose_dir, async_sam=async_sam, fg_stream=fg_stream
                )
                gc.collect()
                res["ycbmultitrack_real"]["per_seq"][sn] = r
                y_e2e.extend(em); y_trk.extend(tm); y_arr.extend(am); y_arr0.extend(am0); y_all.extend(aall)
                obj_str = " | ".join(f"{o[:10]}={v['add_auc']:.1f}" for o, v in r["objects"].items())
                print(
                    f"  [YMT  {sn:52s}] K={r['K_obj']} ADD={r['seq_add_auc']:5.2f}% ADD-S={r['seq_adds_auc']:5.2f}% ({obj_str}) | "
                    f"E2E={r['e2e']['mean_ms']:4.1f}ms (P95={r['e2e']['p95_ms']:4.1f}ms, ArrP95={r['arrival_to_pose']['p95_ms']:4.1f}ms, AllP95={r['arrival_to_pose_all_inputs']['p95_ms']:4.1f}ms, >33ms={r['arrival_to_pose']['over_budget_pct']:4.1f}%, xfSkip={r['worker']['xfeat_lock_skips']})",
                    flush=True,
                )
            res["ycbmultitrack_real"]["summary"] = _agg_bench(
                list(res["ycbmultitrack_real"]["per_seq"].values()), y_e2e, y_trk, y_arr, budget_ms, is_ymt=True,
                pooled_arr_from_t0=y_arr0, pooled_arr_all_inputs=y_all,
            )
            res["ycbmultitrack_real"]["gpu_after"] = gpu_telemetry()
            ys = res["ycbmultitrack_real"]["summary"]
            print(f">>> YCBMultiTrack ({len(ymt_seqs)}): Obj-Mean={ys['obj_mean_add_auc']:.2f}%/{ys['obj_mean_adds_auc']:.2f}% | Seq-Mean={ys['seq_mean_add_auc']:.2f}%/{ys['seq_mean_adds_auc']:.2f}% | Pooled E2E={ys['pooled_e2e']['mean_ms']:.2f}ms (P95={ys['pooled_e2e']['p95_ms']:.1f}ms, ArrP95={ys['pooled_arrival_to_pose']['p95_ms']:.1f}ms, AllP95={ys['pooled_arrival_to_pose_all_inputs']['p95_ms']:.1f}ms)", flush=True)
    finally:
        if async_sam is not None:
            async_sam.close()

    res["gpu_end"] = gpu_telemetry()
    json.dump(res, open(out_json, "w"), indent=2)
    print(f"\nSaved {BayesSurfelPGOTracker.VERSION} results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
