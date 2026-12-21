"""BayesSurfel-PGO v13.0 — Clean-Room Single-Commit Frozen All-33 Real Benchmark.

Upgrades over v12.2 (closing Astra Ultra P0-7 & P1 harness findings):
  1. True Foreground-Only Timing Boundary (ZERO device-wide torch.cuda.synchronize()!):
       - Synchronizes ONLY torch.cuda.current_stream() when CPU-consumable poses are ready.
       - Paired main-stream CUDA events measure SAM2 vs Tracker GPU stages with ZERO mid-frame stalls.
       - Records scheduled arrival (t_sched), actual start (t_start), and CPU-consumable pose (t_done):
         reports service_ms (e2e), arrival_to_pose_ms, queue_delay_ms, slipped_periods, entry_ms separately!
  2. Multi-Object Entry Isolation on YCBMultiTrack:
       - Passes entrant_masks to SAM2 track_objects and skip_obj_ids=newly_inited to trk.step.
  3. Non-Destructive Run Preservation:
       - Refuses to overwrite an existing frozen directory unless --allow-overwrite is passed.
       - Saves trajectories, optional per-job decision traces (--trace), and 11-file SHA-256 manifest.
  4. Strict Worker Teardown:
       - Always calls trk.close() inside try/finally (blocks up to 30s or raises before reusing shared models).
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
import torch

from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
from bayessurfel.roma_pgo import FastRoMaMatcher
from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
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
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_code_hashes() -> Dict[str, str]:
    files = [
        os.path.join(_REPO_ROOT, "bayessurfel/cuda_kernels.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/real_cuda_map.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/real_tracker.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/pgo_tracker.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/roma_pgo.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/xfeat_anchor.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/sam2_online.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/ho3d_eval.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/ycbineoat_eval.py"),
        os.path.join(_REPO_ROOT, "bayessurfel/ycbmultitrack_eval.py"),
        os.path.abspath(__file__),
    ]
    out = {}
    for p in files:
        if os.path.isfile(p):
            out[os.path.basename(p)] = _sha256_file(p)
    return out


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
        return {"n": 0, "mean_ms": None, "med_ms": None, "p95_ms": None, "p99_ms": None, "service_rate_hz": None, "over_budget_pct": None}
    mean_v = float(a.mean())
    return {
        "n": int(a.size),
        "mean_ms": round(mean_v, 2),
        "med_ms": round(float(np.median(a)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "p99_ms": round(float(np.percentile(a, 99)), 2),
        "service_rate_hz": round(1000.0 / max(mean_v, 1e-3), 1),
        "over_budget_pct": round(float((a > budget_ms).mean() * 100.0), 2),
    }


def _worker_stats(trk: BayesSurfelPGOTracker) -> dict:
    pgo_ms = list(trk.worker_pgo_ms_hist)
    rel_ms = list(trk.worker_reloc_ms_hist)
    lags_h = list(trk.actual_lag_hist)
    lags_a = list(trk.actual_lag_applied_hist)
    return {
        "pgo_n": len(pgo_ms),
        "worker_pgo_mean_ms": round(float(np.mean(pgo_ms)), 1) if pgo_ms else None,
        "worker_pgo_p95_ms": round(float(np.percentile(pgo_ms, 95)), 1) if pgo_ms else None,
        "reloc_n": len(rel_ms),
        "worker_reloc_mean_ms": round(float(np.mean(rel_ms)), 1) if rel_ms else None,
        "worker_reloc_p95_ms": round(float(np.percentile(rel_ms, 95)), 1) if rel_ms else None,
        "lag_harvested_n": len(lags_h),
        "actual_lag_harvested_mean_f": round(float(np.mean(lags_h)), 2) if lags_h else None,
        "lag_applied_n": len(lags_a),
        "actual_lag_applied_mean_f": round(float(np.mean(lags_a)), 2) if lags_a else None,
        "jobs_submitted": int(sum(trk.async_jobs_submitted)),
        "jobs_applied": int(sum(trk.async_jobs_applied)),
        "jobs_superseded": int(sum(trk.jobs_superseded)),
        "reloc_overwritten": int(sum(trk.reloc_overwritten)),
        "pgo_skipped_busy": int(sum(trk.pgo_skipped_busy)),
    }


class _CameraPacer:
    """Honest fixed-rate camera arrival pacer separating service time, queue delay, and slipped periods."""
    def __init__(self, camera_hz: float):
        self.period_s = 1.0 / camera_hz if camera_hz > 0 else 0.0
        self.t_sched = time.perf_counter() + self.period_s
        self.slipped_periods = 0

    def wait_for_frame(self) -> Tuple[float, float, float]:
        if self.period_s <= 0.0:
            now = time.perf_counter()
            return now, now, 0.0
        now = time.perf_counter()
        if now < self.t_sched:
            time.sleep(self.t_sched - now)
            t_start = time.perf_counter()
            return self.t_sched, t_start, max(0.0, (t_start - self.t_sched) * 1000.0)
        # Previous frame overran budget: measure honest queue delay; if > 1 period late, count slipped periods!
        q_ms = (now - self.t_sched) * 1000.0
        t_sched_cur = self.t_sched
        return t_sched_cur, now, q_ms

    def advance(self, t_done: float) -> None:
        if self.period_s <= 0.0:
            return
        self.t_sched += self.period_s
        if t_done > self.t_sched + self.period_s:
            slip = int((t_done - self.t_sched) // self.period_s)
            self.slipped_periods += slip
            self.t_sched += slip * self.period_s


def eval_ho3d_seq(
    sn: str, eng, xf, rm, sam: OnlineMultiObjSAM2Tracker, cfg: BayesSurfelPGOConfig,
    sam_stride: int = 3, camera_hz: float = 30.0, save_dir: Optional[str] = None,
) -> Tuple[dict, List[float], List[float], List[float]]:
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgbs = [seq.get_rgb(f) for f in range(t0, seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(t0, seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, t0)

    main_stream = torch.cuda.current_stream()
    main_stream.synchronize()
    t_init0 = time.perf_counter()
    sam.reset(1)
    m0 = sam.init_object_from_bbox(0, rgbs[0], bb0, frame_id=0)
    trk = BayesSurfelPGOTracker(seq.K, 480, 640, 1, cfg=cfg, cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)
    try:
        Tp0 = trk.initialize_object(0, rgbs[0], deps[0], m0)
        main_stream.synchronize()
        init_ms = (time.perf_counter() - t_init0) * 1000.0
        Toff = np.linalg.inv(Tp0) @ seq.gt_poses[t0]

        preds = [Tp0 @ Toff]
        masks_log = [m0] if (save_dir and sn == "AP12") else None
        e2e_ms, trk_ms, arr_ms, sam_gpu_ms, q_ms_list = [], [], [], [], []
        inl_masked, inl_bridged = [], []
        budget_ms = 1000.0 / camera_hz if camera_hz > 0 else 33.33
        pacer = _CameraPacer(camera_hz)
        ev_s0, ev_s1, ev_t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        for ri in range(1, len(rgbs)):
            t_sched, t_start, q_ms = pacer.wait_for_frame()
            ev_s0.record(main_stream)
            if (ri % sam_stride) == 0:
                mk = sam.track_objects(rgbs[ri], frame_id=ri, depth_m=deps[ri])[0]
            else:
                mk = None
            ev_s1.record(main_stream)
            poses, info = trk.step(rgbs[ri], deps[ri], [mk])
            ev_t1.record(main_stream)
            ev_t1.synchronize()  # Synchronize ONLY main foreground stream (ZERO device-wide worker stall!)
            t_done = time.perf_counter()

            e2e_ms.append((t_done - t_start) * 1000.0)
            arr_ms.append((t_done - t_sched) * 1000.0)
            q_ms_list.append(q_ms)
            trk_ms.append(info["ms"])
            sam_gpu_ms.append(float(ev_s0.elapsed_time(ev_s1)) if mk is not None else 0.0)
            if info.get("channel_stats", {}).get("has_frame_mask", False):
                inl_masked.append(float(info["inliers"][0]))
            else:
                inl_bridged.append(float(info["inliers"][0]))
            preds.append(poses[0] @ Toff)
            if masks_log is not None:
                masks_log.append(mk if mk is not None else masks_log[-1])
            pacer.advance(t_done)

        wstats = _worker_stats(trk)
        kfs_n = len(trk.keyframes[0])
        relocs_n = int(trk.reloc_count[0])
        unflips_n = int(trk.unflip_hits[0])
        surf_born = int(trk.inner.total_surfels_born[0])
        trace_copy = list(trk.decision_trace) if cfg.record_trace else None
    finally:
        trk.close()

    valid_idx = [ri for ri in range(len(rgbs)) if seq.valid_gt[t0 + ri]]
    pv = [preds[ri] for ri in valid_idx]
    gv = [seq.gt_poses[t0 + ri] for ri in valid_idx]
    add, adds, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, f"ho3d_v13_{sn}.npy"), np.asarray(preds, dtype=np.float32))
        if masks_log is not None:
            packed = np.stack([np.packbits((m > 0).astype(np.uint8).ravel()) for m in masks_log], axis=0)
            np.savez_compressed(os.path.join(save_dir, f"ho3d_v13_{sn}_masks.npz"), masks_packed=packed, H=480, W=640)
        if trace_copy is not None:
            json.dump(trace_copy, open(os.path.join(save_dir, f"ho3d_v13_{sn}_trace.json"), "w"), indent=2)

    out = {
        "sequence": sn, "object": seq.obj_name,
        "num_frames": len(rgbs), "n_eval_frames": len(valid_idx),
        "init_protocol": "zero_cad_mesh_gt3d_bbox_projected_frame0_prompt_causal_sam2",
        "init_ms": round(init_ms, 1),
        "sam2_stride": sam_stride, "camera_hz": camera_hz,
        "add_auc": round(compute_bop_auc(add, 0.1), 2),
        "adds_auc": round(compute_bop_auc(adds, 0.1), 2),
        "med_rot_deg": round(float(np.median(rot)), 2),
        "med_trans_mm": round(float(np.median(trn)), 2),
        "kfs": kfs_n, "relocs": relocs_n, "unflips": unflips_n, "surfels_born": surf_born,
        "masked_inl_mean": round(float(np.mean(inl_masked)), 1) if inl_masked else None,
        "bridged_inl_mean": round(float(np.mean(inl_bridged)), 1) if inl_bridged else None,
        "e2e": _stats_ms(e2e_ms, budget_ms),
        "arrival_to_pose": _stats_ms(arr_ms, budget_ms),
        "queue_delay_mean_ms": round(float(np.mean(q_ms_list)), 2) if q_ms_list else 0.0,
        "slipped_periods": int(pacer.slipped_periods),
        "sam_gpu_active_mean_ms": round(float(np.mean([x for x in sam_gpu_ms if x > 0])), 2) if any(x > 0 for x in sam_gpu_ms) else 0.0,
        "trk": _stats_ms(trk_ms, budget_ms),
        "worker": wstats,
    }
    return out, e2e_ms, trk_ms, arr_ms


def eval_ycbineoat_seq_fair(
    sn: str, eng, xf, rm, sam: OnlineMultiObjSAM2Tracker, cfg: BayesSurfelPGOConfig,
    sam_stride: int = 3, camera_hz: float = 30.0, save_dir: Optional[str] = None,
) -> Tuple[dict, List[float], List[float], List[float]]:
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(i) for i in range(seq.num_frames)]
    deps = [seq.get_depth(i) for i in range(seq.num_frames)]
    m0_ds = seq.get_mask(0)
    assert m0_ds is not None

    main_stream = torch.cuda.current_stream()
    main_stream.synchronize()
    t_init0 = time.perf_counter()
    sam.reset(1)
    m0 = sam.init_object_from_mask(0, rgbs[0], m0_ds, frame_id=0)
    trk = BayesSurfelPGOTracker(seq.K, 480, 640, 1, cfg=cfg, cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)
    try:
        Tp0 = trk.initialize_object(0, rgbs[0], deps[0], m0)
        main_stream.synchronize()
        init_ms = (time.perf_counter() - t_init0) * 1000.0
        Toff = np.linalg.inv(Tp0) @ seq.gt_poses[0]

        preds = [Tp0 @ Toff]
        e2e_ms, trk_ms, arr_ms, sam_gpu_ms, q_ms_list = [], [], [], [], []
        inl_masked, inl_bridged = [], []
        budget_ms = 1000.0 / camera_hz if camera_hz > 0 else 33.33
        pacer = _CameraPacer(camera_hz)
        ev_s0, ev_s1, ev_t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        for i in range(1, seq.num_frames):
            t_sched, t_start, q_ms = pacer.wait_for_frame()
            ev_s0.record(main_stream)
            mk = sam.track_objects(rgbs[i], frame_id=i, depth_m=deps[i])[0] if (i % sam_stride == 0) else None
            ev_s1.record(main_stream)
            poses, info = trk.step(rgbs[i], deps[i], [mk])
            ev_t1.record(main_stream)
            ev_t1.synchronize()
            t_done = time.perf_counter()

            e2e_ms.append((t_done - t_start) * 1000.0)
            arr_ms.append((t_done - t_sched) * 1000.0)
            q_ms_list.append(q_ms)
            trk_ms.append(info["ms"])
            sam_gpu_ms.append(float(ev_s0.elapsed_time(ev_s1)) if mk is not None else 0.0)
            if info.get("channel_stats", {}).get("has_frame_mask", False):
                inl_masked.append(float(info["inliers"][0]))
            else:
                inl_bridged.append(float(info["inliers"][0]))
            preds.append(poses[0] @ Toff)
            pacer.advance(t_done)

        wstats = _worker_stats(trk)
        kfs_n = len(trk.keyframes[0])
        relocs_n = int(trk.reloc_count[0])
        unflips_n = int(trk.unflip_hits[0])
        surf_born = int(trk.inner.total_surfels_born[0])
        trace_copy = list(trk.decision_trace) if cfg.record_trace else None
    finally:
        trk.close()

    eval_idx = [i for i in range(seq.num_frames) if seq.gt_poses[i] is not None]
    pv = [preds[i] for i in eval_idx]
    gv = [seq.gt_poses[i] for i in eval_idx]
    add_raw, adds_raw, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts)
    pts_ctr, is_shifted, bmid_mm = deterministic_centered_model_pts(seq)
    add_ctr, adds_ctr, _, _ = compute_add_adds_batch(pv, gv, pts_ctr)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, f"eoat_v13_{sn}.npy"), np.asarray(preds, dtype=np.float32))
        if trace_copy is not None:
            json.dump(trace_copy, open(os.path.join(save_dir, f"eoat_v13_{sn}_trace.json"), "w"), indent=2)

    out = {
        "sequence": sn, "object": seq.obj_name, "is_std5": sn in STD5_SEQS,
        "num_frames": seq.num_frames, "n_eval_frames": len(eval_idx),
        "init_protocol": "frame0_dataset_mask_only_causal_sam2",
        "init_ms": round(init_ms, 1),
        "sam2_stride": sam_stride, "camera_hz": camera_hz,
        "add_auc": round(compute_bop_auc(add_ctr, 0.1), 2),
        "adds_auc": round(compute_bop_auc(adds_ctr, 0.1), 2),
        "add_auc_raw_mesh": round(compute_bop_auc(add_raw, 0.1), 2),
        "adds_auc_raw_mesh": round(compute_bop_auc(adds_raw, 0.1), 2),
        "mesh_centered": is_shifted, "mesh_bmid_mm": bmid_mm,
        "med_rot_deg": round(float(np.median(rot)), 2),
        "med_trans_mm": round(float(np.median(trn)), 2),
        "kfs": kfs_n, "relocs": relocs_n, "unflips": unflips_n, "surfels_born": surf_born,
        "masked_inl_mean": round(float(np.mean(inl_masked)), 1) if inl_masked else None,
        "bridged_inl_mean": round(float(np.mean(inl_bridged)), 1) if inl_bridged else None,
        "e2e": _stats_ms(e2e_ms, budget_ms),
        "arrival_to_pose": _stats_ms(arr_ms, budget_ms),
        "queue_delay_mean_ms": round(float(np.mean(q_ms_list)), 2) if q_ms_list else 0.0,
        "slipped_periods": int(pacer.slipped_periods),
        "sam_gpu_active_mean_ms": round(float(np.mean([x for x in sam_gpu_ms if x > 0])), 2) if any(x > 0 for x in sam_gpu_ms) else 0.0,
        "trk": _stats_ms(trk_ms, budget_ms),
        "worker": wstats,
    }
    return out, e2e_ms, trk_ms, arr_ms


def eval_ymt_seq_fair(
    sn: str, eng, xf, rm, sam: OnlineMultiObjSAM2Tracker, cfg: BayesSurfelPGOConfig,
    sam_stride: int = 3, camera_hz: float = 30.0, save_dir: Optional[str] = None,
) -> Tuple[dict, List[float], List[float], List[float]]:
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    K_obj = len(seq.objects)
    rgbs = [seq.get_rgb(i) for i in range(seq.num_frames)]
    deps = [seq.get_depth(i) for i in range(seq.num_frames)]

    main_stream = torch.cuda.current_stream()
    sam.reset(K_obj)
    trk = BayesSurfelPGOTracker(seq.K, 480, 640, K_obj, cfg=cfg, cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)
    try:
        inited = [False] * K_obj
        Toffs: List[Optional[np.ndarray]] = [None] * K_obj
        preds_eval: List[List[np.ndarray]] = [[] for _ in range(K_obj)]
        gts_eval: List[List[np.ndarray]] = [[] for _ in range(K_obj)]
        all_poses = [np.repeat(np.eye(4, dtype=np.float32)[None], seq.num_frames, axis=0) for _ in range(K_obj)]

        e2e_ms, trk_ms, arr_ms, sam_gpu_ms, q_ms_list, init_ms_list = [], [], [], [], [], []
        budget_ms = 1000.0 / camera_hz if camera_hz > 0 else 33.33
        pacer = _CameraPacer(camera_hz)
        ev_s0, ev_s1, ev_t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        for fi in range(seq.num_frames):
            rgb, dep = rgbs[fi], deps[fi]
            newly_inited = []
            entrant_masks: Dict[int, np.ndarray] = {}
            for m, o in enumerate(seq.objects):
                if (not inited[m]) and seq.observable[o][fi]:
                    m_t0 = seq.get_mask(fi, o)
                    if m_t0 is not None and int(cv2.countNonZero(m_t0)) >= 400:
                        main_stream.synchronize()
                        ti0 = time.perf_counter()
                        m_sam0 = sam.init_object_from_mask(m, rgb, m_t0, frame_id=fi)
                        Tp0 = trk.initialize_object(m, rgb, dep, m_sam0)
                        main_stream.synchronize()
                        init_ms_list.append((time.perf_counter() - ti0) * 1000.0)
                        Tg0 = seq.get_gt_pose(fi, o)
                        Toffs[m] = np.linalg.inv(Tp0) @ Tg0
                        inited[m] = True
                        newly_inited.append(m)
                        entrant_masks[m] = m_sam0
                        T_init = Tp0 @ Toffs[m]
                        all_poses[m][fi] = T_init
                        preds_eval[m].append(T_init)
                        gts_eval[m].append(Tg0)

            active_existing = [m for m in range(K_obj) if inited[m] and (m not in newly_inited)]
            if not active_existing:
                pacer = _CameraPacer(camera_hz)
                continue

            t_sched, t_start, q_ms = pacer.wait_for_frame()
            ev_s0.record(main_stream)
            ran_sam = ((fi % sam_stride) == 0)
            if ran_sam:
                sam_out = sam.track_objects(
                    rgb, obj_ids=active_existing, frame_id=fi, depth_m=dep,
                    entrant_masks=entrant_masks if entrant_masks else None,
                )
                masks_step = [sam_out[m] if m in active_existing else None for m in range(K_obj)]
            else:
                masks_step = [None] * K_obj
            ev_s1.record(main_stream)

            poses, info = trk.step(
                rgb, dep, masks_step,
                skip_obj_ids=newly_inited if newly_inited else None,
            )
            ev_t1.record(main_stream)
            ev_t1.synchronize()
            t_done = time.perf_counter()

            e2e_ms.append((t_done - t_start) * 1000.0)
            arr_ms.append((t_done - t_sched) * 1000.0)
            q_ms_list.append(q_ms)
            trk_ms.append(info["ms"])
            sam_gpu_ms.append(float(ev_s0.elapsed_time(ev_s1)) if ran_sam else 0.0)

            for m in active_existing:
                o = seq.objects[m]
                Tp = poses[m] @ Toffs[m]
                all_poses[m][fi] = Tp
                if seq.observable[o][fi]:
                    preds_eval[m].append(Tp)
                    gts_eval[m].append(seq.get_gt_pose(fi, o))
            pacer.advance(t_done)

        wstats = _worker_stats(trk)
        obj_res = {}
        for m, o in enumerate(seq.objects):
            add, adds, rot, trn = compute_add_adds_batch(preds_eval[m], gts_eval[m], seq.model_pts[o])
            obj_res[o] = {
                "n_eval": len(preds_eval[m]),
                "add_auc": round(compute_bop_auc(add, 0.1), 2),
                "adds_auc": round(compute_bop_auc(adds, 0.1), 2),
                "med_rot_deg": round(float(np.median(rot)), 2),
                "med_trans_mm": round(float(np.median(trn)), 2),
                "kfs": int(len(trk.keyframes[m])),
                "relocs": int(trk.reloc_count[m]),
                "unflips": int(trk.unflip_hits[m]),
                "surfels_born": int(trk.inner.total_surfels_born[m]),
            }
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                np.save(os.path.join(save_dir, f"ymt_v13_{sn}__{o}.npy"), all_poses[m])
        if save_dir and cfg.record_trace:
            json.dump(list(trk.decision_trace), open(os.path.join(save_dir, f"ymt_v13_{sn}_trace.json"), "w"), indent=2)
    finally:
        trk.close()

    out = {
        "sequence": sn, "K_obj": K_obj, "objects_list": list(seq.objects),
        "num_frames": seq.num_frames,
        "n_visible_obj_frames": int(sum(v["n_eval"] for v in obj_res.values())),
        "init_protocol": "prompted_first_entry_dataset_mask_only_multiobj_causal_sam2",
        "init_ms_mean": round(float(np.mean(init_ms_list)), 1) if init_ms_list else None,
        "entry_frames": len(init_ms_list),
        "sam2_stride": sam_stride, "camera_hz": camera_hz,
        "seq_add_auc": round(float(np.mean([v["add_auc"] for v in obj_res.values()])), 2),
        "seq_adds_auc": round(float(np.mean([v["adds_auc"] for v in obj_res.values()])), 2),
        "e2e": _stats_ms(e2e_ms, budget_ms),
        "arrival_to_pose": _stats_ms(arr_ms, budget_ms),
        "queue_delay_mean_ms": round(float(np.mean(q_ms_list)), 2) if q_ms_list else 0.0,
        "slipped_periods": int(pacer.slipped_periods),
        "sam_gpu_active_mean_ms": round(float(np.mean([x for x in sam_gpu_ms if x > 0])), 2) if any(x > 0 for x in sam_gpu_ms) else 0.0,
        "trk": _stats_ms(trk_ms, budget_ms),
        "worker": wstats,
        "objects": obj_res,
    }
    return out, e2e_ms, trk_ms, arr_ms


def _safe_mean(vals: List[Optional[float]]) -> Optional[float]:
    clean = [float(x) for x in vals if x is not None]
    return round(float(np.mean(clean)), 2) if clean else None


def _agg_bench(
    vals: List[dict], pooled_e2e: List[float], pooled_trk: List[float], pooled_arr: List[float],
    budget_ms: float, is_ymt: bool = False, is_eoat: bool = False,
) -> dict:
    if not vals:
        return {}
    out = {
        "n_seqs": len(vals),
        "total_input_frames": int(sum(v["num_frames"] for v in vals)),
        "pooled_e2e": _stats_ms(pooled_e2e, budget_ms),
        "pooled_arrival_to_pose": _stats_ms(pooled_arr, budget_ms),
        "pooled_trk": _stats_ms(pooled_trk, budget_ms),
        "total_slipped_periods": int(sum(v.get("slipped_periods", 0) for v in vals)),
        "seq_avg_e2e_mean_ms": _safe_mean([v["e2e"]["mean_ms"] for v in vals]),
        "seq_avg_e2e_p95_ms": _safe_mean([v["e2e"]["p95_ms"] for v in vals]),
        "seq_avg_over_budget_pct": _safe_mean([v["e2e"]["over_budget_pct"] for v in vals]),
        "worker_pgo_mean_ms": _safe_mean([v["worker"]["worker_pgo_mean_ms"] for v in vals]),
        "worker_pgo_p95_ms": _safe_mean([v["worker"]["worker_pgo_p95_ms"] for v in vals]),
        "worker_reloc_mean_ms": _safe_mean([v["worker"]["worker_reloc_mean_ms"] for v in vals]),
        "actual_lag_harvested_mean_f": _safe_mean([v["worker"]["actual_lag_harvested_mean_f"] for v in vals]),
        "actual_lag_applied_mean_f": _safe_mean([v["worker"]["actual_lag_applied_mean_f"] for v in vals]),
        "total_jobs_superseded": int(sum(v["worker"]["jobs_superseded"] for v in vals)),
        "total_reloc_overwritten": int(sum(v["worker"]["reloc_overwritten"] for v in vals)),
        "total_pgo_skipped_busy": int(sum(v["worker"]["pgo_skipped_busy"] for v in vals)),
    }
    if is_ymt:
        all_objs = [ov for v in vals for ov in v["objects"].values()]
        uniq_objs = sorted({o for v in vals for o in v["objects"].keys()})
        out["n_obj_seq_instances"] = len(all_objs)
        out["n_unique_objects"] = len(uniq_objs)
        out["total_visible_obj_frames"] = int(sum(v["n_visible_obj_frames"] for v in vals))
        out["obj_mean_add_auc"] = round(float(np.mean([x["add_auc"] for x in all_objs])), 2)
        out["obj_mean_adds_auc"] = round(float(np.mean([x["adds_auc"] for x in all_objs])), 2)
        out["seq_mean_add_auc"] = round(float(np.mean([v["seq_add_auc"] for v in vals])), 2)
        out["seq_mean_adds_auc"] = round(float(np.mean([v["seq_adds_auc"] for v in vals])), 2)
    else:
        out["total_eval_frames"] = int(sum(v["n_eval_frames"] for v in vals))
        out["mean_add_auc"] = round(float(np.mean([v["add_auc"] for v in vals])), 2)
        out["mean_adds_auc"] = round(float(np.mean([v["adds_auc"] for v in vals])), 2)
        out["mean_rot_deg"] = round(float(np.mean([v["med_rot_deg"] for v in vals])), 2)
        out["mean_trans_mm"] = round(float(np.mean([v["med_trans_mm"] for v in vals])), 2)
        out["init_ms_mean"] = _safe_mean([v["init_ms"] for v in vals])
        if is_eoat:
            out["mean_add_auc_raw_mesh"] = round(float(np.mean([v["add_auc_raw_mesh"] for v in vals])), 2)
            out["mean_adds_auc_raw_mesh"] = round(float(np.mean([v["adds_auc_raw_mesh"] for v in vals])), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam-stride", type=int, default=3)
    ap.add_argument("--camera-hz", type=float, default=30.0)
    ap.add_argument("--out-dir", default=os.path.join(_REPO_ROOT, "results/v13_frozen"))
    ap.add_argument("--only", default="", help="Optional comma-separated subset of sequence names")
    ap.add_argument("--trace", action="store_true", help="Record per-job decision traces")
    ap.add_argument("--allow-overwrite", action="store_true", help="Allow writing into an existing scratch dir")
    args = ap.parse_args()

    if os.path.exists(args.out_dir) and (not args.allow_overwrite):
        raise SystemExit(f"Refusing to overwrite existing frozen directory {args.out_dir}! Pass a fresh --out-dir.")
    os.makedirs(args.out_dir, exist_ok=True)
    pose_dir = os.path.join(args.out_dir, "poses")
    out_json = os.path.join(args.out_dir, "v13_all33_fair_wallclock.json")
    only_set: Optional[Set[str]] = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else None

    eng = FusedBayesSurfelCUDA()
    xf = GPUXFeatAnchor.get()
    rm = FastRoMaMatcher.get(res=336)
    sam = OnlineMultiObjSAM2Tracker(K_obj=3)
    cfg = BayesSurfelPGOConfig(
        async_pgo=True, realtime_wallclock=True, enable_lag_comp=True, enable_unflip=True,
        record_trace=bool(args.trace),
    )
    budget_ms = 1000.0 / args.camera_hz

    res = {
        "version": f"{BayesSurfelPGOTracker.VERSION} (Clean-Room Single-Hash Frozen, {args.camera_hz:.0f}Hz Wall-Clock, Fair Causal SAM2.1-Tiny s={args.sam_stride})",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": collect_code_hashes(),
        "gpu_start": gpu_telemetry(),
        "protocol": {
            "camera_hz": args.camera_hz,
            "sam2_stride": args.sam_stride,
            "auc_threshold_m": 0.10,
            "gt_masks_after_init": False,
            "ho3d_cad_mesh_input": False,
            "ho3d_frame0_prompt_source": "gt_objCorners3D_projected_2d_bbox",
            "hidden_done_wait": False,
            "foreground_only_stream_sync": True,
            "clean_room_distinct_dir": args.out_dir,
            "subset_only": sorted(only_set) if only_set else None,
        },
        "ho3d_v3": {"per_seq": {}, "summary": {}},
        "ycbineoat": {"per_seq": {}, "summary_all9": {}, "summary_std5": {}},
        "ycbmultitrack_real": {"per_seq": {}, "summary": {}},
    }

    # 1. HO3D-v3
    ho3d_seqs = sorted([d for d in os.listdir(ROOT_HO3D) if os.path.isdir(f"{ROOT_HO3D}/{d}/rgb")])
    if only_set is not None:
        ho3d_seqs = [s for s in ho3d_seqs if s in only_set]
    if ho3d_seqs:
        print(f"\n================ [1/3] HO3D-v3 ({len(ho3d_seqs)} seqs, v13.0, s={args.sam_stride} @ {args.camera_hz:.0f}Hz) ================", flush=True)
        h_e2e, h_trk, h_arr = [], [], []
        for sn in ho3d_seqs:
            r, em, tm, am = eval_ho3d_seq(sn, eng, xf, rm, sam, cfg, sam_stride=args.sam_stride, camera_hz=args.camera_hz, save_dir=pose_dir)
            res["ho3d_v3"]["per_seq"][sn] = r
            h_e2e.extend(em); h_trk.extend(tm); h_arr.extend(am)
            print(
                f"  [HO3D {sn:6s}] ADD={r['add_auc']:5.2f}% ADD-S={r['adds_auc']:5.2f}% rot={r['med_rot_deg']:5.1f}d trn={r['med_trans_mm']:4.1f}mm | "
                f"E2E={r['e2e']['mean_ms']:4.1f}ms (P95={r['e2e']['p95_ms']:4.1f}ms, ArrP95={r['arrival_to_pose']['p95_ms']:4.1f}ms, >33ms={r['e2e']['over_budget_pct']:4.1f}%) | "
                f"kfs={r['kfs']:2d} rel={r['relocs']} uf={r['unflips']} born={r['surfels_born']} sup={r['worker']['jobs_superseded']}",
                flush=True,
            )
        res["ho3d_v3"]["summary"] = _agg_bench(list(res["ho3d_v3"]["per_seq"].values()), h_e2e, h_trk, h_arr, budget_ms)
        res["ho3d_v3"]["gpu_after"] = gpu_telemetry()
        hs = res["ho3d_v3"]["summary"]
        print(f">>> HO3D-v3 ({len(ho3d_seqs)}): ADD={hs['mean_add_auc']:.2f}% | ADD-S={hs['mean_adds_auc']:.2f}% | Pooled E2E={hs['pooled_e2e']['mean_ms']:.2f}ms (P95={hs['pooled_e2e']['p95_ms']:.1f}ms, ArrP95={hs['pooled_arrival_to_pose']['p95_ms']:.1f}ms)", flush=True)
        json.dump(res, open(out_json, "w"), indent=2)

    # 2. YCBInEOAT
    eoat_seqs = sorted([d for d in os.listdir(ROOT_EOAT) if os.path.isdir(f"{ROOT_EOAT}/{d}/annotated_poses")])
    if only_set is not None:
        eoat_seqs = [s for s in eoat_seqs if s in only_set]
    if eoat_seqs:
        print(f"\n================ [2/3] YCBInEOAT ({len(eoat_seqs)} seqs, v13.0, s={args.sam_stride} @ {args.camera_hz:.0f}Hz) ================", flush=True)
        e_e2e, e_trk, e_arr, e5_e2e, e5_trk, e5_arr = [], [], [], [], [], []
        for sn in eoat_seqs:
            r, em, tm, am = eval_ycbineoat_seq_fair(sn, eng, xf, rm, sam, cfg, sam_stride=args.sam_stride, camera_hz=args.camera_hz, save_dir=pose_dir)
            res["ycbineoat"]["per_seq"][sn] = r
            e_e2e.extend(em); e_trk.extend(tm); e_arr.extend(am)
            if sn in STD5_SEQS:
                e5_e2e.extend(em); e5_trk.extend(tm); e5_arr.extend(am)
            print(
                f"  [EOAT {sn:28s}] ADD={r['add_auc']:5.2f}% (raw={r['add_auc_raw_mesh']:5.2f}%) ADD-S={r['adds_auc']:5.2f}% rot={r['med_rot_deg']:4.1f}d trn={r['med_trans_mm']:4.1f}mm | "
                f"E2E={r['e2e']['mean_ms']:4.1f}ms (P95={r['e2e']['p95_ms']:4.1f}ms, ArrP95={r['arrival_to_pose']['p95_ms']:4.1f}ms) | born={r['surfels_born']}",
                flush=True,
            )
        all9 = list(res["ycbineoat"]["per_seq"].values())
        std5 = [v for v in all9 if v["is_std5"]]
        res["ycbineoat"]["summary_all9"] = _agg_bench(all9, e_e2e, e_trk, e_arr, budget_ms, is_eoat=True)
        if std5:
            res["ycbineoat"]["summary_std5"] = _agg_bench(std5, e5_e2e, e5_trk, e5_arr, budget_ms, is_eoat=True)
        res["ycbineoat"]["gpu_after"] = gpu_telemetry()
        e9 = res["ycbineoat"]["summary_all9"]
        print(f">>> YCBInEOAT ({len(eoat_seqs)}): ADD={e9['mean_add_auc']:.2f}% (raw={e9['mean_add_auc_raw_mesh']:.2f}%) | ADD-S={e9['mean_adds_auc']:.2f}% | Pooled E2E={e9['pooled_e2e']['mean_ms']:.2f}ms (P95={e9['pooled_e2e']['p95_ms']:.1f}ms)", flush=True)
        json.dump(res, open(out_json, "w"), indent=2)

    # 3. YCBMultiTrack-Real
    ymt_seqs = sorted([d for d in os.listdir(ROOT_YMT) if os.path.isdir(f"{ROOT_YMT}/{d}/rgb")])
    if only_set is not None:
        ymt_seqs = [s for s in ymt_seqs if s in only_set]
    if ymt_seqs:
        print(f"\n================ [3/3] YCBMultiTrack-Real ({len(ymt_seqs)} seqs, v13.0, s={args.sam_stride} @ {args.camera_hz:.0f}Hz) ================", flush=True)
        y_e2e, y_trk, y_arr = [], [], []
        for sn in ymt_seqs:
            r, em, tm, am = eval_ymt_seq_fair(sn, eng, xf, rm, sam, cfg, sam_stride=args.sam_stride, camera_hz=args.camera_hz, save_dir=pose_dir)
            res["ycbmultitrack_real"]["per_seq"][sn] = r
            y_e2e.extend(em); y_trk.extend(tm); y_arr.extend(am)
            obj_str = " | ".join(f"{o[:10]}={v['add_auc']:.1f}" for o, v in r["objects"].items())
            print(
                f"  [YMT  {sn:52s}] K={r['K_obj']} ADD={r['seq_add_auc']:5.2f}% ADD-S={r['seq_adds_auc']:5.2f}% ({obj_str}) | "
                f"E2E={r['e2e']['mean_ms']:4.1f}ms (P95={r['e2e']['p95_ms']:4.1f}ms, TrkP95={r['trk']['p95_ms']:4.1f}ms, SamAct={r['sam_gpu_active_mean_ms']:4.1f}ms, >33ms={r['e2e']['over_budget_pct']:4.1f}%)",
                flush=True,
            )
        res["ycbmultitrack_real"]["summary"] = _agg_bench(list(res["ycbmultitrack_real"]["per_seq"].values()), y_e2e, y_trk, y_arr, budget_ms, is_ymt=True)
        res["ycbmultitrack_real"]["gpu_after"] = gpu_telemetry()
        ys = res["ycbmultitrack_real"]["summary"]
        print(f">>> YCBMultiTrack ({len(ymt_seqs)}): Obj-Mean={ys['obj_mean_add_auc']:.2f}%/{ys['obj_mean_adds_auc']:.2f}% | Seq-Mean={ys['seq_mean_add_auc']:.2f}%/{ys['seq_mean_adds_auc']:.2f}% | Pooled E2E={ys['pooled_e2e']['mean_ms']:.2f}ms (P95={ys['pooled_e2e']['p95_ms']:.1f}ms)", flush=True)

    res["gpu_end"] = gpu_telemetry()
    json.dump(res, open(out_json, "w"), indent=2)
    print(f"\nSaved v13.0 results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
