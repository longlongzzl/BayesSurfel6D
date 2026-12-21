"""BayesSurfel-v15 — Clean-Room All-33 Real Benchmark + K=1,3,5,7 Multi-Object Scaling Suite.

Strict Zero-Leakage Protocol (100% identical to v14_11_3_frozen):
  - ZERO GT masks after Frame 0 / entrant t0 on ALL 33 real sequences!
  - HO3D-v3 (13/13): Zero-CAD Frame-0 2D bbox -> FastBatchedSAM2V15 @ 512.
  - YCBInEOAT (9/9): Frame-0 mask -> FastBatchedSAM2V15 @ 512, centered & raw mesh eval.
  - YCBMultiTrack-Real (11/11): First-visible entrant mask -> FastBatchedSAM2V15 joint disjoint init;
    missed observable frames penalized in denominator.
  - Honest 100%-Compute Timing: ALL SAM2 + FastRoMaV15-PGO + XFeat + 5-ch GPU Surfel-EM + GPU PyrLK
    executed synchronously inline (`sync_events=True`) for TRUE TOTAL COMPUTE FPS, PLUS separate
    K=1,3,5,7 scaling in BOTH inline compute mode AND async live-stream mode!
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
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbineoat_eval import YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc
from benchmarks.eval_v14_all33_frozen import (
    ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT,
    deterministic_centered_model_pts, ho3d_frame0_bbox_from_gt3d,
)
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config

HO3D_SEQS = [
    "AP10", "AP11", "AP12", "AP13", "AP14",
    "MPM10", "MPM11", "MPM12", "MPM13", "MPM14",
    "SB11", "SB13", "SM1",
]
EOAT_SEQS = [
    "bleach0", "bleach_hard_00_03_chaitanya", "cracker_box_reorient",
    "cracker_box_yalehand0", "mustard0", "mustard_easy_00_02",
    "sugar_box1", "sugar_box_yalehand0", "tomato_soup_can_yalehand0",
]
EOAT_STD5 = [
    "bleach0", "cracker_box_reorient", "cracker_box_yalehand0",
    "mustard0", "sugar_box1",
]
YMT_SEQS = [
    "005_tomato_soup_can",
    "005_tomato_soup_can_008_pudding_box_easy",
    "005_tomato_soup_can_008_pudding_box_hard",
    "006_mustard_bottle",
    "006_mustard_bottle_010_potted_meat_can_005_tomato_soup_can",
    "006_mustard_bottle_010_potted_meat_can_easy",
    "006_mustard_bottle_010_potted_meat_can_hard",
    "008_pudding_box",
    "010_potted_meat_can",
    "021_bleach_cleanser",
    "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box",
]


def query_gpu_telemetry() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {"gpu": parts[0], "util": parts[1], "mem_used": parts[2], "mem_total": parts[3], "temp_c": parts[4]}
    except Exception:
        return {}


def code_hashes() -> Dict[str, str]:
    files = [
        "bayessurfel_v15/cuda_v15.py",
        "bayessurfel_v15/fast_sam2.py",
        "bayessurfel_v15/fast_roma.py",
        "bayessurfel_v15/event_sam2.py",
        "bayessurfel_v15/kf_pgo.py",
        "bayessurfel_v15/scheduler_v15.py",
        "bayessurfel_v15/tracker_v15.py",
        "bayessurfel_v15/stream_handoff.py",
        "benchmarks/eval_v15_all33_frozen.py",
    ]
    out = {}
    for rel in files:
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),rel)
        if os.path.exists(p):
            out[os.path.basename(p)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def timing_summary(ts_ms: List[float]) -> dict:
    a = np.asarray(ts_ms, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mean_ms": 0.0, "med_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "fps": 0.0}
    m = float(np.mean(a))
    return {
        "n": int(a.size),
        "mean_ms": round(m, 2),
        "med_ms": round(float(np.median(a)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "p99_ms": round(float(np.percentile(a, 99)), 2),
        "fps": round(1000.0 / max(1e-6, m), 1),
    }


def eval_ho3d(sn: str, xf, rm, sam_model, cfg: V15Config, pose_dir: str) -> Tuple[dict, List[float]]:
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, t0)
    H, W = rgbs[0].shape[:2]

    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model)
    ti0 = time.perf_counter()
    ok = trk.initialize_object(0, rgbs[t0], deps[t0], None, frame_id=t0, init_sam2=True, bbox_xyxy=bb0)
    torch.cuda.synchronize()
    init_ms = (time.perf_counter() - ti0) * 1000.0
    assert ok, f"HO3D {sn} init failed"

    Toff = seq.gt_poses[t0]
    preds_full = [np.eye(4, dtype=np.float32) for _ in range(seq.num_frames)]
    preds_full[t0] = Toff.copy()
    ts = []
    last_info = {"kfs": [1], "relocs": [0], "anchors": [0], "roma_anchors": [0], "roma_calls": [0]}
    for f in range(t0 + 1, seq.num_frames):
        ta = time.perf_counter()
        poses, last_info = trk.step(rgbs[f], deps[f])
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - ta) * 1000.0)
        preds_full[f] = poses[0] @ Toff
    sam_s = trk.sam_mgr.stats() if trk.sam_mgr else {}
    trk.close()

    np.save(os.path.join(pose_dir, f"ho3d_{sn}.npy"), np.stack(preds_full, axis=0))
    vidx = [f for f in range(t0, seq.num_frames) if seq.valid_gt[f]]
    pv = [preds_full[f] for f in vidx]
    gv = [seq.gt_poses[f] for f in vidx]
    add, adds, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts)
    rec = {
        "seq": sn, "n_frames": seq.num_frames, "t0": t0, "n_eval": len(vidx),
        "add_auc": round(float(compute_bop_auc(add)), 2),
        "adds_auc": round(float(compute_bop_auc(adds)), 2),
        "med_rot_deg": round(float(np.median(rot)), 2),
        "med_trans_mm": round(float(np.median(trn)), 2),
        "init_ms": round(init_ms, 2),
        "timing": timing_summary(ts),
        "kfs": last_info["kfs"], "relocs": last_info["relocs"],
        "anchors": last_info["anchors"], "roma": last_info.get("roma_anchors", [0]),
        "schur_unflips": last_info.get("schur_unflips", [0]),
        "sym_map_freezes": last_info.get("sym_map_freezes", [0]),
        "scheduler": last_info.get("scheduler", {}),
        "sam": sam_s,
    }
    return rec, ts


def eval_eoat(sn: str, xf, rm, sam_model, cfg: V15Config, pose_dir: str) -> Tuple[dict, List[float]]:
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    m0 = seq.get_mask(0)
    H, W = rgbs[0].shape[:2]

    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model)
    ti0 = time.perf_counter()
    ok = trk.initialize_object(0, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True)
    torch.cuda.synchronize()
    init_ms = (time.perf_counter() - ti0) * 1000.0
    assert ok, f"EOAT {sn} init failed"

    Toff = seq.gt_poses[0]
    preds = [Toff.copy()]
    ts = []
    last_info = {"kfs": [1], "relocs": [0], "anchors": [0], "roma_anchors": [0], "roma_calls": [0]}
    for f in range(1, seq.num_frames):
        ta = time.perf_counter()
        poses, last_info = trk.step(rgbs[f], deps[f])
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - ta) * 1000.0)
        preds.append(poses[0] @ Toff)
    sam_s = trk.sam_mgr.stats() if trk.sam_mgr else {}
    trk.close()

    np.save(os.path.join(pose_dir, f"eoat_{sn}.npy"), np.stack(preds, axis=0))
    eidx = [i for i in range(seq.num_frames) if seq.gt_poses[i] is not None]
    pv = [preds[i] for i in eidx]
    gv = [seq.gt_poses[i] for i in eidx]
    pts_ctr, _, _ = deterministic_centered_model_pts(seq)
    add, adds, rot, trn = compute_add_adds_batch(pv, gv, pts_ctr)
    add_raw, adds_raw, _, _ = compute_add_adds_batch(pv, gv, seq.model_pts)
    rec = {
        "seq": sn, "n_frames": seq.num_frames, "n_eval": len(eidx),
        "add_auc": round(float(compute_bop_auc(add)), 2),
        "adds_auc": round(float(compute_bop_auc(adds)), 2),
        "add_auc_raw_mesh": round(float(compute_bop_auc(add_raw)), 2),
        "adds_auc_raw_mesh": round(float(compute_bop_auc(adds_raw)), 2),
        "med_rot_deg": round(float(np.median(rot)), 2),
        "med_trans_mm": round(float(np.median(trn)), 2),
        "init_ms": round(init_ms, 2),
        "timing": timing_summary(ts),
        "kfs": last_info["kfs"], "relocs": last_info["relocs"],
        "anchors": last_info["anchors"], "roma": last_info.get("roma_anchors", [0]),
        "schur_unflips": last_info.get("schur_unflips", [0]),
        "sym_map_freezes": last_info.get("sym_map_freezes", [0]),
        "scheduler": last_info.get("scheduler", {}),
        "sam": sam_s,
    }
    return rec, ts


def eval_ymt(sn: str, xf, rm, sam_model, cfg: V15Config, pose_dir: str) -> Tuple[dict, List[float]]:
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    K_obj = len(seq.objects)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    H, W = rgbs[0].shape[:2]

    entry_f = {}
    for m, o in enumerate(seq.objects):
        for f in range(seq.num_frames):
            if seq.observable[o][f]:
                mk = seq.get_mask(f, o)
                if mk is not None and int((mk > 0).sum()) >= 120:
                    entry_f[m] = f
                    break

    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model)
    Toffs: Dict[int, np.ndarray] = {}
    preds_per_obj: Dict[int, Dict[int, np.ndarray]] = {m: {} for m in range(K_obj)}
    ts = []
    last_info = {"kfs": [0]*K_obj, "relocs": [0]*K_obj, "anchors": [0]*K_obj, "roma_anchors": [0]*K_obj}

    for f in range(seq.num_frames):
        entrants = [m for m in range(K_obj) if entry_f.get(m) == f]
        if entrants:
            if len(entrants) > 1 and trk.sam_mgr is not None:
                ent_masks = {m: seq.get_mask(f, seq.objects[m]) for m in entrants}
                disj = trk.sam_mgr.init_objects_from_masks(ent_masks, rgbs[f], frame_id=f, depth_m=deps[f])
                for m in entrants:
                    ok = trk.initialize_object(m, rgbs[f], deps[f], disj[m], frame_id=f, init_sam2=False)
                    if ok:
                        Toffs[m] = seq.get_gt_pose(f, seq.objects[m])
                        preds_per_obj[m][f] = Toffs[m].copy()
            else:
                for m in entrants:
                    mk = seq.get_mask(f, seq.objects[m])
                    ok = trk.initialize_object(m, rgbs[f], deps[f], mk, frame_id=f, init_sam2=True)
                    if ok:
                        Toffs[m] = seq.get_gt_pose(f, seq.objects[m])
                        preds_per_obj[m][f] = Toffs[m].copy()

        active_non_ent = [m for m in range(K_obj) if trk.initialized[m] and m not in entrants]
        if active_non_ent:
            ta = time.perf_counter()
            poses, last_info = trk.step(rgbs[f], deps[f], skip_obj_ids=entrants)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - ta) * 1000.0)
            for m in active_non_ent:
                preds_per_obj[m][f] = poses[m] @ Toffs[m]

    sam_s = trk.sam_mgr.stats() if trk.sam_mgr else {}
    trk.close()

    # Save per-object pose arrays (N, 4, 4) for video rendering
    for m, o in enumerate(seq.objects):
        arr = np.full((seq.num_frames, 4, 4), np.nan, dtype=np.float32)
        for f, T in preds_per_obj[m].items():
            arr[f] = T
        np.save(os.path.join(pose_dir, f"ymt_{sn}__{o}.npy"), arr)

    per_obj = {}
    adds_l, addss_l = [], []
    for m, o in enumerate(seq.objects):
        pv, gv = [], []
        n_miss = 0
        for f in range(seq.num_frames):
            if not seq.observable[o][f]:
                continue
            gt = seq.get_gt_pose(f, o)
            if gt is None:
                continue
            if f in preds_per_obj[m]:
                pv.append(preds_per_obj[m][f])
                gv.append(gt)
            else:
                n_miss += 1
        add, adds, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts[o])
        if n_miss > 0:
            add = np.concatenate([add, np.ones(n_miss)])
            adds = np.concatenate([adds, np.ones(n_miss)])
        a1 = round(float(compute_bop_auc(add)), 2)
        a2 = round(float(compute_bop_auc(adds)), 2)
        adds_l.append(a1)
        addss_l.append(a2)
        per_obj[o] = {
            "add_auc": a1, "adds_auc": a2,
            "med_rot_deg": round(float(np.median(rot)), 2),
            "med_trans_mm": round(float(np.median(trn)), 2),
            "n_obs": len(pv) + n_miss, "n_miss": n_miss,
        }

    rec = {
        "seq": sn, "K_obj": K_obj, "n_frames": seq.num_frames,
        "seq_add_auc": round(float(np.mean(adds_l)), 2),
        "seq_adds_auc": round(float(np.mean(addss_l)), 2),
        "objects": per_obj,
        "timing": timing_summary(ts),
        "kfs": last_info["kfs"], "relocs": last_info["relocs"],
        "anchors": last_info["anchors"], "roma": last_info.get("roma_anchors", [0]*K_obj),
        "schur_unflips": last_info.get("schur_unflips", [0]*K_obj),
        "sym_map_freezes": last_info.get("sym_map_freezes", [0]*K_obj),
        "scheduler": last_info.get("scheduler", {}),
        "sam": sam_s,
    }
    return rec, ts


def eval_async_parity_30hz(xf, rm, sam_model, cfg_sync: V15Config) -> dict:
    """Empirical accuracy + FG latency verification of true async 30 Hz live mode (`sync_events=False`)."""
    cfg_a = V15Config(
        use_event_sam2=True, use_roma_fallback=True, sync_events=False,
        sam_heartbeat_stride=cfg_sync.sam_heartbeat_stride,
        sam_occ_stride=cfg_sync.sam_occ_stride,
        sam_calm_stride=cfg_sync.sam_calm_stride,
        use_dynamic_scheduler=cfg_sync.use_dynamic_scheduler,
        use_schur_arbiter=cfg_sync.use_schur_arbiter,
        w_sil=cfg_sync.w_sil,
    )
    out = {}
    period = 1.0 / 30.0

    # 1. EOAT cracker_box_reorient (first 300 frames @ 30 Hz = 10s wall)
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/cracker_box_reorient", ROOT_MODELS)
    n_f = min(300, seq.num_frames)
    rgbs = [seq.get_rgb(f) for f in range(n_f)]
    deps = [seq.get_depth(f) for f in range(n_f)]
    trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=cfg_a, xfeat=xf, roma=rm, sam_model=sam_model)
    trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0), frame_id=0, init_sam2=True)
    Toff = seq.gt_poses[0]
    preds = [Toff.copy()]
    ts = []
    t0 = time.perf_counter()
    last_info = {}
    for f in range(1, n_f):
        due = t0 + f * period
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
        ta = time.perf_counter()
        poses, last_info = trk.step(rgbs[f], deps[f])
        torch.cuda.current_stream().synchronize()
        ts.append((time.perf_counter() - ta) * 1000.0)
        preds.append(poses[0] @ Toff)
    trk.close()
    eidx = [i for i in range(n_f) if seq.gt_poses[i] is not None]
    pts_ctr, _, _ = deterministic_centered_model_pts(seq)
    add, adds, rot, trn = compute_add_adds_batch([preds[i] for i in eidx], [seq.gt_poses[i] for i in eidx], pts_ctr)
    out["eoat_cracker_box_reorient_300f"] = {
        "add_auc": round(float(compute_bop_auc(add)), 2),
        "adds_auc": round(float(compute_bop_auc(adds)), 2),
        "med_rot_deg": round(float(np.median(rot)), 2),
        "kfs": last_info.get("kfs", [1]),
        "roma_anchors": last_info.get("roma_anchors", [0]),
        "timing": timing_summary(ts[5:]),
    }

    # 2. YMT K=3 021_bleach_cleanser_005_tomato_soup_can_008_pudding_box (first 300 frames @ 30 Hz = 10s wall)
    seq_y = YCBMultiTrackSequence(f"{ROOT_YMT}/021_bleach_cleanser_005_tomato_soup_can_008_pudding_box", ROOT_MODELS)
    K_obj = len(seq_y.objects)
    n_fy = min(300, seq_y.num_frames)
    rgbs_y = [seq_y.get_rgb(f) for f in range(n_fy)]
    deps_y = [seq_y.get_depth(f) for f in range(n_fy)]
    trk_y = BayesSurfelV15Tracker(seq_y.K, rgbs_y[0].shape[0], rgbs_y[0].shape[1], K_obj=K_obj, cfg=cfg_a, xfeat=xf, roma=rm, sam_model=sam_model)
    ent_masks = {m: seq_y.get_mask(0, seq_y.objects[m]) for m in range(K_obj)}
    disj = trk_y.sam_mgr.init_objects_from_masks(ent_masks, rgbs_y[0], frame_id=0, depth_m=deps_y[0])
    Toffs_y = {}
    preds_y = {m: {} for m in range(K_obj)}
    for m in range(K_obj):
        trk_y.initialize_object(m, rgbs_y[0], deps_y[0], disj[m], frame_id=0, init_sam2=False)
        Toffs_y[m] = seq_y.get_gt_pose(0, seq_y.objects[m])
        preds_y[m][0] = Toffs_y[m].copy()
    ts_y = []
    t0y = time.perf_counter()
    last_y = {}
    for f in range(1, n_fy):
        due = t0y + f * period
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
        ta = time.perf_counter()
        poses, last_y = trk_y.step(rgbs_y[f], deps_y[f])
        torch.cuda.current_stream().synchronize()
        ts_y.append((time.perf_counter() - ta) * 1000.0)
        for m in range(K_obj):
            preds_y[m][f] = poses[m] @ Toffs_y[m]
    trk_y.close()
    adds_yl, addss_yl = [], []
    for m, o in enumerate(seq_y.objects):
        pv, gv = [], []
        for f in range(n_fy):
            if seq_y.observable[o][f]:
                gt = seq_y.get_gt_pose(f, o)
                if gt is not None and f in preds_y[m]:
                    pv.append(preds_y[m][f]); gv.append(gt)
        a1, a2, _, _ = compute_add_adds_batch(pv, gv, seq_y.model_pts[o])
        adds_yl.append(float(compute_bop_auc(a1)))
        addss_yl.append(float(compute_bop_auc(a2)))
    out["ymt_k3_bleach_soup_pudding_300f"] = {
        "seq_add_auc": round(float(np.mean(adds_yl)), 2),
        "seq_adds_auc": round(float(np.mean(addss_yl)), 2),
        "kfs": last_y.get("kfs", [1]*K_obj),
        "roma_anchors": last_y.get("roma_anchors", [0]*K_obj),
        "timing": timing_summary(ts_y[5:]),
    }
    print(
        f"  ASYNC 30Hz PARITY: EOAT cracker_box={out['eoat_cracker_box_reorient_300f']['add_auc']:.2f}/{out['eoat_cracker_box_reorient_300f']['adds_auc']:.2f} "
        f"(kfs={out['eoat_cracker_box_reorient_300f']['kfs']} rma={out['eoat_cracker_box_reorient_300f']['roma_anchors']} "
        f"FG={out['eoat_cracker_box_reorient_300f']['timing']['fps']} FPS) | "
        f"YMT-K3={out['ymt_k3_bleach_soup_pudding_300f']['seq_add_auc']:.2f}/{out['ymt_k3_bleach_soup_pudding_300f']['seq_adds_auc']:.2f} "
        f"(kfs={out['ymt_k3_bleach_soup_pudding_300f']['kfs']} rma={out['ymt_k3_bleach_soup_pudding_300f']['roma_anchors']} "
        f"FG={out['ymt_k3_bleach_soup_pudding_300f']['timing']['fps']} FPS)",
        flush=True,
    )
    return out


def eval_scaling_k1_to_k7(xf, rm, sam_model, cfg_sync: V15Config) -> dict:
    """Measure honest K=1, 3, 5, 7 simultaneous multi-object scaling in BOTH 100%-inline compute mode
    AND 30 Hz paced async live-stream mode!"""
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/021_bleach_cleanser_005_tomato_soup_can_008_pudding_box", ROOT_MODELS)
    n_f = 180
    rgbs = [seq.get_rgb(f) for f in range(n_f)]
    deps = [seq.get_depth(f) for f in range(n_f)]
    out = {"inline_total_compute": {}, "async_live_30hz": {}}

    for K in (1, 3, 5, 7):
        entries = {}
        for j in range(K):
            base = seq.get_mask(0, seq.objects[j % 3])
            if j >= 3:
                base = np.roll(base, shift=42 * (j - 2), axis=1)
            entries[j] = base

        # Mode A: 100% Inline Compute (honest total compute FPS!)
        trk = BayesSurfelV15Tracker(seq.K, 480, 640, K_obj=K, cfg=cfg_sync, xfeat=xf, roma=rm, sam_model=sam_model)
        disj = trk.sam_mgr.init_objects_from_masks(entries, rgbs[0], frame_id=0, depth_m=deps[0])
        for j in range(K):
            trk.initialize_object(j, rgbs[0], deps[0], disj[j], frame_id=0, init_sam2=False)
        ts = []
        for f in range(1, n_f):
            torch.cuda.synchronize()
            ta = time.perf_counter()
            _, info = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - ta) * 1000.0)
        s_in = timing_summary(ts[5:])
        s_in["sam_calls"] = trk.sam_mgr.stats().get("sam_calls", 0)
        s_in["sam_obj_evals"] = trk.sam_mgr.stats().get("sam_obj_evals", 0)
        s_in["roma_calls"] = sum(info.get("roma_calls", []))
        s_in["anchors"] = sum(info.get("anchors", []))
        s_in["scheduler"] = info.get("scheduler", {})
        out["inline_total_compute"][f"K{K}"] = s_in
        trk.close()

        # Mode B: 30 Hz Paced Async Live-Stream (foreground arrival-to-pose latency!)
        cfg_async = V15Config(
            use_event_sam2=True, use_roma_fallback=True, sync_events=False,
            sam_heartbeat_stride=cfg_sync.sam_heartbeat_stride,
            sam_occ_stride=cfg_sync.sam_occ_stride,
            sam_calm_stride=cfg_sync.sam_calm_stride,
            use_dynamic_scheduler=cfg_sync.use_dynamic_scheduler,
            use_schur_arbiter=cfg_sync.use_schur_arbiter,
            w_sil=cfg_sync.w_sil,
        )
        trk_a = BayesSurfelV15Tracker(seq.K, 480, 640, K_obj=K, cfg=cfg_async, xfeat=xf, roma=rm, sam_model=sam_model)
        disj = trk_a.sam_mgr.init_objects_from_masks(entries, rgbs[0], frame_id=0, depth_m=deps[0])
        for j in range(K):
            trk_a.initialize_object(j, rgbs[0], deps[0], disj[j], frame_id=0, init_sam2=False)
        ts_a = []
        t_orig = time.perf_counter()
        period = 1.0 / 30.0
        for f in range(1, 90):
            t_due = t_orig + f * period
            now = time.perf_counter()
            if t_due > now:
                time.sleep(t_due - now)
            ta = time.perf_counter()
            _, info_a = trk_a.step(rgbs[f], deps[f])
            torch.cuda.current_stream().synchronize()
            ts_a.append((time.perf_counter() - ta) * 1000.0)
        s_as = timing_summary(ts_a[5:])
        s_as["sam_calls"] = trk_a.sam_mgr.stats().get("sam_calls", 0)
        out["async_live_30hz"][f"K{K}"] = s_as
        trk_a.close()
        print(
            f"  SCALING K={K}: Inline={s_in['mean_ms']:5.2f}ms ({s_in['fps']:5.1f} FPS, P50={s_in['med_ms']:.2f}, P95={s_in['p95_ms']:.2f}) | "
            f"Async30Hz FG={s_as['mean_ms']:4.2f}ms ({s_as['fps']:5.1f} FPS, P95={s_as['p95_ms']:.2f})",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results/v15_rc1"))
    args = ap.parse_args()

    out_dir = args.out_dir
    pose_dir = os.path.join(out_dir, "poses")
    os.makedirs(pose_dir, exist_ok=True)

    v14 = json.load(open(os.path.join(_REPO_ROOT, "results/v14_11_3_frozen/v14_all33_fair_wallclock.json")))
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda")
    sam_model = get_shared_fast_sam2(image_size=512, device="cuda")
    cfg = V15Config(use_event_sam2=True, use_roma_fallback=True, sync_events=True)

    gpu_start = query_gpu_telemetry()
    t_all0 = time.perf_counter()

    # 1. HO3D-v3 (13/13)
    print("\n================ HO3D-v3 (13/13, Zero-CAD Frame-0 BBox) ================", flush=True)
    ho3d_per, ho3d_ts = {}, []
    for sn in HO3D_SEQS:
        rec, ts = eval_ho3d(sn, xf, rm, sam_model, cfg, pose_dir)
        ho3d_per[sn] = rec
        ho3d_ts.extend(ts)
        v14_a = v14["ho3d_v3"]["per_seq"][sn]["add_auc"]
        print(
            f"  HO3D {sn:6s} | v14={v14_a:5.2f} -> v15={rec['add_auc']:5.2f} ({rec['add_auc']-v14_a:+6.2f}) "
            f"ADDS={rec['adds_auc']:5.2f} | {rec['timing']['mean_ms']:5.2f}ms ({rec['timing']['fps']:5.1f} FPS) "
            f"P95={rec['timing']['p95_ms']:5.2f} | kfs={rec['kfs']} rma={rec['roma']}",
            flush=True,
        )
    ho3d_add = round(float(np.mean([r["add_auc"] for r in ho3d_per.values()])), 2)
    ho3d_adds = round(float(np.mean([r["adds_auc"] for r in ho3d_per.values()])), 2)
    ho3d_t = timing_summary(ho3d_ts)
    print(f"--> HO3D-v3 MEAN (13/13): v14=85.51/93.21 -> v15={ho3d_add:.2f}/{ho3d_adds:.2f} ({ho3d_add-85.51:+.2f}) | {ho3d_t['mean_ms']}ms ({ho3d_t['fps']} FPS)", flush=True)

    # 2. YCBInEOAT (9/9)
    print("\n================ YCBInEOAT (9/9, Robot Manipulation) ================", flush=True)
    eoat_per, eoat_ts = {}, []
    for sn in EOAT_SEQS:
        rec, ts = eval_eoat(sn, xf, rm, sam_model, cfg, pose_dir)
        eoat_per[sn] = rec
        eoat_ts.extend(ts)
        v14_a = v14["ycbineoat"]["per_seq"][sn]["add_auc"]
        print(
            f"  EOAT {sn:30s} | v14={v14_a:5.2f} -> v15={rec['add_auc']:5.2f} ({rec['add_auc']-v14_a:+6.2f}) "
            f"ADDS={rec['adds_auc']:5.2f} | {rec['timing']['mean_ms']:5.2f}ms ({rec['timing']['fps']:5.1f} FPS) "
            f"P95={rec['timing']['p95_ms']:5.2f} | kfs={rec['kfs']} rma={rec['roma']}",
            flush=True,
        )
    eoat_add = round(float(np.mean([r["add_auc"] for r in eoat_per.values()])), 2)
    eoat_adds = round(float(np.mean([r["adds_auc"] for r in eoat_per.values()])), 2)
    eoat_std5_add = round(float(np.mean([eoat_per[s]["add_auc"] for s in EOAT_STD5])), 2)
    eoat_std5_adds = round(float(np.mean([eoat_per[s]["adds_auc"] for s in EOAT_STD5])), 2)
    eoat_t = timing_summary(eoat_ts)
    print(f"--> YCBInEOAT MEAN (9/9): v14=88.30/93.05 -> v15={eoat_add:.2f}/{eoat_adds:.2f} ({eoat_add-88.30:+.2f}) | Std5={eoat_std5_add:.2f}/{eoat_std5_adds:.2f} | {eoat_t['mean_ms']}ms ({eoat_t['fps']} FPS)", flush=True)

    # 3. YCBMultiTrack-Real (11/11)
    print("\n================ YCBMultiTrack-Real (11/11, K=1..3 Multi-Object) ================", flush=True)
    ymt_per, ymt_ts = {}, []
    all_obj_add, all_obj_adds = [], []
    for sn in YMT_SEQS:
        rec, ts = eval_ymt(sn, xf, rm, sam_model, cfg, pose_dir)
        ymt_per[sn] = rec
        ymt_ts.extend(ts)
        for o, po in rec["objects"].items():
            all_obj_add.append(po["add_auc"])
            all_obj_adds.append(po["adds_auc"])
        v14_a = v14["ycbmultitrack_real"]["per_seq"][sn]["seq_add_auc"]
        print(
            f"  YMT  {sn:56s} (K={rec['K_obj']}) | v14={v14_a:5.2f} -> v15={rec['seq_add_auc']:5.2f} ({rec['seq_add_auc']-v14_a:+6.2f}) "
            f"ADDS={rec['seq_adds_auc']:5.2f} | {rec['timing']['mean_ms']:5.2f}ms ({rec['timing']['fps']:5.1f} FPS) P95={rec['timing']['p95_ms']:5.2f}",
            flush=True,
        )
    ymt_seq_add = round(float(np.mean([r["seq_add_auc"] for r in ymt_per.values()])), 2)
    ymt_seq_adds = round(float(np.mean([r["seq_adds_auc"] for r in ymt_per.values()])), 2)
    ymt_obj_add = round(float(np.mean(all_obj_add)), 2)
    ymt_obj_adds = round(float(np.mean(all_obj_adds)), 2)
    ymt_t = timing_summary(ymt_ts)
    print(f"--> YCBMultiTrack-Real MEAN (11/11): v14=74.08/86.34 -> v15 obj={ymt_obj_add:.2f}/{ymt_obj_adds:.2f} seq={ymt_seq_add:.2f}/{ymt_seq_adds:.2f} ({ymt_obj_add-74.08:+.2f}) | {ymt_t['mean_ms']}ms ({ymt_t['fps']} FPS)", flush=True)

    # 4. K=1, 3, 5, 7 Simultaneous Multi-Object Scaling Benchmark
    print("\n================ K=1, 3, 5, 7 MULTI-OBJECT SCALING ================", flush=True)
    scaling = eval_scaling_k1_to_k7(xf, rm, sam_model, cfg)

    # 5. True Async 30 Hz Live-Stream Parity Check (RoMa-PGO + Dynamic Scheduler)
    print("\n================ ASYNC 30Hz LIVE-STREAM PARITY CHECK ================", flush=True)
    async_parity = eval_async_parity_30hz(xf, rm, sam_model, cfg)

    gpu_end = query_gpu_telemetry()
    wall_s = round(time.perf_counter() - t_all0, 1)

    report = {
        "version": "BayesSurfel-v15.2",
        "wall_seconds": wall_s,
        "code_sha256": code_hashes(),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "protocol": {
            "gt_masks_after_init": False,
            "ho3d_cad_mesh_input": False,
            "ho3d_frame0_prompt_source": "gt_objCorners3D_projected_2d_bbox",
            "sam2_model": "FastBatchedSAM2V15 (SAM2.1-Hiera-Tiny @ 512x512, Dynamic Subset B<=K GPU batched)",
            "roma_model": "FastRoMaV15 (RoMa-336 BF16 patched decoder + 4096-triplet deterministic triad RANSAC)",
            "scheduler": "DynamicMultiObjectScheduler (epistemic Schur/occ/motion SAM2 subset + single-slot heavy-op + progressive 2-roll rescue)",
            "orientation_arbiter": "Rotational Schur-Complement S_rr Weak-Axis Dual-Hypothesis Arbiter + Map-Write Freeze",
            "timing_mode": "100% inline synchronous compute (includes 100% SAM2 + RoMa-PGO + XFeat + Surfel-EM + GPU PyrLK)",
            "auc_threshold_m": 0.1,
            "ymt_missed_obs_penalized_in_denominator": True,
        },
        "ho3d_v3": {
            "summary": {
                "n_seqs": len(HO3D_SEQS),
                "mean_add_auc": ho3d_add, "mean_adds_auc": ho3d_adds,
                "v14_add_auc": 85.51, "v14_adds_auc": 93.21,
                "delta_add_pp": round(ho3d_add - 85.51, 2),
                "pooled_inline_timing": ho3d_t,
            },
            "per_seq": ho3d_per,
        },
        "ycbineoat": {
            "summary_all9": {
                "n_seqs": len(EOAT_SEQS),
                "mean_add_auc": eoat_add, "mean_adds_auc": eoat_adds,
                "v14_add_auc": 88.30, "v14_adds_auc": 93.05,
                "delta_add_pp": round(eoat_add - 88.30, 2),
                "pooled_inline_timing": eoat_t,
            },
            "summary_std5": {
                "n_seqs": len(EOAT_STD5),
                "mean_add_auc": eoat_std5_add, "mean_adds_auc": eoat_std5_adds,
                "v14_add_auc": 89.54, "v14_adds_auc": 94.14,
            },
            "per_seq": eoat_per,
        },
        "ycbmultitrack_real": {
            "summary": {
                "n_seqs": len(YMT_SEQS),
                "n_obj_instances": len(all_obj_add),
                "obj_mean_add_auc": ymt_obj_add, "obj_mean_adds_auc": ymt_obj_adds,
                "seq_mean_add_auc": ymt_seq_add, "seq_mean_adds_auc": ymt_seq_adds,
                "v14_obj_add_auc": 74.08, "v14_obj_adds_auc": 86.34,
                "delta_obj_add_pp": round(ymt_obj_add - 74.08, 2),
                "pooled_inline_timing": ymt_t,
            },
            "per_seq": ymt_per,
        },
        "scaling_k1_to_k7": scaling,
        "async_parity_30hz": async_parity,
    }
    out_json = os.path.join(out_dir, "v15_all33_frozen.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSAVED COMPLETE 33-SEQ + K=1..7 REPORT -> {out_json} (wall={wall_s}s)", flush=True)


if __name__ == "__main__":
    main()
