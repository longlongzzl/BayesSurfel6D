"""BayesSurfel-vNext Sprint 1 (V1 MVP) Evaluation Harness.

Stages:
  hope_trace  : Kill-switch checkpoint — HOPE-Video 10/10 GT displacement-bin seed trace + V1 vs V0 A0
  hard_suite  : Full Hard-Dynamic Suite V1 A0 vs #104 baseline (DexYCB20, HOPE10, HO3D4, YMT3, EOAT3)
  determinism : Bit-exact determinism check (warn_only=False) on pudding 200f 2x + HOPE scene_0003 2x
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from benchmarks.eval_eoat_official_parity import load_official_model_points
from benchmarks.eval_v15_all33_frozen import (
    ROOT_EOAT,
    ROOT_HO3D,
    ROOT_MODELS,
    ROOT_YMT,
    ho3d_frame0_bbox_from_gt3d,
)
from benchmarks.eval_vnext_hard_suite import (
    EOAT_HARD3,
    HO3D_HARD4,
    YMT_HARD3,
    _load_dexycb_K,
    _nvidia_smi,
    _select_dexycb_grasped20,
    _traj_metrics,
)


def _bin_name(disp_px: float) -> str:
    if disp_px < 16.0:
        return "[0,16)"
    if disp_px < 32.0:
        return "[16,32)"
    if disp_px < 64.0:
        return "[32,64)"
    if disp_px <= 96.0:
        return "[64,96]"
    return "(96,inf)"


def _proj_256(verts256: np.ndarray, T: np.ndarray, K: np.ndarray) -> np.ndarray | None:
    q = verts256 @ T[:3, :3].T + T[:3, 3][None, :]
    if not np.isfinite(q).all() or np.any(q[:, 2] <= 0.05):
        return None
    u = K[0, 0] * q[:, 0] / q[:, 2] + K[0, 2]
    v = K[1, 1] * q[:, 1] / q[:, 2] + K[1, 2]
    return np.stack([u, v], axis=-1)


def _pose_hash_bytes(poses_list: list[list[np.ndarray]]) -> str:
    h = hashlib.sha256()
    for frame_poses in poses_list:
        for p in frame_poses:
            h.update(np.ascontiguousarray(p, dtype=np.float32).tobytes())
    return h.hexdigest()


def run_hope_trace(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime

    hope_scenes_dir = args.ext_root / "hope_video" / "hope_video"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    scene_dirs = sorted(p for p in hope_scenes_dir.iterdir() if p.is_dir())

    bin_order = ["[0,16)", "[16,32)", "[32,64)", "[64,96]", "(96,inf)"]
    bins = {b: {
        "n_pairs": 0, "v1_lk_sum": 0.0, "v0_lk_sum": 0.0,
        "seed_le_8px": 0, "seed_valid": 0, "harmful_from_good_hold": 0, "good_holds": 0,
        "xf_prev_ok": 0, "xf_kf0_ok": 0, "disagree": 0, "high_risk": 0,
        "winners": Counter(), "reasons": Counter(), "lk_seed_srcs": Counter(),
        "seed_err_px": [], "final_err_px": [],
    } for b in bin_order}

    v1_rows, v0_rows = [], []
    ovf_v1_max, ovf_v0_max = 0, 0
    v1_ms_all, v0_ms_all = [], []

    for sd in scene_dirs:
        seq = HopeVideoSequence(sd, load_images=True)
        o0 = seq.get_frame_causal(0)
        gt0 = seq.get_gt_eval_only(0)
        K = o0["K"]
        H, W = o0["rgb"].shape[:2]
        meshes = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
        m0s = render_zbuffer_masks_t0(gt0, meshes, K, H, W, obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
        chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
        if not chosen:
            continue

        # Evenly indexed 256 evaluator vertices per object (offline evaluation ONLY!)
        verts256 = {}
        for cls in chosen:
            vv = meshes[cls][0]
            idx = np.linspace(0, len(vv) - 1, min(256, len(vv))).astype(np.int64)
            verts256[cls] = np.asarray(vv[idx], dtype=np.float64)

        gts_by_cls = {cls: [seq.get_gt_eval_only(f).get(cls) for f in range(seq.num_frames)] for cls in chosen}

        # --- Run V0 (baseline A0, exact #104 parity) to measure V0 PyrLK track counts per pair ---
        configure_deterministic_runtime(seed=args.seed)
        trk0 = BayesSurfelV15Tracker(
            K, H, W, K_obj=len(chosen),
            cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v1=False),
            xfeat=xf, roma=rm, sam_model=sam, device="cuda",
        )
        preds0 = [[None] * len(chosen) for _ in range(seq.num_frames)]
        v0_lk_counts = {}
        ovf0, Toffs0, tm0 = 0, {}, []
        try:
            for oi, cls in enumerate(chosen):
                if trk0.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True):
                    Toffs0[oi] = np.asarray(gt0[cls], dtype=np.float64); preds0[0][oi] = Toffs0[oi]
            for f in range(1, seq.num_frames):
                fo = seq.get_frame_causal(f)
                ts = time.perf_counter()
                poses, _ = trk0.step(fo["rgb"], fo["depth_m"].astype(np.float32))
                torch.cuda.synchronize()
                tm0.append((time.perf_counter() - ts) * 1e3)
                ovf0 = max(ovf0, int(trk0.bufs["tile_overflow"].max().item()))
                fc = trk0.bufs["flow_cnt"].detach().cpu().numpy()
                for oi in Toffs0:
                    preds0[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs0[oi]
                    v0_lk_counts[(f, oi)] = int(fc[oi])
        finally:
            trk0.close(); del trk0; gc.collect(); torch.cuda.empty_cache()
        ovf_v0_max = max(ovf_v0_max, ovf0)
        v0_ms_all.extend(tm0)
        objs0 = [{"obj": c, **_traj_metrics(meshes[c][0], [preds0[f][oi] for f in range(seq.num_frames)], gts_by_cls[c])} for oi, c in enumerate(chosen)]
        v0_rows.append({
            "scene": sd.name, "n_frames": seq.num_frames, "ovf_max": ovf0,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs0])), 2),
            "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs0])), 2),
            "step_mean_ms": round(float(np.mean(tm0)), 2) if tm0 else None,
            "step_p95_ms": round(float(np.percentile(tm0, 95)), 2) if tm0 else None,
            "per_obj": objs0,
        })

        # --- Run V1 (use_vnext_v1=True, v1_seed_trace=True, ablation_mode="A0") ---
        configure_deterministic_runtime(seed=args.seed)
        trk1 = BayesSurfelV15Tracker(
            K, H, W, K_obj=len(chosen),
            cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v1=True, v1_seed_trace=True),
            xfeat=xf, roma=rm, sam_model=sam, device="cuda",
        )
        preds1 = [[None] * len(chosen) for _ in range(seq.num_frames)]
        ovf1, Toffs1, tm1 = 0, {}, []
        trace_all = []
        try:
            for oi, cls in enumerate(chosen):
                if trk1.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True):
                    Toffs1[oi] = np.asarray(gt0[cls], dtype=np.float64); preds1[0][oi] = Toffs1[oi]
            for f in range(1, seq.num_frames):
                fo = seq.get_frame_causal(f)
                ts = time.perf_counter()
                poses, _ = trk1.step(fo["rgb"], fo["depth_m"].astype(np.float32))
                torch.cuda.synchronize()
                tm1.append((time.perf_counter() - ts) * 1e3)
                ovf1 = max(ovf1, int(trk1.bufs["tile_overflow"].max().item()))
                for oi in Toffs1:
                    preds1[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs1[oi]
            trace_all = trk1.pop_v1_trace()
        finally:
            trk1.close(); del trk1; gc.collect(); torch.cuda.empty_cache()
        ovf_v1_max = max(ovf_v1_max, ovf1)
        v1_ms_all.extend(tm1)

        # Bin trace records by GT frame-to-frame 256-vertex mean displacement (strictly offline!)
        for rec in trace_all:
            f = rec["fid"]; oi = rec["m"]
            if oi not in Toffs1 or f <= 0 or f >= seq.num_frames:
                continue
            cls = chosen[oi]
            gt_prev = gts_by_cls[cls][f - 1]
            gt_cur = gts_by_cls[cls][f]
            if gt_prev is None or gt_cur is None:
                continue
            uv_gp = _proj_256(verts256[cls], np.asarray(gt_prev, dtype=np.float64), K)
            uv_gc = _proj_256(verts256[cls], np.asarray(gt_cur, dtype=np.float64), K)
            if uv_gp is None or uv_gc is None:
                continue
            gt_disp = float(np.mean(np.linalg.norm(uv_gc - uv_gp, axis=-1)))
            bn = _bin_name(gt_disp)
            bd = bins[bn]
            bd["n_pairs"] += 1
            bd["v1_lk_sum"] += float(rec["lk_cnt"])
            bd["v0_lk_sum"] += float(v0_lk_counts.get((f, oi), 0))
            if rec["xf_prev_ok"]:
                bd["xf_prev_ok"] += 1
            if rec["xf_kf0_ok"]:
                bd["xf_kf0_ok"] += 1
            if rec["disagree"]:
                bd["disagree"] += 1
            if rec["is_high_risk"]:
                bd["high_risk"] += 1
            bd["winners"][rec["winner"]] += 1
            bd["reasons"][rec["gate_reason"]] += 1
            bd["lk_seed_srcs"][rec["lk_seed_src"]] += 1

            # Seed/Hold/Final 256-vert reprojection error vs GT
            _c0 = np.asarray(rec["init_centroid"], dtype=np.float64)
            _Rh = np.asarray(rec["R_src"], dtype=np.float64).reshape(3, 3)
            _Rs = np.asarray(rec["R_seed"], dtype=np.float64).reshape(3, 3)
            _Rf = np.asarray(rec["R_final"], dtype=np.float64).reshape(3, 3)
            T_hold = np.eye(4, dtype=np.float64); T_hold[:3, :3] = _Rh; T_hold[:3, 3] = np.asarray(rec["t_src"], dtype=np.float64) - _Rh @ _c0
            T_seed = np.eye(4, dtype=np.float64); T_seed[:3, :3] = _Rs; T_seed[:3, 3] = np.asarray(rec["t_seed"], dtype=np.float64) - _Rs @ _c0
            T_fin = np.eye(4, dtype=np.float64); T_fin[:3, :3] = _Rf; T_fin[:3, 3] = np.asarray(rec["t_final"], dtype=np.float64) - _Rf @ _c0
            uv_h = _proj_256(verts256[cls], T_hold @ Toffs1[oi], K)
            uv_s = _proj_256(verts256[cls], T_seed @ Toffs1[oi], K)
            uv_f = _proj_256(verts256[cls], T_fin @ Toffs1[oi], K)
            if uv_s is not None:
                err_s = float(np.mean(np.linalg.norm(uv_s - uv_gc, axis=-1)))
                bd["seed_valid"] += 1
                bd["seed_err_px"].append(err_s)
                if err_s <= 8.0:
                    bd["seed_le_8px"] += 1
                if uv_h is not None:
                    err_h = float(np.mean(np.linalg.norm(uv_h - uv_gc, axis=-1)))
                    if err_h <= 8.0:
                        bd["good_holds"] += 1
                        if rec["winner"] != "hold" and err_s > 8.0:
                            bd["harmful_from_good_hold"] += 1
            if uv_f is not None:
                bd["final_err_px"].append(float(np.mean(np.linalg.norm(uv_f - uv_gc, axis=-1))))

        objs1 = [{"obj": c, **_traj_metrics(meshes[c][0], [preds1[f][oi] for f in range(seq.num_frames)], gts_by_cls[c])} for oi, c in enumerate(chosen)]
        r1 = {
            "scene": sd.name, "n_frames": seq.num_frames, "ovf_max": ovf1,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs1])), 2),
            "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs1])), 2),
            "step_mean_ms": round(float(np.mean(tm1)), 2) if tm1 else None,
            "step_p95_ms": round(float(np.percentile(tm1, 95)), 2) if tm1 else None,
            "per_obj": objs1,
        }
        v1_rows.append(r1)
        print(f"  [{sd.name}] V0={v0_rows[-1]['mean_add_vocap']}/{v0_rows[-1]['mean_adds_vocap']} | V1={r1['mean_add_vocap']}/{r1['mean_adds_vocap']} | V1_ms={r1['step_mean_ms']}/{r1['step_p95_ms']} ovf={ovf1}", flush=True)

    # Summarize bins cleanly
    bin_summary = {}
    for bn in bin_order:
        bd = bins[bn]
        n = bd["n_pairs"]
        if n == 0:
            bin_summary[bn] = {"n_pairs": 0}
            continue
        v0m = bd["v0_lk_sum"] / n
        v1m = bd["v1_lk_sum"] / n
        bin_summary[bn] = {
            "n_pairs": n,
            "v0_mean_lk": round(v0m, 2),
            "v1_mean_lk": round(v1m, 2),
            "v1_over_v0_ratio": round(v1m / max(1e-6, v0m), 2),
            "seed_le_8px_pct": round(100.0 * bd["seed_le_8px"] / max(1, bd["seed_valid"]), 2),
            "seed_med_err_px": round(float(np.median(bd["seed_err_px"])), 2) if bd["seed_err_px"] else None,
            "final_med_err_px": round(float(np.median(bd["final_err_px"])), 2) if bd["final_err_px"] else None,
            "good_holds": bd["good_holds"],
            "harmful_from_good_hold": bd["harmful_from_good_hold"],
            "harmful_pct": round(100.0 * bd["harmful_from_good_hold"] / max(1, bd["good_holds"]), 3),
            "xf_prev_ok_pct": round(100.0 * bd["xf_prev_ok"] / n, 2),
            "xf_kf0_ok_pct": round(100.0 * bd["xf_kf0_ok"] / n, 2),
            "disagree_pct": round(100.0 * bd["disagree"] / n, 2),
            "high_risk_pct": round(100.0 * bd["high_risk"] / n, 2),
            "winners": dict(bd["winners"]),
            "reasons": dict(bd["reasons"]),
            "lk_seed_srcs": dict(bd["lk_seed_srcs"]),
        }

    out = {
        "protocol": "BayesSurfel-vNext Sprint 1 (V1 MVP) HOPE-Video 10/10 Seed-Trace Kill-Switch",
        "seed": args.seed,
        "gpu_after": _nvidia_smi(),
        "v0_summary": {
            "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in v0_rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in v0_rows])), 2),
            "ovf_max": ovf_v0_max,
            "step_mean_ms": round(float(np.mean(v0_ms_all)), 2),
            "step_p95_ms": round(float(np.percentile(v0_ms_all, 95)), 2),
        },
        "v1_summary": {
            "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in v1_rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in v1_rows])), 2),
            "ovf_max": ovf_v1_max,
            "step_mean_ms": round(float(np.mean(v1_ms_all)), 2),
            "step_p95_ms": round(float(np.percentile(v1_ms_all, 95)), 2),
        },
        "disp_bins": bin_summary,
        "v0_scenes": v0_rows,
        "v1_scenes": v1_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== HOPE SUMMARY ===\n  V0: {out['v0_summary']}\n  V1: {out['v1_summary']}", flush=True)
    for bn in bin_order:
        print(f"  BIN {bn}: {bin_summary[bn]}", flush=True)
    print(f"WROTE {args.out}", flush=True)


def run_hard_suite(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()

    # 1. DexYCB S1 grasped-only 20 (V1 A0)
    print("=== [1/5] DexYCB S1 GRASPED-ONLY 20 (V1 A0) ===", flush=True)
    dex_root = args.ext_root / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=args.seed)
    dex_rows, ovf_d, tm_d = [], 0, []
    for item in chosen_d:
        rel, gi, yid, name = item["scene"], item["ycb_grasp_ind"], item["ycb_id"], item["obj_name"]
        cam = dex_root / rel / "836212060125"
        seq = DexYCBOneViewSequence(cam, K_d, load_images=True)
        lbl0 = np.load(cam / "labels_000000.npz")
        m0 = (lbl0["seg"] == yid).astype(np.uint8)
        gt0 = np.eye(4, dtype=np.float64); gt0[:3, :4] = lbl0["pose_y"][gi]
        gts = []
        for f in range(seq.num_frames):
            p34 = np.load(cam / f"labels_{f:06d}.npz")["pose_y"][gi]
            if np.isfinite(p34).all() and np.linalg.norm(p34[:, 3]) >= 1e-4:
                gm = np.eye(4, dtype=np.float64); gm[:3, :4] = p34; gts.append(gm)
            else:
                gts.append(None)
        pts = np.loadtxt(str(dex_root / "models" / name / "points.xyz"), dtype=np.float64).reshape(-1, 3)
        configure_deterministic_runtime(seed=args.seed)
        trk = BayesSurfelV15Tracker(K_d, 480, 640, K_obj=1, cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v1=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        preds, tm, ovf_s = [None] * seq.num_frames, [], 0
        try:
            o0 = seq.get_frame_causal(0)
            if trk.initialize_object(0, o0["rgb"], o0["depth_m"].astype(np.float32), m0, frame_id=0, init_sam2=True):
                preds[0] = gt0
                for f in range(1, seq.num_frames):
                    fo = seq.get_frame_causal(f)
                    ts = time.perf_counter()
                    poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32))
                    torch.cuda.synchronize()
                    tm.append((time.perf_counter() - ts) * 1e3)
                    ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                    preds[f] = np.asarray(poses[0], dtype=np.float64) @ gt0
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        ovf_d = max(ovf_d, ovf_s); tm_d.extend(tm)
        met = _traj_metrics(pts, preds, gts)
        dex_rows.append({**item, **met, "ovf_max": ovf_s, "step_mean_ms": round(float(np.mean(tm)), 2) if tm else None, "step_p95_ms": round(float(np.percentile(tm, 95)), 2) if tm else None})
    dex_out = {
        "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in dex_rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in dex_rows])), 2),
        "ovf_max": ovf_d, "step_mean_ms": round(float(np.mean(tm_d)), 2), "step_p95_ms": round(float(np.percentile(tm_d, 95)), 2),
        "sequences": dex_rows,
    }
    print(f"  [DexYCB V1 A0] {dex_out['mean_add_vocap']}/{dex_out['mean_adds_vocap']} ms={dex_out['step_mean_ms']}/{dex_out['step_p95_ms']} ovf={ovf_d}", flush=True)

    # 2. HOPE-Video 10/10 (V1 A0)
    print("=== [2/5] HOPE-Video 10/10 (V1 A0) ===", flush=True)
    hope_scenes_dir = args.ext_root / "hope_video" / "hope_video"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    hope_rows, ovf_h, tm_h = [], 0, []
    for sd in sorted(p for p in hope_scenes_dir.iterdir() if p.is_dir()):
        seq = HopeVideoSequence(sd, load_images=True)
        o0 = seq.get_frame_causal(0); gt0 = seq.get_gt_eval_only(0)
        meshes = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
        m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
        chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
        configure_deterministic_runtime(seed=args.seed)
        trk = BayesSurfelV15Tracker(o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen), cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v1=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        preds = [[None] * len(chosen) for _ in range(seq.num_frames)]
        ovf_s, Toffs, tm = 0, {}, []
        try:
            for oi, cls in enumerate(chosen):
                if trk.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True):
                    Toffs[oi] = np.asarray(gt0[cls], dtype=np.float64); preds[0][oi] = Toffs[oi]
            for f in range(1, seq.num_frames):
                fo = seq.get_frame_causal(f)
                ts = time.perf_counter()
                poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32))
                torch.cuda.synchronize()
                tm.append((time.perf_counter() - ts) * 1e3)
                ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                for oi in Toffs:
                    preds[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs[oi]
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        ovf_h = max(ovf_h, ovf_s); tm_h.extend(tm)
        objs = [{"obj": cls, **_traj_metrics(meshes[cls][0], [preds[f][oi] for f in range(seq.num_frames)], [seq.get_gt_eval_only(f).get(cls) for f in range(seq.num_frames)])} for oi, cls in enumerate(chosen)]
        hope_rows.append({"scene": sd.name, "n_frames": seq.num_frames, "ovf_max": ovf_s, "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2), "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2), "per_obj": objs})
    hope_out = {
        "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in hope_rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in hope_rows])), 2),
        "ovf_max": ovf_h, "step_mean_ms": round(float(np.mean(tm_h)), 2), "step_p95_ms": round(float(np.percentile(tm_h, 95)), 2),
        "scenes": hope_rows,
    }
    print(f"  [HOPE V1 A0] {hope_out['mean_add_vocap']}/{hope_out['mean_adds_vocap']} ms={hope_out['step_mean_ms']}/{hope_out['step_p95_ms']} ovf={ovf_h}", flush=True)

    # 3. HO3D hard 4 (V1 A0)
    print("=== [3/5] HO3D hard 4 (V1 A0) ===", flush=True)
    ho3d_rows, ovf_ho, tm_ho = [], 0, []
    for sn in HO3D_HARD4:
        seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, 0)
        configure_deterministic_runtime(seed=args.seed)
        trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v1=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        preds, tm, ovf_s = [None] * seq.num_frames, [], 0
        try:
            if trk.initialize_object(0, rgbs[0], deps[0], None, frame_id=0, init_sam2=True, bbox_xyxy=bb0):
                Toff = seq.gt_poses[0].astype(np.float64); preds[0] = Toff
                for f in range(1, seq.num_frames):
                    ts = time.perf_counter()
                    poses, _ = trk.step(rgbs[f], deps[f])
                    torch.cuda.synchronize()
                    tm.append((time.perf_counter() - ts) * 1e3)
                    ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                    preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        ovf_ho = max(ovf_ho, ovf_s); tm_ho.extend(tm)
        gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
        met = _traj_metrics(np.asarray(seq.model_pts, dtype=np.float64), preds, gts)
        ho3d_rows.append({"seq": sn, "n_frames": seq.num_frames, **met, "ovf_max": ovf_s, "step_mean_ms": round(float(np.mean(tm)), 2), "step_p95_ms": round(float(np.percentile(tm, 95)), 2)})
    ho3d_out = {
        "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in ho3d_rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in ho3d_rows])), 2),
        "ovf_max": ovf_ho, "step_mean_ms": round(float(np.mean(tm_ho)), 2), "step_p95_ms": round(float(np.percentile(tm_ho, 95)), 2),
        "sequences": ho3d_rows,
    }
    print(f"  [HO3D V1 A0] {ho3d_out['mean_add_vocap']}/{ho3d_out['mean_adds_vocap']} ovf={ovf_ho}", flush=True)

    # 4. YMT hard 3 (V1 A0)
    print("=== [4/5] YMT hard 3 (V1 A0) ===", flush=True)
    ymt_rows, ovf_y, tm_y = [], 0, []
    for sn in YMT_HARD3:
        seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        configure_deterministic_runtime(seed=args.seed)
        trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=len(seq.objects), cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v1=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        preds = [[None] * len(seq.objects) for _ in range(seq.num_frames)]
        tm, ovf_s, Toffs = [], 0, {}
        try:
            for oi, obj in enumerate(seq.objects):
                if trk.initialize_object(oi, rgbs[0], deps[0], seq.get_mask(0, obj), frame_id=0, init_sam2=True):
                    Toffs[oi] = seq.get_gt_pose(0, obj).astype(np.float64); preds[0][oi] = Toffs[oi]
            for f in range(1, seq.num_frames):
                ts = time.perf_counter()
                poses, _ = trk.step(rgbs[f], deps[f])
                torch.cuda.synchronize()
                tm.append((time.perf_counter() - ts) * 1e3)
                ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                for oi in Toffs:
                    preds[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs[oi]
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        ovf_y = max(ovf_y, ovf_s); tm_y.extend(tm)
        objs = []
        for oi, obj in enumerate(seq.objects):
            pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
            gts = [seq.get_gt_pose(f, obj).astype(np.float64) if seq.get_gt_pose(f, obj) is not None else None for f in range(seq.num_frames)]
            p_o = [preds[f][oi] for f in range(seq.num_frames)]
            mo = {"obj": obj, **_traj_metrics(pts, p_o, gts)}
            if len(seq.objects) >= 3 and seq.num_frames > 450:
                mo["w400_449"] = _traj_metrics(pts, p_o, gts, window=(400, 449))
            objs.append(mo)
        ymt_rows.append({"seq": sn, "n_frames": seq.num_frames, "K": len(seq.objects), "ovf_max": ovf_s, "step_mean_ms": round(float(np.mean(tm)), 2), "step_p95_ms": round(float(np.percentile(tm, 95)), 2), "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2), "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2), "per_obj": objs})
    ymt_out = {
        "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in ymt_rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in ymt_rows])), 2),
        "ovf_max": ovf_y, "step_mean_ms": round(float(np.mean(tm_y)), 2), "step_p95_ms": round(float(np.percentile(tm_y, 95)), 2),
        "sequences": ymt_rows,
    }
    print(f"  [YMT V1 A0] {ymt_out['mean_add_vocap']}/{ymt_out['mean_adds_vocap']} ovf={ovf_y}", flush=True)

    # 5. EOAT hard 3 (V1 A0 inline & async30)
    print("=== [5/5] EOAT hard 3 (V1 A0 inline & async30) ===", flush=True)
    eoat_out = {}
    for tag, sync_ev, paced in [("V1_A0_inline", True, False), ("V1_A0_async30", False, True)]:
        rows, ovf_m, tm_a = [], 0, []
        for sn in EOAT_HARD3:
            seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=args.extra_models_dir)
            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode="A0", sync_events=sync_ev, use_vnext_v1=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds, tm, ovf_s = [None] * seq.num_frames, [], 0
            try:
                if trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0), frame_id=0, init_sam2=True):
                    Toff = seq.gt_poses[0].astype(np.float64); preds[0] = Toff
                    for f in range(1, seq.num_frames):
                        ts = time.perf_counter()
                        poses, _ = trk.step(rgbs[f], deps[f])
                        torch.cuda.synchronize()
                        dt = (time.perf_counter() - ts) * 1e3
                        tm.append(dt)
                        if paced and dt < 33.333:
                            time.sleep((33.333 - dt) * 1e-3)
                        ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                        preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_m = max(ovf_m, ovf_s); tm_a.extend(tm)
            gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
            met = _traj_metrics(pts, preds, gts)
            tma = np.asarray(tm, dtype=np.float64)
            rows.append({"seq": sn, "n_frames": seq.num_frames, **met, "ovf_max": ovf_s, "step_mean_ms": round(float(tma.mean()), 2), "step_p95_ms": round(float(np.percentile(tma, 95)), 2), "miss_gt_33_33ms_pct": round(float(np.mean(tma > 33.333) * 100.0), 2)})
        eoat_out[tag] = {
            "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in rows])), 2),
            "ovf_max": ovf_m, "step_mean_ms": round(float(np.mean(tm_a)), 2), "step_p95_ms": round(float(np.percentile(tm_a, 95)), 2),
            "sequences": rows,
        }
        print(f"  [EOAT {tag}] {eoat_out[tag]['mean_add_vocap']}/{eoat_out[tag]['mean_adds_vocap']} ovf={ovf_m}", flush=True)

    out = {
        "protocol": "BayesSurfel-vNext Sprint 1 (V1 MVP) Hard-Dynamic Suite (A0, zero post-t0 GT)",
        "seed": args.seed,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dexycb_grasped_only_20": {"V1_A0": dex_out},
        "hope_video_all10": {"V1_A0": hope_out},
        "ho3d_hard4": {"V1_A0": ho3d_out},
        "ymt_hard3": {"V1_A0": ymt_out},
        "eoat_hard3": eoat_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)


def run_determinism(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime

    torch.use_deterministic_algorithms(True, warn_only=False)
    results = {}

    # 1. YMT 008_pudding_box 200f 2x
    seq_p = YCBMultiTrackSequence(f"{ROOT_YMT}/008_pudding_box", ROOT_MODELS)
    n_p = min(200, seq_p.num_frames)
    rgbs_p = [seq_p.get_rgb(f) for f in range(n_p)]; deps_p = [seq_p.get_depth(f) for f in range(n_p)]
    hashes_p, ovf_p = [], 0
    for r in range(2):
        configure_deterministic_runtime(seed=args.seed)
        torch.use_deterministic_algorithms(True, warn_only=False)
        trk = BayesSurfelV15Tracker(seq_p.K, rgbs_p[0].shape[0], rgbs_p[0].shape[1], K_obj=len(seq_p.objects), cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v1=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        pl = []
        try:
            for oi, obj in enumerate(seq_p.objects):
                trk.initialize_object(oi, rgbs_p[0], deps_p[0], seq_p.get_mask(0, obj), frame_id=0, init_sam2=True)
            for f in range(1, n_p):
                poses, _ = trk.step(rgbs_p[f], deps_p[f])
                ovf_p = max(ovf_p, int(trk.bufs["tile_overflow"].max().item()))
                pl.append([np.asarray(p, dtype=np.float32) for p in poses])
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        hashes_p.append(_pose_hash_bytes(pl))
    results["pudding_200f"] = {"n_frames": n_p, "hashes": hashes_p, "bit_exact": (hashes_p[0] == hashes_p[1]), "ovf_max": ovf_p}

    # 2. HOPE scene_0003 2x
    sd = args.ext_root / "hope_video" / "hope_video" / "scene_0003"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    seq_h = HopeVideoSequence(sd, load_images=True)
    o0 = seq_h.get_frame_causal(0); gt0 = seq_h.get_gt_eval_only(0)
    meshes = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
    m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
    chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
    hashes_h, ovf_h = [], 0
    for r in range(2):
        configure_deterministic_runtime(seed=args.seed)
        torch.use_deterministic_algorithms(True, warn_only=False)
        trk = BayesSurfelV15Tracker(o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen), cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v1=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        pl = []
        try:
            for oi, cls in enumerate(chosen):
                trk.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True)
            for f in range(1, seq_h.num_frames):
                fo = seq_h.get_frame_causal(f)
                poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32))
                ovf_h = max(ovf_h, int(trk.bufs["tile_overflow"].max().item()))
                pl.append([np.asarray(p, dtype=np.float32) for p in poses])
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        hashes_h.append(_pose_hash_bytes(pl))
    results["hope_scene_0003"] = {"n_frames": seq_h.num_frames, "hashes": hashes_h, "bit_exact": (hashes_h[0] == hashes_h[1]), "ovf_max": ovf_h}

    out = {
        "protocol": "BayesSurfel-vNext V1 Bit-Determinism Suite (warn_only=False)",
        "seed": args.seed,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "all_bit_exact": all(v["bit_exact"] for v in results.values()),
        "ovf_max": max(v["ovf_max"] for v in results.values()),
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DETERMINISM: {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["hope_trace", "hard_suite", "determinism"], required=True)
    _def_ext = os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6")
    _def_extra = os.environ.get("BAYESSURFEL_EXTRA_MODELS") or ""
    ap.add_argument("--ext-root", type=Path, default=Path(_def_ext))
    ap.add_argument("--extra-models-dir", type=Path, default=(Path(_def_extra) if _def_extra else None))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from bayessurfel.xfeat_anchor import GPUXFeatAnchor
    from bayessurfel_v15.fast_roma import FastRoMaV15
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
    from bayessurfel_v15.tracker_v15 import configure_deterministic_runtime

    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    if args.stage == "hope_trace":
        run_hope_trace(args, xf, rm, sam)
    elif args.stage == "hard_suite":
        run_hard_suite(args, xf, rm, sam)
    elif args.stage == "determinism":
        run_determinism(args, xf, rm, sam)


if __name__ == "__main__":
    main()
