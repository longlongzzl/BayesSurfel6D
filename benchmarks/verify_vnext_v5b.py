"""BayesSurfel-vNext V5b 5090 Verification Suite.

Verifies all V5b locks (#152):
  (a) Native 640x480 extract_dense_field_v5 latency & shape/bytes (1.172 MiB)
      + O(1) in K: _v5_xfeat_calls / n_frames == 1.0 on real HOPE scene_0001 K=1,3,5,7,10
  (b) Shadow-mode 0 live byte diff vs V5a (ac57e1d):
      - bleach0_async (V5_A0, use_vnext_v5=True, v5_camera_shadow=True, sync_events=False)
        == 91b3c514d5004dc5c5db37e76faaba379ff19f5454999f219647c87eebf7952d
      - bleach0_inline (V5_A0, use_vnext_v5=True, v5_camera_shadow=True, sync_events=True)
        == 43cdabe613e34a0ee2b67f0e9d0550126d1c779f0ce4bae9a2b76da9556cafc7
  (c) dT_cam tri-state table (STATIC / MOVING / UNKNOWN, exact I_4 bytes for STATIC/UNKNOWN,
      inlier_frac, dT/dR, px before -> after, solve ms) across:
      HOPE 10/10, EOAT (2), HO3D (2), DexYCB (3 incl. 113129), YMT (2).
  (d) Exact DexYCB 20201002_113129 f=0..13 truth log:
      m_er vs m_bin, clean_px, build_init_geometry_plan feasibility, actual B7 active &
      strict 4-neighbor valid-normal spawn count, and actual 113129 bg dT_cam inliers/frac.

Strictly ZERO post-t0 GT into trk.step(...); GT read ONLY post-hoc for eval/bg-mask/diagnostics.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bayessurfel_v15.tracker_v15 as tv15
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.surfel_pool import EpistemicSurfelPool, build_init_geometry_plan
from bayessurfel.xfeat_anchor import GPUXFeatAnchor, clean_lift_depth_v1
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.v5_camera import estimate_camera_egomotion_v5, gather_bucketed_features_v5
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import load_official_model_points
from benchmarks.eval_v15_all33_frozen import ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT
from benchmarks.eval_vnext_hard_suite import _load_dexycb_K, _select_dexycb_grasped20, _traj_metrics

V5A_ASYNC_HASH = "91b3c514d5004dc5c5db37e76faaba379ff19f5454999f219647c87eebf7952d"
V5A_INLINE_HASH = "43cdabe613e34a0ee2b67f0e9d0550126d1c779f0ce4bae9a2b76da9556cafc7"
I4_BYTES = np.eye(4, dtype=np.float64).tobytes()


def _pose_hash_bytes(poses_list: list[list[np.ndarray]]) -> str:
    h = hashlib.sha256()
    for fp in poses_list:
        for p in fp:
            h.update(np.ascontiguousarray(p, dtype=np.float32).tobytes())
    return h.hexdigest()


def _stats(arr: list[float], nd: int = 2) -> dict:
    if not arr:
        return {"med": None, "p95": None, "max": None, "n": 0}
    a = np.asarray(arr, dtype=np.float64)
    return {
        "med": round(float(np.median(a)), nd),
        "p95": round(float(np.percentile(a, 95)), nd),
        "max": round(float(a.max()), nd),
        "n": int(len(a)),
    }


def run_a_vga_and_scaling(ext: Path, xf: GPUXFeatAnchor, rm, sam) -> dict:
    print("=== (a) Native 640x480 extract_dense_field_v5 + HOPE scene_0001 K=1,3,5,7,10 ===", flush=True)
    sd = ext / "hope_video" / "hope_video" / "scene_0001"
    md = ext / "hope_video" / "meshes" / "eval"
    seq_h = HopeVideoSequence(sd, load_images=True)
    o0 = seq_h.get_frame_causal(0)
    gt0 = seq_h.get_gt_eval_only(0)
    meshes = {c: load_hope_mesh_m(md / f"{c}.obj") for c in sorted(gt0) if (md / f"{c}.obj").is_file()}
    m0s = render_zbuffer_masks_t0(
        gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1],
        obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200,
    )
    ranked = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)
    n_frames = min(60, seq_h.num_frames)
    rgbs_h = [seq_h.get_frame_causal(f)["rgb"] for f in range(n_frames)]
    deps_h = [seq_h.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(n_frames)]
    H, W = rgbs_h[0].shape[:2]

    # Standalone 640x480 extract_dense_field_v5 latency & shape/size check
    # Also check input scaling sanity (rgb_f in [0, 1] vs [0, 255])
    rgbs_t = [torch.from_numpy(im).to("cuda", dtype=torch.float32) / 255.0 for im in rgbs_h]
    for f in range(10):
        fld = xf.extract_dense_field_v5(rgbs_t[f % len(rgbs_t)], target_hw=(480, 640), frame_id=f)
    torch.cuda.synchronize()
    vga_ms = []
    for i in range(100):
        rt = rgbs_t[i % len(rgbs_t)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fld = xf.extract_dense_field_v5(rt, target_hw=(480, 640), frame_id=i)
        torch.cuda.synchronize()
        vga_ms.append((time.perf_counter() - t0) * 1e3)
    des_map = fld["des_map"]
    vga_info = {
        "src_hw": [int(H), int(W)],
        "net_hw": list(fld["net_hw"]),
        "des_map_shape": list(des_map.shape),
        "des_map_dtype": str(des_map.dtype),
        "des_map_bytes": int(des_map.numel() * des_map.element_size()),
        "des_map_mib": round(float(des_map.numel() * des_map.element_size()) / (1024.0 * 1024.0), 4),
        "mean_ms": round(float(np.mean(vga_ms)), 3),
        "med_ms": round(float(np.median(vga_ms)), 3),
        "p95_ms": round(float(np.percentile(vga_ms, 95)), 3),
        "n_iters": len(vga_ms),
    }
    print(
        f"  [VGA XFeat] shape={vga_info['des_map_shape']} ({vga_info['des_map_mib']} MiB) "
        f"mean={vga_info['mean_ms']}ms med={vga_info['med_ms']}ms p95={vga_info['p95_ms']}ms",
        flush=True,
    )

    # K = 1, 3, 5, 7, 10 real distinct objects (zero cloned masks!)
    ks_req = [1, 3, 5, 7, 10]
    scaling = {}
    n_warm = 5
    for K in ks_req:
        if len(ranked) < K:
            scaling[f"K={K}"] = {"error": f"only_{len(ranked)}_visible_objects"}
            continue
        mks = [(m0s[c] > 0).astype(np.uint8) for c in ranked[:K]]
        tv15.configure_deterministic_runtime(seed=2026)
        cfg = tv15.V15Config(
            ablation_mode="A0", sync_events=False,
            use_vnext_v5=True, v5_camera_shadow=True,
        )
        trk = tv15.BayesSurfelV15Tracker(o0["K"], H, W, K_obj=K, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")

        acc = {"v5_xf_ms": 0.0, "legacy_xf_ms": 0.0, "legacy_xf_calls": 0, "em_ms": 0.0, "n_steps": 0}
        orig_v5_xf = trk.xfeat.extract_dense_field_v5
        orig_leg_xf = trk.xfeat.extract_crops_batch_v1
        orig_em = trk._run_5ch_solver

        def _w_v5(*a, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = orig_v5_xf(*a, **kw)
            torch.cuda.synchronize(); acc["v5_xf_ms"] += (time.perf_counter() - t0) * 1e3
            return out

        def _w_leg(*a, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = orig_leg_xf(*a, **kw)
            torch.cuda.synchronize(); acc["legacy_xf_ms"] += (time.perf_counter() - t0) * 1e3
            acc["legacy_xf_calls"] += 1
            return out

        def _w_em(*a, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = orig_em(*a, **kw)
            torch.cuda.synchronize(); acc["em_ms"] += (time.perf_counter() - t0) * 1e3
            return out

        trk.xfeat.extract_dense_field_v5 = _w_v5
        trk.xfeat.extract_crops_batch_v1 = _w_leg
        trk._run_5ch_solver = _w_em
        tms = []
        ovf = 0
        rgb_f_rng = None
        try:
            for oi, mk in enumerate(mks):
                trk.initialize_object(oi, rgbs_h[0], deps_h[0], mk, frame_id=0, init_sam2=True)
            for f in range(1, n_frames):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                trk.step(rgbs_h[f], deps_h[f])
                torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1e3
                if f == 1:
                    rgb_f_rng = [round(float(trk.bufs["rgb_f"].min().item()), 4), round(float(trk.bufs["rgb_f"].max().item()), 4)]
                if f > n_warm:
                    tms.append(dt)
                    acc["n_steps"] += 1
                elif f == n_warm:
                    acc["v5_xf_ms"] = acc["legacy_xf_ms"] = acc["em_ms"] = 0.0
                    acc["legacy_xf_calls"] = 0
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            total_v5_calls = int(trk._v5_xfeat_calls)
            total_steps = n_frames - 1
            cam_hist = Counter(r["status"] for r in getattr(trk._v5_cam_chain, "history", []))
        finally:
            trk.xfeat.extract_dense_field_v5 = orig_v5_xf
            trk.xfeat.extract_crops_batch_v1 = orig_leg_xf
            trk._run_5ch_solver = orig_em
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

        ns = max(1, acc["n_steps"])
        a = np.asarray(tms, dtype=np.float64)
        row = {
            "K": K,
            "objs": ranked[:K],
            "n_frames_step": total_steps,
            "n_frames_timed": int(len(tms)),
            "v5_xfeat_calls_total": total_v5_calls,
            "v5_xfeat_calls_per_f": round(total_v5_calls / max(1, total_steps), 4),
            "v5_xfeat_ms_per_f": round(acc["v5_xf_ms"] / ns, 3),
            "legacy_xfeat_calls_per_f": round(acc["legacy_xf_calls"] / ns, 3),
            "legacy_xfeat_ms_per_f": round(acc["legacy_xf_ms"] / ns, 3),
            "em_ms_per_f": round(acc["em_ms"] / ns, 3),
            "mean_ms": round(float(a.mean()), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "fps": round(1000.0 / max(1e-6, float(a.mean())), 1),
            "ovf_max": ovf,
            "rgb_f_range": rgb_f_rng,
            "shadow_cam_counts": dict(cam_hist),
        }
        scaling[f"K={K}"] = row
        print(
            f"  [HOPE0001 K={K:2d}] v5_xf={row['v5_xfeat_calls_per_f']:.4f}c/f ({row['v5_xfeat_ms_per_f']:.2f}ms) "
            f"leg_xf={row['legacy_xfeat_calls_per_f']:.2f}c/f ({row['legacy_xfeat_ms_per_f']:.2f}ms) "
            f"em={row['em_ms_per_f']:.2f}ms total={row['mean_ms']}/{row['p95_ms']}ms ({row['fps']} FPS) ovf={ovf}",
            flush=True,
        )

    return {
        "vga_extract_dense_field_v5": vga_info,
        "hope_scene_0001_n_visible": len(ranked),
        "hope_scene_0001_top10": ranked[:10],
        "hope_scene_0001_scaling": scaling,
    }


def _run_bleach0(xf, rm, sam, *, sync_events: bool, v5_camera_shadow: bool) -> dict:
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/bleach0", ROOT_MODELS)
    obj_name = YCBINEOAT_OBJ_MAP["bleach0"]
    pts, _ = load_official_model_points(obj_name, Path(ROOT_MODELS), Path(ROOT_EOAT) / "bleach0")
    rgb0, dep0, mask0 = seq.get_rgb(0), seq.get_depth(0), seq.get_mask(0)
    H, W = rgb0.shape[:2]
    gt0 = seq.gt_poses[0].astype(np.float64)

    tv15.configure_deterministic_runtime(seed=2026)
    cfg = tv15.V15Config(
        ablation_mode="A0",
        sync_events=sync_events,
        use_vnext_v5=True,
        v5_camera_shadow=v5_camera_shadow,
    )
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds: list = [None] * seq.num_frames
    poses_list: list[list[np.ndarray]] = []
    tms: list[float] = []
    ovf = 0
    try:
        if trk.initialize_object(0, rgb0, dep0, (mask0 > 0).astype(np.uint8), frame_id=0, init_sam2=True):
            preds[0] = gt0
            for f in range(1, seq.num_frames):
                rgb, dep = seq.get_rgb(f), seq.get_depth(f)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                poses, _ = trk.step(rgb, dep)
                torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1e3
                tms.append(dt)
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                p0 = np.asarray(poses[0], dtype=np.float32)
                poses_list.append([p0])
                preds[f] = p0.astype(np.float64) @ gt0
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        v5_calls = int(trk._v5_xfeat_calls)
        cam_hist = Counter(r["status"] for r in getattr(trk._v5_cam_chain, "history", [])) if trk._v5_cam_chain else Counter()
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    gts = [g.astype(np.float64) if g is not None else None for g in seq.gt_poses]
    tm = _traj_metrics(pts, preds, gts)
    h = _pose_hash_bytes(poses_list)
    a = np.asarray(tms, dtype=np.float64)
    return {
        "sync_events": sync_events,
        "v5_camera_shadow": v5_camera_shadow,
        "hash": h,
        "ovf_max": ovf,
        "add_vocap": round(float(tm["add_vocap"]), 2),
        "adds_vocap": round(float(tm["adds_vocap"]), 2),
        "rot_p95_deg": round(float(tm["rot_p95_deg"]), 2),
        "ms_mean": round(float(a.mean()), 2),
        "ms_p95": round(float(np.percentile(a, 95)), 2),
        "v5_xfeat_calls": v5_calls,
        "n_steps": seq.num_frames - 1,
        "shadow_cam_counts": dict(cam_hist),
    }


def run_b_shadow_parity(xf, rm, sam) -> dict:
    print("=== (b) Shadow-mode 0 live byte diff vs V5a (ac57e1d) ===", flush=True)
    r_async = _run_bleach0(xf, rm, sam, sync_events=False, v5_camera_shadow=True)
    r_async["matches_v5a"] = (r_async["hash"] == V5A_ASYNC_HASH)
    print(f"  [bleach0_async shadow=True] hash={r_async['hash'][:16]} match={r_async['matches_v5a']} "
          f"ADD={r_async['add_vocap']}/{r_async['adds_vocap']} ms={r_async['ms_mean']}/{r_async['ms_p95']} ovf={r_async['ovf_max']} cam={r_async['shadow_cam_counts']}", flush=True)

    r_inline = _run_bleach0(xf, rm, sam, sync_events=True, v5_camera_shadow=True)
    r_inline["matches_v5a"] = (r_inline["hash"] == V5A_INLINE_HASH)
    print(f"  [bleach0_inline shadow=True] hash={r_inline['hash'][:16]} match={r_inline['matches_v5a']} "
          f"ADD={r_inline['add_vocap']}/{r_inline['adds_vocap']} ms={r_inline['ms_mean']}/{r_inline['ms_p95']} ovf={r_inline['ovf_max']} cam={r_inline['shadow_cam_counts']}", flush=True)

    out = {
        "v5a_ref_async_hash": V5A_ASYNC_HASH,
        "v5a_ref_inline_hash": V5A_INLINE_HASH,
        "bleach0_async_shadow": r_async,
        "bleach0_inline_shadow": r_inline,
    }
    # Diagnostic fallback only if mismatch (to distinguish shadow vs baseline)
    if not r_async["matches_v5a"]:
        r_ctrl = _run_bleach0(xf, rm, sam, sync_events=False, v5_camera_shadow=False)
        out["bleach0_async_shadow_off_ctrl"] = r_ctrl
        print(f"  [bleach0_async shadow=False CTRL] hash={r_ctrl['hash'][:16]} ADD={r_ctrl['add_vocap']}/{r_ctrl['adds_vocap']}", flush=True)
    if not r_inline["matches_v5a"]:
        r_ctrl2 = _run_bleach0(xf, rm, sam, sync_events=True, v5_camera_shadow=False)
        out["bleach0_inline_shadow_off_ctrl"] = r_ctrl2
        print(f"  [bleach0_inline shadow=False CTRL] hash={r_ctrl2['hash'][:16]} ADD={r_ctrl2['add_vocap']}/{r_ctrl2['adds_vocap']}", flush=True)
    return out


def _eval_dt_cam_seq(xf: GPUXFeatAnchor, name: str, rgbs, deps, K, bg_masks_fn, obj_pts_fn, *, stride: int = 1) -> tuple[dict, list[dict]]:
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    H, W = rgbs[0].shape[:2]
    t_ms, dt_mm, dr_deg, inls, frac, npairs, px_bef, px_aft = [], [], [], [], [], [], [], []
    statuses = Counter()
    unk_reasons = Counter()
    exact_i4_ok = True
    prev_feat = None
    per_frame = []
    for f in range(0, len(rgbs), stride):
        rgb_t = torch.from_numpy(rgbs[f]).to("cuda", dtype=torch.float32) / 255.0
        d_t = torch.from_numpy(deps[f].astype(np.float32)).to("cuda")
        bg_np = bg_masks_fn(f)
        bg_t = torch.from_numpy(bg_np > 0).to("cuda")
        torch.cuda.synchronize()
        ts = time.perf_counter()
        fld = xf.extract_dense_field_v5(rgb_t, target_hw=(480, 640), frame_id=f)
        xy, des, cel = gather_bucketed_features_v5(fld, mask_t=bg_t, max_per_cell=24, max_total=384)
        p3, zok, _ = clean_lift_depth_v1(d_t, xy, (fx, fy, cx, cy), mask_eroded_t=bg_t, min_depth_m=0.12, max_depth_m=4.5)
        cur = (f, xy[zok], des[zok], p3[zok], cel[zok])
        if prev_feat is not None:
            fp, xy_p, des_p, p3_p, cel_p = prev_feat
            cres = estimate_camera_egomotion_v5(
                xy_p, des_p, p3_p, cel_p,
                cur[1], cur[2], cur[3],
                (fx, fy, cx, cy), (H, W), seed=42 + f,
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - ts) * 1e3
            t_ms.append(dt_ms)
            statuses[cres.status] += 1
            if cres.status == "UNKNOWN":
                unk_reasons[cres.reason] += 1
            if cres.status in ("STATIC", "UNKNOWN"):
                if cres.T_cam.dtype != np.float64 or cres.T_cam.tobytes() != I4_BYTES:
                    exact_i4_ok = False
            npairs.append(int(cres.n_pairs))
            inls.append(int(cres.n_inliers))
            frac.append(float(cres.inlier_frac))
            dt_mm.append(float(cres.d_trans_mm))
            dr_deg.append(float(cres.d_rot_deg))
            R_np = cres.T_cam[:3, :3]
            t_np = cres.T_cam[:3, 3]
            P0, P1 = obj_pts_fn(fp, f)
            for p_prev, p_cur in zip(P0, P1):
                if p_prev is None or p_cur is None or p_prev[2] <= 0.08 or p_cur[2] <= 0.08:
                    continue
                u_p, v_p = fx * p_prev[0] / p_prev[2] + cx, fy * p_prev[1] / p_prev[2] + cy
                u_c, v_c = fx * p_cur[0] / p_cur[2] + cx, fy * p_cur[1] / p_cur[2] + cy
                px_bef.append(float(math.hypot(u_c - u_p, v_c - v_p)))
                p_pred = R_np @ p_prev + t_np
                if p_pred[2] > 0.08:
                    u_pr, v_pr = fx * p_pred[0] / p_pred[2] + cx, fy * p_pred[1] / p_pred[2] + cy
                    px_aft.append(float(math.hypot(u_c - u_pr, v_c - v_pr)))
            per_frame.append({
                "f_prev": fp, "f": f, "status": cres.status, "reason": cres.reason,
                "n_bg_kpts": int(cur[1].shape[0]),
                "n_pairs": int(cres.n_pairs), "n_inliers": int(cres.n_inliers),
                "inlier_frac": round(float(cres.inlier_frac), 4),
                "n_cells": int(cres.n_cells), "n_quads": int(cres.n_quads),
                "span_frac": round(float(cres.span_frac), 3),
                "info_ratio": float(f"{cres.info_ratio:.3e}"),
                "d_trans_mm": round(float(cres.d_trans_mm), 2),
                "d_rot_deg": round(float(cres.d_rot_deg), 3),
                "id_med_px": round(float(cres.id_med_px), 2),
                "cand_med_px": round(float(cres.cand_med_px), 2),
            })
        prev_feat = cur

    out = {
        "stride": stride,
        "n_pairs_eval": int(sum(statuses.values())),
        "counts": {"STATIC": int(statuses["STATIC"]), "MOVING": int(statuses["MOVING"]), "UNKNOWN": int(statuses["UNKNOWN"])},
        "static_unknown_exact_i4": exact_i4_ok,
        "n_pairs": _stats(npairs, 1),
        "n_inliers": _stats(inls, 1),
        "inlier_frac": _stats(frac, 4),
        "dT_trans_mm": _stats(dt_mm, 2),
        "dT_rot_deg": _stats(dr_deg, 3),
        "obj_px_before": _stats(px_bef, 2),
        "obj_px_after": _stats(px_aft, 2),
        "solve_ms": _stats(t_ms, 2),
        "unknown_reasons": dict(unk_reasons.most_common(5)),
    }
    print(
        f"  [dT {name}] S/M/U={out['counts']['STATIC']}/{out['counts']['MOVING']}/{out['counts']['UNKNOWN']} "
        f"I4={exact_i4_ok} ifrac={out['inlier_frac']['med']} inl={out['n_inliers']['med']} "
        f"dT={out['dT_trans_mm']['med']}mm/{out['dT_rot_deg']['med']}deg "
        f"px={out['obj_px_before']['med']}->{out['obj_px_after']['med']} (p95 {out['obj_px_before']['p95']}->{out['obj_px_after']['p95']}) "
        f"ms={out['solve_ms']['med']}/{out['solve_ms']['p95']} unk={out['unknown_reasons']}",
        flush=True,
    )
    return out, per_frame


def run_c_dt_cam_table(ext: Path, xf: GPUXFeatAnchor) -> tuple[dict, list[dict]]:
    print("=== (c) dT_cam tri-state table across HOPE 10/10, EOAT, HO3D, DexYCB, YMT ===", flush=True)
    res: dict = {"hope_10": {}, "eoat": {}, "ho3d": {}, "dexycb": {}, "ymt": {}}
    pf_113129: list[dict] = []

    # HOPE 10/10 (stride=2)
    hope_root = ext / "hope_video" / "hope_video"
    md = ext / "hope_video" / "meshes" / "eval"
    for sd in sorted(p for p in hope_root.iterdir() if p.is_dir() and p.name.startswith("scene_")):
        seq = HopeVideoSequence(sd, load_images=True)
        o0 = seq.get_frame_causal(0)
        K = o0["K"]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        rgbs = [seq.get_frame_causal(f)["rgb"] for f in range(seq.num_frames)]
        deps = [seq.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(seq.num_frames)]
        gts = [seq.get_gt_eval_only(f) for f in range(seq.num_frames)]
        meshes = {}
        for g in gts:
            for c in g:
                if c not in meshes and (md / f"{c}.obj").is_file():
                    meshes[c] = np.asarray(load_hope_mesh_m(md / f"{c}.obj")[0], dtype=np.float64)
        H, W = rgbs[0].shape[:2]

        def _bg_hope(f, gts=gts, meshes=meshes, fx=fx, fy=fy, cx=cx, cy=cy, H=H, W=W):
            bg = np.ones((H, W), dtype=np.uint8)
            for c, T in gts[f].items():
                if c not in meshes or T is None:
                    continue
                q = meshes[c] @ T[:3, :3].T + T[:3, 3]
                z = q[:, 2]; ok = z > 0.08
                if not ok.any():
                    continue
                u = fx * q[ok, 0] / z[ok] + cx; v = fy * q[ok, 1] / z[ok] + cy
                x0 = max(0, int(u.min()) - 6); x1 = min(W, int(u.max()) + 6)
                y0 = max(0, int(v.min()) - 6); y1 = min(H, int(v.max()) + 6)
                bg[y0:y1, x0:x1] = 0
            return bg

        def _pts_hope(f0, f1, gts=gts):
            cs = sorted(set(gts[f0]) & set(gts[f1]))
            return ([gts[f0][c][:3, 3] for c in cs], [gts[f1][c][:3, 3] for c in cs])

        r, _ = _eval_dt_cam_seq(xf, f"HOPE_{sd.name}", rgbs, deps, K, _bg_hope, _pts_hope, stride=2)
        res["hope_10"][sd.name] = r

    # EOAT (static camera, stride=3)
    for sn in ("bleach0", "cracker_box_reorient"):
        seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]

        def _bg_eoat(f, seq=seq):
            m = seq.get_mask(f)
            if m is None:
                return np.ones(seq.get_rgb(0).shape[:2], dtype=np.uint8)
            return (cv2.dilate((m > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0).astype(np.uint8)

        def _pts_eoat(f0, f1, gts=gts):
            return ([gts[f0][:3, 3] if gts[f0] is not None else None], [gts[f1][:3, 3] if gts[f1] is not None else None])

        r, _ = _eval_dt_cam_seq(xf, f"EOAT_{sn}", rgbs, deps, seq.K, _bg_eoat, _pts_eoat, stride=3)
        res["eoat"][sn] = r

    # HO3D (static camera, stride=5)
    for sn in ("MPM10", "AP10"):
        seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
        pts = np.asarray(seq.model_pts, dtype=np.float64)
        H, W = rgbs[0].shape[:2]

        def _bg_ho3d(f, gts=gts, pts=pts, K=seq.K, H=H, W=W):
            bg = np.ones((H, W), dtype=np.uint8)
            T = gts[f]
            if T is not None:
                fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
                q = pts @ T[:3, :3].T + T[:3, 3]; ok = q[:, 2] > 0.08
                if ok.any():
                    u = fx * q[ok, 0] / q[ok, 2] + cx; v = fy * q[ok, 1] / q[ok, 2] + cy
                    bg[max(0, int(v.min()) - 25):min(H, int(v.max()) + 25), max(0, int(u.min()) - 25):min(W, int(u.max()) + 25)] = 0
            return bg

        def _pts_ho3d(f0, f1, gts=gts):
            return ([gts[f0][:3, 3] if gts[f0] is not None else None], [gts[f1][:3, 3] if gts[f1] is not None else None])

        r, _ = _eval_dt_cam_seq(xf, f"HO3D_{sn}", rgbs, deps, seq.K, _bg_ho3d, _pts_ho3d, stride=5)
        res["ho3d"][sn] = r

    # DexYCB (static camera, stride=1): 144545, 110715, 113129
    dex_root = ext / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=2026)
    by_tag_d = {it["scene"].split("/")[-1]: it for it in chosen_d}
    for key in ("20201015_144545", "20201002_110715", "20201002_113129"):
        if key not in by_tag_d:
            res["dexycb"][key] = {"error": "not_in_chosen_d"}
            continue
        it = by_tag_d[key]
        cam = dex_root / it["scene"] / "836212060125"
        seq = DexYCBOneViewSequence(cam, K_d, load_images=True)
        rgbs = [seq.get_frame_causal(f)["rgb"] for f in range(seq.num_frames)]
        deps = [seq.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(seq.num_frames)]
        segs = [np.load(cam / f"labels_{f:06d}.npz")["seg"] for f in range(seq.num_frames)]
        gts = [np.load(cam / f"labels_{f:06d}.npz")["pose_y"][it["ycb_grasp_ind"]] for f in range(seq.num_frames)]
        r, pf = _eval_dt_cam_seq(
            xf, f"DEX_{key}", rgbs, deps, K_d,
            lambda f, segs=segs: (cv2.dilate((segs[f] > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0).astype(np.uint8),
            lambda f0, f1, gts=gts: ([gts[f0][:, 3].astype(np.float64)], [gts[f1][:, 3].astype(np.float64)]),
            stride=1,
        )
        res["dexycb"][key] = r
        if key == "20201002_113129":
            pf_113129 = pf

    # YMT (static camera, stride=5)
    for sn in ("008_pudding_box", "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"):
        seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        objs = list(seq.objects)
        H, W = rgbs[0].shape[:2]

        def _bg_ymt(f, seq=seq, objs=objs, H=H, W=W):
            fg = np.zeros((H, W), dtype=np.uint8)
            for o in objs:
                m = seq.get_mask(f, o)
                if m is not None:
                    fg |= (m > 0).astype(np.uint8)
            return (cv2.dilate(fg, np.ones((11, 11), np.uint8)) == 0).astype(np.uint8)

        def _pts_ymt(f0, f1, seq=seq, objs=objs):
            p0 = [seq.get_gt_pose(f0, o)[:3, 3].astype(np.float64) if seq.get_gt_pose(f0, o) is not None else None for o in objs]
            p1 = [seq.get_gt_pose(f1, o)[:3, 3].astype(np.float64) if seq.get_gt_pose(f1, o) is not None else None for o in objs]
            return (p0, p1)

        r, _ = _eval_dt_cam_seq(xf, f"YMT_{sn}", rgbs, deps, seq.K, _bg_ymt, _pts_ymt, stride=5)
        res["ymt"][sn] = r

    static_false_moving = 0
    for grp in ("eoat", "ho3d", "dexycb", "ymt"):
        for k, v in res[grp].items():
            if "counts" in v:
                static_false_moving += int(v["counts"]["MOVING"])
    res["static_cameras_false_moving_total"] = static_false_moving
    return res, pf_113129


def run_d_113129_truth_log(ext: Path, pf_113129: list[dict]) -> dict:
    print("=== (d) Exact DexYCB 20201002_113129 f=0..13 truth log ===", flush=True)
    dex_root = ext / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    K_t = torch.from_numpy(K_d.astype(np.float32)).to("cuda")
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=2026)
    by_tag_d = {it["scene"].split("/")[-1]: it for it in chosen_d}
    it = by_tag_d["20201002_113129"]
    cam = dex_root / it["scene"] / "836212060125"
    seq = DexYCBOneViewSequence(cam, K_d, load_images=True)
    k3 = np.ones((3, 3), dtype=np.uint8)
    pf_by_f = {r["f"]: r for r in pf_113129}

    def _eval_mask(rgb_u8: np.ndarray, d_t: torch.Tensor, mask_np: np.ndarray, f: int) -> dict:
        mt = torch.from_numpy(mask_np > 0).to("cuda")
        d_ok = (d_t >= 0.10) & (d_t <= 2.8)
        vd = d_t[mt & d_ok]
        n_px = int(mask_np.sum())
        n_vd = int(vd.numel())
        if n_vd < 16:
            return {"px": n_px, "vd": n_vd, "clean_px": 0, "n_4nbr_clean": 0, "plan_feasible": False, "plan_M": 0, "b7_active": 0, "b7_valid_n": 0, "reason": "valid_d_lt_16"}
        zm = torch.median(vd)
        mc = mt & ((d_t - zm).abs() < 0.14)
        clean_px = int(mc.sum().item())
        # Strict 4-neighbor valid depth inside clean mask
        d_np = d_t.detach().cpu().numpy()
        mc_np = mc.detach().cpu().numpy()
        ys, xs = np.nonzero(mc_np)
        n4 = 0
        H, W = d_np.shape
        for y, x in zip(ys, xs):
            if 1 <= y < H - 1 and 1 <= x < W - 1:
                if d_np[y, x - 1] > 0.1 and d_np[y, x + 1] > 0.1 and d_np[y - 1, x] > 0.1 and d_np[y + 1, x] > 0.1:
                    n4 += 1
        if clean_px < 16:
            return {"px": n_px, "vd": n_vd, "clean_px": clean_px, "n_4nbr_clean": n4, "plan_feasible": False, "plan_M": 0, "b7_active": 0, "b7_valid_n": 0, "reason": "clean_px_lt_16"}
        pl = build_init_geometry_plan(d_t, mc, K_t, 4096)
        feas = bool(pl.get("feasible", False))
        p_M = int(pl.get("M", 0))
        sp_n = pl.get("sp_n")
        sp_n_fin = int((torch.isfinite(sp_n).all(dim=-1) & ((sp_n * sp_n).sum(dim=-1) > 0.90)).sum().item()) if sp_n is not None and sp_n.numel() > 0 else 0
        b7_act = 0
        b7_vn = 0
        if feas:
            rgb_f = torch.from_numpy(rgb_u8).to("cuda", dtype=torch.float32) / 255.0
            po = EpistemicSurfelPool(max_surfels=4096, device="cuda")
            torch.manual_seed(12345 + f)
            torch.cuda.manual_seed(12345 + f)
            po.initialize_from_rgbd_mask(rgb_f, d_t, mc, K_t, geom_plan=pl)
            ix = torch.nonzero(po.active, as_tuple=False).squeeze(-1)
            b7_act = int(ix.numel())
            if b7_act > 0:
                nf = torch.isfinite(po.n[ix]).all(dim=-1) & (torch.linalg.norm(po.n[ix], dim=-1) > 0.5)
                b7_vn = int(nf.sum().item())
        return {
            "px": n_px, "vd": n_vd, "zmed_m": round(float(zm.item()), 4),
            "clean_px": clean_px, "n_4nbr_clean": n4,
            "plan_feasible": feas, "plan_M": p_M, "plan_sp_n_unit": sp_n_fin,
            "plan_stride": int(pl.get("stride", 0)),
            "b7_active": b7_act, "b7_valid_n": b7_vn,
            "reason": "ok" if feas and b7_vn >= 12 else ("plan_infeasible" if not feas else "valid_normals_lt_12"),
        }

    frames = []
    for f in range(14):
        fr = seq.get_frame_causal(f)
        rgb_u8 = fr["rgb"]
        dep = fr["depth_m"].astype(np.float32)
        d_t = torch.from_numpy(dep).to("cuda")
        seg = np.load(cam / f"labels_{f:06d}.npz")["seg"]
        m_bin = (seg == it["ycb_id"]).astype(np.uint8)
        x, y, bw, bh = cv2.boundingRect(m_bin)
        m_er_raw = np.zeros_like(m_bin)
        if bw > 2 and bh > 2:
            m_er_raw[y:y + bh, x:x + bw] = cv2.erode(m_bin[y:y + bh, x:x + bw], k3, iterations=1)
        er_fallback_to_bin = (int(cv2.countNonZero(m_er_raw)) < 120)
        m_er_eff = m_bin if er_fallback_to_bin else m_er_raw

        r_bin = _eval_mask(rgb_u8, d_t, m_bin, f)
        r_er_raw = _eval_mask(rgb_u8, d_t, m_er_raw, f)
        r_er_eff = r_bin if er_fallback_to_bin else r_er_raw
        bg = pf_by_f.get(f)
        row = {
            "f": f,
            "m_bin": r_bin,
            "m_er_raw": r_er_raw,
            "er_fallback_lt120": er_fallback_to_bin,
            "m_er_eff": r_er_eff,
            "bg_dt_cam": bg,
        }
        frames.append(row)
        print(
            f"  [113129 f={f:2d}] bin(px={r_bin['px']} vd={r_bin['vd']} cl={r_bin['clean_px']} n4={r_bin['n_4nbr_clean']} feas={r_bin['plan_feasible']} M={r_bin['plan_M']} b7={r_bin['b7_active']}/{r_bin['b7_valid_n']}) "
            f"er_raw(px={r_er_raw['px']} vd={r_er_raw['vd']} cl={r_er_raw['clean_px']} n4={r_er_raw['n_4nbr_clean']} feas={r_er_raw['plan_feasible']} b7={r_er_raw['b7_active']}/{r_er_raw['b7_valid_n']}) "
            f"fb={er_fallback_to_bin} "
            f"bg={(bg['status'], bg['n_pairs'], bg['n_inliers'], bg['inlier_frac']) if bg else None}",
            flush=True,
        )
    return {
        "scene": it["scene"],
        "obj_name": it["obj_name"],
        "ycb_id": int(it["ycb_id"]),
        "frames_0_13": frames,
    }


def main() -> None:
    ext = Path(os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6"))
    out_path = Path("results/vnext_v5/v5b_verification.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    t0 = time.perf_counter()
    res_a = run_a_vga_and_scaling(ext, xf, rm, sam)
    res_b = run_b_shadow_parity(xf, rm, sam)
    res_c, pf_113129 = run_c_dt_cam_table(ext, xf)
    res_d = run_d_113129_truth_log(ext, pf_113129)
    elapsed_s = round(time.perf_counter() - t0, 2)

    payload = {
        "protocol": "BayesSurfel-vNext V5b Verification (VGA XFeat, K=1..10 O(1), Shadow Parity vs V5a, dT_cam Tri-State, 113129 f=0..13)",
        "seed": 2026,
        "elapsed_s": elapsed_s,
        "a_vga_and_scaling": res_a,
        "b_shadow_parity": res_b,
        "c_dt_cam_tristate": res_c,
        "d_113129_truth_log": res_d,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"=== SAVED {out_path} ({elapsed_s}s) ===", flush=True)


if __name__ == "__main__":
    main()
