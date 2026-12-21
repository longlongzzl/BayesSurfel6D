"""Sprint 8.2: Bug A (A8/async P3) + Bug B (principled HOPE motion prior) + real non-regression.

Zero dataset-name branches, zero HOPE-only thresholds, zero post-t0 GT.
Direct GPU trk.bufs['tile_overflow'] readback on every run.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ho3d_eval import HO3DSequence
from benchmarks.eval_v15_all33_frozen import ho3d_frame0_bbox_from_gt3d
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import load_official_model_points, vocap_official
from benchmarks.eval_v15_all33_frozen import EOAT_SEQS, HO3D_SEQS, ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT, YMT_SEQS


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _load_dexycb_K(calib_dir: Path, serial: str = "836212060125") -> np.ndarray:
    yml = calib_dir / "calibration" / "intrinsics" / f"{serial}_640x480.yml"
    if not yml.is_file():
        yml = calib_dir / "intrinsics" / f"{serial}_640x480.yml"
    if not yml.is_file():
        cands = list(calib_dir.rglob(f"{serial}_640x480.yml"))
        assert cands, f"DexYCB intrinsics not found under {calib_dir}"
        yml = cands[0]
    c = yaml.safe_load(yml.read_text(encoding="utf-8").split("extrinsics:")[0])["color"]
    return np.array([[float(c["fx"]), 0.0, float(c["ppx"])], [0.0, float(c["fy"]), float(c["ppy"])], [0.0, 0.0, 1.0]], dtype=np.float32)


def _score_pair(pts: np.ndarray, p: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    if p is None or not np.isfinite(p).all() or np.linalg.det(p[:3, :3]) < 0.99:
        return float("inf"), float("inf")
    pp = pts @ p[:3, :3].T + p[:3, 3]
    gg = pts @ g[:3, :3].T + g[:3, 3]
    return float(np.linalg.norm(gg - pp, axis=1).mean()), float(cKDTree(pp).query(gg, workers=1)[0].mean())


def _run_eoat(sn: str, cfg: V15Config, xf, rm, sam, extra_models_dir: Path, *, paced: bool, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    H, W = rgbs[0].shape[:2]
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds = [np.eye(4, dtype=np.float64) for _ in range(seq.num_frames)]
    times_ms = []
    ovf = 0
    try:
        assert trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0), frame_id=0, init_sam2=True)
        Toff = seq.gt_poses[0].astype(np.float64)
        preds[0] = Toff
        for f in range(1, seq.num_frames):
            ts = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1e3
            times_ms.append(dt)
            if paced and dt < 33.333:
                time.sleep((33.333 - dt) * 1e-3)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
        telem = {
            "verifier_calls": int(sum(trk.verifier_calls)),
            "verifier_accepts": int(sum(trk.verifier_accepts)),
            "verifier_kappa_finite": int(sum(trk.verifier_kappa_finite)),
            "roma_anchors": int(sum(trk.roma_anchors)),
            "stale_epoch_drops": int(sum(trk.async_stale_epoch_drops)),
            "async_roma_surface_rejects": int(sum(trk.async_roma_surface_rejects)),
        }
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
    pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=extra_models_dir)
    ae, se = [], []
    for f in range(seq.num_frames):
        g = seq.gt_poses[f]
        if g is None:
            continue
        a, s = _score_pair(pts, preds[f], g.astype(np.float64))
        ae.append(a); se.append(s)
    tm = np.asarray(times_ms, dtype=np.float64)
    return {
        "seq": sn, "n_frames": seq.num_frames,
        "add_vocap": round(vocap_official(np.asarray(ae)), 2),
        "adds_vocap": round(vocap_official(np.asarray(se)), 2),
        "step_mean_ms": round(float(tm.mean()), 3),
        "step_p95_ms": round(float(np.percentile(tm, 95)), 3),
        "miss_gt_33_33ms_pct": round(float(np.mean(tm > 33.333) * 100.0), 2),
        "tile_overflow_max": ovf,
        "tile_overflow_source": "gpu_bufs_readback",
        **telem,
    }


def _run_ymt(sn: str, cfg: V15Config, xf, rm, sam, *, paced: bool, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    sdir = Path(ROOT_YMT) / sn
    seq = YCBMultiTrackSequence(str(sdir), ROOT_MODELS)
    K_obj = len(seq.objects)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    H, W = rgbs[0].shape[:2]
    vis_in, vis_mk, init_f = {}, {}, {}
    for oid, obj in enumerate(seq.objects):
        vis_in[obj] = np.load(sorted((sdir / "is_obj_in_image_labels" / obj).glob("*.npy"))[0]).astype(bool)[:seq.num_frames]
        vis_mk[obj] = np.load(sorted((sdir / "is_mask_visible" / obj).glob("*.npy"))[0]).astype(bool)[:seq.num_frames]
        for f in range(seq.num_frames):
            m = seq.get_mask(f, obj)
            if m is not None and (m > 0).sum() >= 120:
                init_f[oid] = f; break

    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds = np.full((seq.num_frames, K_obj, 4, 4), np.nan, dtype=np.float64)
    Toffs, times_ms, ovf = {}, [], 0
    try:
        t0 = min(init_f.values())
        for oid, obj in enumerate(seq.objects):
            if init_f.get(oid) == t0:
                if trk.initialize_object(oid, rgbs[t0], deps[t0], seq.get_mask(t0, obj), frame_id=t0, init_sam2=True):
                    g0 = seq.get_gt_pose(t0, obj)
                    Toffs[oid] = np.asarray(g0, dtype=np.float64) if g0 is not None else np.eye(4)
                    preds[t0, oid] = Toffs[oid]
        for f in range(t0 + 1, seq.num_frames):
            for oid, obj in enumerate(seq.objects):
                if oid not in Toffs and init_f.get(oid) == f:
                    if trk.initialize_object(oid, rgbs[f], deps[f], seq.get_mask(f, obj), frame_id=f, init_sam2=True):
                        g0 = seq.get_gt_pose(f, obj)
                        Toffs[oid] = np.asarray(g0, dtype=np.float64) if g0 is not None else np.eye(4)
                        preds[f, oid] = Toffs[oid]
            ts = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1e3
            times_ms.append(dt)
            if paced and dt < 33.333:
                time.sleep((33.333 - dt) * 1e-3)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            for oid in Toffs:
                preds[f, oid] = np.asarray(poses[oid], dtype=np.float64) @ Toffs[oid]
        telem = {
            "verifier_calls": int(sum(trk.verifier_calls)),
            "verifier_accepts": int(sum(trk.verifier_accepts)),
            "verifier_kappa_finite": int(sum(trk.verifier_kappa_finite)),
            "roma_anchors": int(sum(trk.roma_anchors)),
            "stale_epoch_drops": int(sum(trk.async_stale_epoch_drops)),
            "async_roma_surface_rejects": int(sum(trk.async_roma_surface_rejects)),
        }
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    g_add_l, g_adds_l, o_add_l, o_adds_l = [], [], [], []
    for oid, obj in enumerate(seq.objects):
        pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
        ga, gs, oa, os_ = [], [], [], []
        for f in range(seq.num_frames):
            gt = seq.get_gt_pose(f, obj)
            if gt is None or not np.isfinite(gt).all():
                a, s = float("inf"), float("inf")
            else:
                a, s = _score_pair(pts, preds[f, oid], gt.astype(np.float64))
            ga.append(a); gs.append(s)
            if vis_in[obj][f] and vis_mk[obj][f]:
                oa.append(a); os_.append(s)
        g_add_l.append(vocap_official(np.asarray(ga))); g_adds_l.append(vocap_official(np.asarray(gs)))
        o_add_l.append(vocap_official(np.asarray(oa))); o_adds_l.append(vocap_official(np.asarray(os_)))
    tm = np.asarray(times_ms, dtype=np.float64)
    return {
        "seq": sn, "k_obj": K_obj, "n_frames": seq.num_frames,
        "add_vocap": round(float(np.mean(g_add_l)), 2),
        "adds_vocap": round(float(np.mean(g_adds_l)), 2),
        "obs_add_vocap": round(float(np.mean(o_add_l)), 2),
        "obs_adds_vocap": round(float(np.mean(o_adds_l)), 2),
        "per_track_grid_add": [round(x, 2) for x in g_add_l],
        "per_track_grid_adds": [round(x, 2) for x in g_adds_l],
        "per_track_obs_add": [round(x, 2) for x in o_add_l],
        "per_track_obs_adds": [round(x, 2) for x in o_adds_l],
        "step_mean_ms": round(float(tm.mean()), 3),
        "step_p95_ms": round(float(np.percentile(tm, 95)), 3),
        "miss_gt_33_33ms_pct": round(float(np.mean(tm > 33.333) * 100.0), 2),
        "tile_overflow_max": ovf,
        "tile_overflow_source": "gpu_bufs_readback",
        **telem,
    }


def _run_ho3d(sn: str, cfg: V15Config, xf, rm, sam, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    H, W = rgbs[0].shape[:2]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, 0)
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds = [np.eye(4, dtype=np.float64) for _ in range(seq.num_frames)]
    times_ms, ovf = [], 0
    try:
        assert trk.initialize_object(0, rgbs[0], deps[0], None, frame_id=0, init_sam2=True, bbox_xyxy=bb0)
        Toff = seq.gt_poses[0].astype(np.float64)
        preds[0] = Toff
        for f in range(1, seq.num_frames):
            ts = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - ts) * 1e3)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
    pts = np.asarray(seq.model_pts, dtype=np.float64)
    ae, se = [], []
    for f in range(seq.num_frames):
        g = seq.gt_poses[f]
        if g is None:
            continue
        a, s = _score_pair(pts, preds[f], g.astype(np.float64))
        ae.append(a); se.append(s)
    return {
        "seq": sn, "n_frames": seq.num_frames,
        "add_vocap": round(vocap_official(np.asarray(ae)), 2),
        "adds_vocap": round(vocap_official(np.asarray(se)), 2),
        "step_mean_ms": round(float(np.mean(times_ms)), 3),
        "tile_overflow_max": ovf,
    }


def _run_hope(ext_root: Path, use_mp: bool, wide_gates: bool, xf, rm, sam, *, isolated_k1: bool = False, seed: int = 2026) -> dict:
    hope_scenes_dir = ext_root / "hope_video" / "hope_video"
    mesh_dir = ext_root / "hope_video" / "meshes" / "eval"
    scene_rows = []
    ovf_all = 0
    for sd in sorted(p for p in hope_scenes_dir.iterdir() if p.is_dir()):
        seq = HopeVideoSequence(sd, load_images=True)
        obs0 = seq.get_frame_causal(0)
        rgb0, dep0, K = obs0["rgb"], obs0["depth_m"].astype(np.float32), obs0["K"]
        H, W = rgb0.shape[:2]
        gt0 = seq.get_gt_eval_only(0)
        meshes_m = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
        masks0 = render_zbuffer_masks_t0(gt0, meshes_m, K, H, W, obs_depth_m=dep0, depth_tol_m=0.05, min_pixels=200)
        chosen = sorted(masks0.keys(), key=lambda k: int(masks0[k].sum()), reverse=True)[:3]
        gts = {c: [seq.get_gt_eval_only(i).get(c) for i in range(seq.num_frames)] for c in chosen}
        objs = []
        ovf_s = 0
        if isolated_k1:
            for cls in chosen:
                configure_deterministic_runtime(seed=seed)
                cfg = V15Config(ablation_mode="A0", sync_events=True, use_motion_prior=use_mp, wide_motion_gates=wide_gates)
                trk = BayesSurfelV15Tracker(K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
                preds = [None] * seq.num_frames
                try:
                    ok = trk.initialize_object(0, rgb0, dep0, (masks0[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True)
                    Toff = np.asarray(gt0[cls], dtype=np.float64)
                    if ok:
                        preds[0] = Toff
                        for i in range(1, seq.num_frames):
                            o = seq.get_frame_causal(i)
                            poses, _ = trk.step(o["rgb"], o["depth_m"].astype(np.float32))
                            ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                            preds[i] = np.asarray(poses[0], dtype=np.float64) @ Toff
                finally:
                    trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
                ae, se = [], []
                verts = meshes_m[cls][0]
                for i, gi in enumerate(gts[cls]):
                    if gi is None or not np.isfinite(gi).all():
                        continue
                    a, s = _score_pair(verts, preds[i], gi)
                    ae.append(a); se.append(s)
                objs.append({"obj": cls, "add_vocap": round(vocap_official(np.asarray(ae)), 2), "adds_vocap": round(vocap_official(np.asarray(se)), 2)})
        else:
            configure_deterministic_runtime(seed=seed)
            cfg = V15Config(ablation_mode="A0", sync_events=True, use_motion_prior=use_mp, wide_motion_gates=wide_gates)
            trk = BayesSurfelV15Tracker(K, H, W, K_obj=len(chosen), cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds = np.full((seq.num_frames, len(chosen), 4, 4), np.nan, dtype=np.float64)
            Toffs = {}
            try:
                for oid, cls in enumerate(chosen):
                    if trk.initialize_object(oid, rgb0, dep0, (masks0[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True):
                        Toffs[oid] = np.asarray(gt0[cls], dtype=np.float64)
                        preds[0, oid] = Toffs[oid]
                for i in range(1, seq.num_frames):
                    o = seq.get_frame_causal(i)
                    poses, _ = trk.step(o["rgb"], o["depth_m"].astype(np.float32))
                    ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                    for oid in Toffs:
                        preds[i, oid] = np.asarray(poses[oid], dtype=np.float64) @ Toffs[oid]
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            for oid, cls in enumerate(chosen):
                ae, se = [], []
                verts = meshes_m[cls][0]
                for i, gi in enumerate(gts[cls]):
                    if gi is None or not np.isfinite(gi).all():
                        continue
                    a, s = _score_pair(verts, preds[i, oid], gi)
                    ae.append(a); se.append(s)
                objs.append({"obj": cls, "add_vocap": round(vocap_official(np.asarray(ae)), 2), "adds_vocap": round(vocap_official(np.asarray(se)), 2)})
        ovf_all = max(ovf_all, ovf_s)
        scene_rows.append({
            "scene": sd.name, "n_frames": seq.num_frames, "ovf_max": ovf_s,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2),
            "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2),
            "per_obj": objs,
        })
    cl = [r for r in scene_rows if r["scene"] in ("scene_0000", "scene_0001", "scene_0002")]
    cn = [r for r in scene_rows if r["scene"] not in ("scene_0000", "scene_0001", "scene_0002")]
    return {
        "use_motion_prior": use_mp, "wide_motion_gates": wide_gates, "isolated_k1": isolated_k1,
        "ovf_max": ovf_all,
        "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in scene_rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in scene_rows])), 2),
        "clutter_add": round(float(np.mean([r["mean_add_vocap"] for r in cl])), 2),
        "clutter_adds": round(float(np.mean([r["mean_adds_vocap"] for r in cl])), 2),
        "cleaner_add": round(float(np.mean([r["mean_add_vocap"] for r in cn])), 2),
        "cleaner_adds": round(float(np.mean([r["mean_adds_vocap"] for r in cn])), 2),
        "scenes": scene_rows,
    }


def _run_dexycb20(ext_root: Path, dex_sel: list[str], cfg_fn, xf, rm, sam, seed: int) -> dict:
    dex_root = ext_root / "dexycb_s1_836212060125"
    models_dir = dex_root / "models"
    K = _load_dexycb_K(dex_root / "calibration", "836212060125")
    id_to_name = {
        int(d.name.split("_")[0]): d.name
        for d in sorted(models_dir.iterdir())
        if d.is_dir() and "_" in d.name and d.name.split("_")[0].isdigit() and (d / "points.xyz").is_file()
    }
    rows, ovf_all = [], 0
    for rel in dex_sel:
        sd = dex_root / rel
        ycb_ids = [int(x) for x in yaml.safe_load((sd / "meta.yml").read_text())["ycb_ids"]]
        cam_dir = sd / "836212060125"
        seq = DexYCBOneViewSequence(cam_dir, K, load_images=True)
        lbl0 = np.load(cam_dir / "labels_000000.npz")
        seg0, pose0_all = lbl0["seg"], lbl0["pose_y"]
        cands = []
        for idx_m, yid in enumerate(ycb_ids):
            if yid not in id_to_name:
                continue
            p0 = pose0_all[idx_m]
            if not np.isfinite(p0).all() or np.linalg.norm(p0[:, 3]) < 1e-4:
                continue
            m0 = (seg0 == yid).astype(np.uint8)
            if int(m0.sum()) >= 150:
                cands.append((int(m0.sum()), idx_m, yid, id_to_name[yid], m0))
        cands.sort(reverse=True)
        chosen = cands[:3]
        if not chosen:
            continue
        configure_deterministic_runtime(seed=seed)
        trk = BayesSurfelV15Tracker(K, 480, 640, K_obj=len(chosen), cfg=cfg_fn(), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        preds = np.full((seq.num_frames, len(chosen), 4, 4), np.nan, dtype=np.float64)
        Toffs, ovf_s = {}, 0
        try:
            o0 = seq.get_frame_causal(0)
            for oid, (_, idx_m, _, _, m0) in enumerate(chosen):
                if trk.initialize_object(oid, o0["rgb"], o0["depth_m"].astype(np.float32), m0, frame_id=0, init_sam2=True):
                    g0 = np.eye(4, dtype=np.float64); g0[:3, :4] = pose0_all[idx_m]
                    Toffs[oid] = g0; preds[0, oid] = g0
            for i in range(1, seq.num_frames):
                oi = seq.get_frame_causal(i)
                poses, _ = trk.step(oi["rgb"], oi["depth_m"].astype(np.float32))
                ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                for oid in Toffs:
                    preds[i, oid] = np.asarray(poses[oid], dtype=np.float64) @ Toffs[oid]
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        ovf_all = max(ovf_all, ovf_s)
        oa, os_ = [], []
        for oid, (_, idx_m, _, name, _) in enumerate(chosen):
            pts = np.loadtxt(str(models_dir / name / "points.xyz"), dtype=np.float64).reshape(-1, 3)
            ae, se = [], []
            for i in range(seq.num_frames):
                p34 = np.load(cam_dir / f"labels_{i:06d}.npz")["pose_y"][idx_m]
                if not np.isfinite(p34).all() or np.linalg.norm(p34[:, 3]) < 1e-4:
                    continue
                g = np.eye(4, dtype=np.float64); g[:3, :4] = p34
                a, s = _score_pair(pts, preds[i, oid], g)
                ae.append(a); se.append(s)
            oa.append(vocap_official(np.asarray(ae))); os_.append(vocap_official(np.asarray(se)))
        rows.append({"seq": rel, "add": round(float(np.mean(oa)), 2), "adds": round(float(np.mean(os_)), 2), "ovf_max": ovf_s})
    return {
        "n_seqs": len(rows), "ovf_max": ovf_all,
        "mean_add_vocap": round(float(np.mean([r["add"] for r in rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["adds"] for r in rows])), 2),
        "seqs": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, required=True)
    ap.add_argument("--extra-models-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--stage", choices=["all", "bug_a", "bug_b", "regression"], default="all")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_before = _nvidia_smi()
    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    if args.stage in ("all", "bug_a"):
        print("=== BUG A: P3 MATCHED A8 + ROMA GATE INLINE VS PACED 30HZ ASYNC ===", flush=True)
        rows = []
        for kind, sn in [("EOAT", "bleach0"), ("EOAT", "cracker_box_reorient"), ("YMT", "008_pudding_box")]:
            ci = V15Config(ablation_mode="A8", sync_events=True, use_roma_surface_disp_gate=True, delta_post_m=0.018)
            ca = V15Config(ablation_mode="A8", sync_events=False, use_roma_surface_disp_gate=True, delta_post_m=0.018)
            if kind == "EOAT":
                ri = _run_eoat(sn, ci, xf, rm, sam, args.extra_models_dir, paced=False, seed=args.seed)
                ra = _run_eoat(sn, ca, xf, rm, sam, args.extra_models_dir, paced=True, seed=args.seed)
            else:
                ri = _run_ymt(sn, ci, xf, rm, sam, paced=False, seed=args.seed)
                ra = _run_ymt(sn, ca, xf, rm, sam, paced=True, seed=args.seed)
            da = round(ra["add_vocap"] - ri["add_vocap"], 2)
            ds = round(ra["adds_vocap"] - ri["adds_vocap"], 2)
            ok = bool(ra["step_p95_ms"] <= 33.33 and da >= -2.0 and ds >= -2.0 and ra["tile_overflow_max"] == 0)
            rows.append({"seq": sn, "dataset": kind, "inline": ri, "paced30_async": ra, "delta_add": da, "delta_adds": ds, "pass": ok})
            print(f"  [P3 {sn}] inl={ri['add_vocap']}/{ri['adds_vocap']}({ri['step_p95_ms']}ms) "
                  f"asy={ra['add_vocap']}/{ra['adds_vocap']}({ra['step_p95_ms']}ms, miss={ra['miss_gt_33_33ms_pct']}%) "
                  f"d={da:+.2f}/{ds:+.2f} ovf={ra['tile_overflow_max']} pass={ok}", flush=True)
        out_a = {
            "protocol": "Sprint 8.2 Bug A fixed P3 (A8 + roma_gate inline vs paced 30 Hz async)",
            "pass_count": sum(1 for r in rows if r["pass"]),
            "overall_pass": all(r["pass"] for r in rows),
            "gpu_before": gpu_before, "gpu_after": _nvidia_smi(),
            "sequences": rows,
        }
        (args.out_dir / "bug_a_p3_fixed.json").write_text(json.dumps(out_a, indent=2) + "\n")
        print(f"WROTE {args.out_dir / 'bug_a_p3_fixed.json'}", flush=True)

    if args.stage in ("all", "bug_b"):
        print("=== BUG B: HOPE-VIDEO 10/10 MOTION PRIOR & ADAPTIVE GATES ===", flush=True)
        b0 = _run_hope(args.ext_root, False, False, xf, rm, sam, isolated_k1=False, seed=args.seed)
        print(f"  [HOPE B0 baseline]  {b0['mean_add_vocap']}/{b0['mean_adds_vocap']} (clutter {b0['clutter_add']}/{b0['clutter_adds']}, cleaner {b0['cleaner_add']}/{b0['cleaner_adds']})", flush=True)
        b1 = _run_hope(args.ext_root, True, True, xf, rm, sam, isolated_k1=False, seed=args.seed)
        print(f"  [HOPE B1 mp+gates]  {b1['mean_add_vocap']}/{b1['mean_adds_vocap']} (clutter {b1['clutter_add']}/{b1['clutter_adds']}, cleaner {b1['cleaner_add']}/{b1['cleaner_adds']})", flush=True)
        b2 = _run_hope(args.ext_root, True, True, xf, rm, sam, isolated_k1=True, seed=args.seed)
        print(f"  [HOPE B2 K=1 mp+g]  {b2['mean_add_vocap']}/{b2['mean_adds_vocap']} (clutter {b2['clutter_add']}/{b2['clutter_adds']}, cleaner {b2['cleaner_add']}/{b2['cleaner_adds']})", flush=True)
        out_b = {
            "protocol": "Sprint 8.2 Bug B principled general fixes (score-guarded damped SE(3) motion prior + adaptive coarse dist_gate; zero dataset branches)",
            "B0_baseline": b0,
            "B1_motion_prior_wide_gates": b1,
            "B2_k1_motion_prior_wide_gates": b2,
            "delta_B1_minus_B0": [round(b1["mean_add_vocap"] - b0["mean_add_vocap"], 2), round(b1["mean_adds_vocap"] - b0["mean_adds_vocap"], 2)],
            "gpu_after": _nvidia_smi(),
        }
        (args.out_dir / "bug_b_hope_fixed.json").write_text(json.dumps(out_b, indent=2) + "\n")
        print(f"WROTE {args.out_dir / 'bug_b_hope_fixed.json'}", flush=True)

    if args.stage in ("all", "regression"):
        print("=== REAL-BENCHMARK NON-REGRESSION (EOAT All-9, YMT 11/11, HO3D 5-seq, DexYCB 20-seq) ===", flush=True)
        ho3d_sub = HO3D_SEQS[::3]  # 5 capture-diverse sequences
        dex_sel = json.loads(Path("results/phase2_wp7a/p2p_p1_dexycb_20.json").read_text())["selected_sequences"]
        reg = {}
        for tag, use_mp, wg in [("baseline", False, False), ("sprint8_fix", True, False)]:
            print(f"--- {tag} (mp={use_mp}, wg={wg}) ---", flush=True)
            eoat_r = [_run_eoat(sn, V15Config(ablation_mode="A0", sync_events=True, use_motion_prior=use_mp, wide_motion_gates=wg), xf, rm, sam, args.extra_models_dir, paced=False, seed=args.seed) for sn in EOAT_SEQS]
            ymt_r = [_run_ymt(sn, V15Config(ablation_mode="A0", sync_events=True, use_motion_prior=use_mp, wide_motion_gates=wg), xf, rm, sam, paced=False, seed=args.seed) for sn in YMT_SEQS]
            ho3d_r = [_run_ho3d(sn, V15Config(ablation_mode="A0", sync_events=True, use_motion_prior=use_mp, wide_motion_gates=wg), xf, rm, sam, args.seed) for sn in ho3d_sub]
            dex_r = _run_dexycb20(args.ext_root, dex_sel, lambda: V15Config(ablation_mode="A0", sync_events=True, use_motion_prior=use_mp, wide_motion_gates=wg), xf, rm, sam, args.seed)
            obs_add = [x for r in ymt_r for x in r["per_track_obs_add"]]
            obs_adds = [x for r in ymt_r for x in r["per_track_obs_adds"]]
            reg[tag] = {
                "EOAT_all9": {"add": round(float(np.mean([r["add_vocap"] for r in eoat_r])), 2), "adds": round(float(np.mean([r["adds_vocap"] for r in eoat_r])), 2), "ovf": max(r["tile_overflow_max"] for r in eoat_r), "seqs": eoat_r},
                "YMT_all11": {"grid_add": round(float(np.mean([r["add_vocap"] for r in ymt_r])), 2), "grid_adds": round(float(np.mean([r["adds_vocap"] for r in ymt_r])), 2), "obs_add": round(float(np.mean(obs_add)), 2), "obs_adds": round(float(np.mean(obs_adds)), 2), "ovf": max(r["tile_overflow_max"] for r in ymt_r), "seqs": ymt_r},
                "HO3D_5seq": {"add": round(float(np.mean([r["add_vocap"] for r in ho3d_r])), 2), "adds": round(float(np.mean([r["adds_vocap"] for r in ho3d_r])), 2), "ovf": max(r["tile_overflow_max"] for r in ho3d_r), "seqs": ho3d_r},
                "DexYCB_20seq": dex_r,
            }
            print(f"  [{tag}] EOAT={reg[tag]['EOAT_all9']['add']}/{reg[tag]['EOAT_all9']['adds']} "
                  f"YMT_obs={reg[tag]['YMT_all11']['obs_add']}/{reg[tag]['YMT_all11']['obs_adds']} "
                  f"HO3D={reg[tag]['HO3D_5seq']['add']}/{reg[tag]['HO3D_5seq']['adds']} "
                  f"Dex={dex_r['mean_add_vocap']}/{dex_r['mean_adds_vocap']}", flush=True)
        deltas = {
            "EOAT_all9_d_add": round(reg["sprint8_fix"]["EOAT_all9"]["add"] - reg["baseline"]["EOAT_all9"]["add"], 2),
            "EOAT_all9_d_adds": round(reg["sprint8_fix"]["EOAT_all9"]["adds"] - reg["baseline"]["EOAT_all9"]["adds"], 2),
            "YMT_obs_d_add": round(reg["sprint8_fix"]["YMT_all11"]["obs_add"] - reg["baseline"]["YMT_all11"]["obs_add"], 2),
            "YMT_obs_d_adds": round(reg["sprint8_fix"]["YMT_all11"]["obs_adds"] - reg["baseline"]["YMT_all11"]["obs_adds"], 2),
            "HO3D_5seq_d_add": round(reg["sprint8_fix"]["HO3D_5seq"]["add"] - reg["baseline"]["HO3D_5seq"]["add"], 2),
            "HO3D_5seq_d_adds": round(reg["sprint8_fix"]["HO3D_5seq"]["adds"] - reg["baseline"]["HO3D_5seq"]["adds"], 2),
            "DexYCB_20seq_d_add": round(reg["sprint8_fix"]["DexYCB_20seq"]["mean_add_vocap"] - reg["baseline"]["DexYCB_20seq"]["mean_add_vocap"], 2),
            "DexYCB_20seq_d_adds": round(reg["sprint8_fix"]["DexYCB_20seq"]["mean_adds_vocap"] - reg["baseline"]["DexYCB_20seq"]["mean_adds_vocap"], 2),
        }
        reg["deltas_fix_minus_baseline"] = deltas
        reg["non_regression_le_1pp_all"] = all(v >= -1.0 for v in deltas.values())
        reg["gpu_after"] = _nvidia_smi()
        (args.out_dir / "regression_check_real.json").write_text(json.dumps(reg, indent=2) + "\n")
        print(f"WROTE {args.out_dir / 'regression_check_real.json'}", flush=True)


if __name__ == "__main__":
    main()
