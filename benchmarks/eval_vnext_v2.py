"""BayesSurfel-vNext Sprint 2 (V2) Evaluation Harness:
  determinism : Bit-exact determinism check (warn_only=False) on pudding_200f 2x + HOPE scene_0003 2x
  hard_suite  : Full Hard-Dynamic Suite V2 A0 (DexYCB20, HOPE10, HO3D4, YMT3, EOAT3 inline & async30)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import load_official_model_points
from benchmarks.eval_v15_all33_frozen import ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT, ho3d_frame0_bbox_from_gt3d
from benchmarks.eval_vnext_hard_suite import EOAT_HARD3, HO3D_HARD4, YMT_HARD3, _load_dexycb_K, _nvidia_smi, _select_dexycb_grasped20, _traj_metrics


def _pose_hash_bytes(poses_list: list[list[np.ndarray]]) -> str:
    h = hashlib.sha256()
    for fp in poses_list:
        for p in fp:
            h.update(np.ascontiguousarray(p, dtype=np.float32).tobytes())
    return h.hexdigest()


def run_determinism(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime

    torch.use_deterministic_algorithms(True, warn_only=False)
    results = {}

    seq_p = YCBMultiTrackSequence(f"{ROOT_YMT}/008_pudding_box", ROOT_MODELS)
    n_p = min(200, seq_p.num_frames)
    rgbs_p = [seq_p.get_rgb(f) for f in range(n_p)]; deps_p = [seq_p.get_depth(f) for f in range(n_p)]
    hashes_p, ovf_p = [], 0
    for _ in range(2):
        configure_deterministic_runtime(seed=args.seed)
        torch.use_deterministic_algorithms(True, warn_only=False)
        trk = BayesSurfelV15Tracker(seq_p.K, rgbs_p[0].shape[0], rgbs_p[0].shape[1], K_obj=len(seq_p.objects), cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v2=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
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

    sd = args.ext_root / "hope_video" / "hope_video" / "scene_0003"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    seq_h = HopeVideoSequence(sd, load_images=True)
    o0 = seq_h.get_frame_causal(0); gt0 = seq_h.get_gt_eval_only(0)
    meshes = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
    m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
    chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
    hashes_h, ovf_h = [], 0
    for _ in range(2):
        configure_deterministic_runtime(seed=args.seed)
        torch.use_deterministic_algorithms(True, warn_only=False)
        trk = BayesSurfelV15Tracker(o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen), cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v2=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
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
        "protocol": "BayesSurfel-vNext V2 Bit-Determinism Suite (warn_only=False)",
        "seed": args.seed,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "all_bit_exact": all(v["bit_exact"] for v in results.values()),
        "ovf_max": max(v["ovf_max"] for v in results.values()),
        "cases": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"DETERMINISM_V2: {out}", flush=True)


def run_hard_suite(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()

    # 1. DexYCB S1 grasped-only 20 (V2 A0)
    print("=== [1/5] DexYCB S1 GRASPED-ONLY 20 (V2 A0) ===", flush=True)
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
        trk = BayesSurfelV15Tracker(K_d, 480, 640, K_obj=1, cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v2=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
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
    print(f"  [DexYCB V2 A0] {dex_out['mean_add_vocap']}/{dex_out['mean_adds_vocap']} ms={dex_out['step_mean_ms']}/{dex_out['step_p95_ms']} ovf={ovf_d}", flush=True)

    # 2. HOPE-Video 10/10 (V2 A0)
    print("=== [2/5] HOPE-Video 10/10 (V2 A0) ===", flush=True)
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
        trk = BayesSurfelV15Tracker(o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen), cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v2=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        preds = [[None] * len(chosen) for _ in range(seq.num_frames)]
        ovf_s, Toffs, tm, kfs_end, clamps = 0, {}, [], [], []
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
            kfs_end = [len(b.kfs) for b in trk._v2_kf_banks if b is not None]
            clamps = list(trk._v2_weak_clamps)
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        ovf_h = max(ovf_h, ovf_s); tm_h.extend(tm)
        objs = [{"obj": cls, **_traj_metrics(meshes[cls][0], [preds[f][oi] for f in range(seq.num_frames)], [seq.get_gt_eval_only(f).get(cls) for f in range(seq.num_frames)])} for oi, cls in enumerate(chosen)]
        r = {"scene": sd.name, "n_frames": seq.num_frames, "ovf_max": ovf_s, "v2_kfs": kfs_end, "weak_clamps": clamps, "step_mean_ms": round(float(np.mean(tm)), 2), "step_p95_ms": round(float(np.percentile(tm, 95)), 2), "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2), "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2), "per_obj": objs}
        hope_rows.append(r)
        print(f"    [{sd.name}] {r['mean_add_vocap']}/{r['mean_adds_vocap']} kfs={kfs_end} clamps={clamps} ms={r['step_mean_ms']}/{r['step_p95_ms']}", flush=True)
    hope_out = {
        "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in hope_rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in hope_rows])), 2),
        "ovf_max": ovf_h, "step_mean_ms": round(float(np.mean(tm_h)), 2), "step_p95_ms": round(float(np.percentile(tm_h, 95)), 2),
        "scenes": hope_rows,
    }
    print(f"  [HOPE V2 A0] {hope_out['mean_add_vocap']}/{hope_out['mean_adds_vocap']} ms={hope_out['step_mean_ms']}/{hope_out['step_p95_ms']} ovf={ovf_h}", flush=True)

    # 3. HO3D hard 4 (V2 A0)
    print("=== [3/5] HO3D hard 4 (V2 A0) ===", flush=True)
    ho3d_rows, ovf_ho, tm_ho = [], 0, []
    for sn in HO3D_HARD4:
        seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, 0)
        configure_deterministic_runtime(seed=args.seed)
        trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v2=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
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
        r = {"seq": sn, "n_frames": seq.num_frames, **met, "ovf_max": ovf_s, "step_mean_ms": round(float(np.mean(tm)), 2), "step_p95_ms": round(float(np.percentile(tm, 95)), 2)}
        ho3d_rows.append(r)
        print(f"    [{sn}] {r['add_vocap']}/{r['adds_vocap']} ms={r['step_mean_ms']}/{r['step_p95_ms']}", flush=True)
    ho3d_out = {
        "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in ho3d_rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in ho3d_rows])), 2),
        "ovf_max": ovf_ho, "step_mean_ms": round(float(np.mean(tm_ho)), 2), "step_p95_ms": round(float(np.percentile(tm_ho, 95)), 2),
        "sequences": ho3d_rows,
    }
    print(f"  [HO3D V2 A0] {ho3d_out['mean_add_vocap']}/{ho3d_out['mean_adds_vocap']} ovf={ovf_ho}", flush=True)

    # 4. YMT hard 3 (V2 A0)
    print("=== [4/5] YMT hard 3 (V2 A0) ===", flush=True)
    ymt_rows, ovf_y, tm_y = [], 0, []
    for sn in YMT_HARD3:
        seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        configure_deterministic_runtime(seed=args.seed)
        trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=len(seq.objects), cfg=V15Config(ablation_mode="A0", sync_events=True, use_vnext_v2=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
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
        r = {"seq": sn, "n_frames": seq.num_frames, "K": len(seq.objects), "ovf_max": ovf_s, "step_mean_ms": round(float(np.mean(tm)), 2), "step_p95_ms": round(float(np.percentile(tm, 95)), 2), "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2), "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2), "per_obj": objs}
        ymt_rows.append(r)
        print(f"    [{sn}] {r['mean_add_vocap']}/{r['mean_adds_vocap']} ms={r['step_mean_ms']}/{r['step_p95_ms']}", flush=True)
    ymt_out = {
        "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in ymt_rows])), 2),
        "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in ymt_rows])), 2),
        "ovf_max": ovf_y, "step_mean_ms": round(float(np.mean(tm_y)), 2), "step_p95_ms": round(float(np.percentile(tm_y, 95)), 2),
        "sequences": ymt_rows,
    }
    print(f"  [YMT V2 A0] {ymt_out['mean_add_vocap']}/{ymt_out['mean_adds_vocap']} ovf={ovf_y}", flush=True)

    # 5. EOAT hard 3 (V2 A0 inline & async30)
    print("=== [5/5] EOAT hard 3 (V2 A0 inline & async30) ===", flush=True)
    eoat_out = {}
    for tag, sync_ev, paced in [("V2_A0_inline", True, False), ("V2_A0_async30", False, True)]:
        rows, ovf_m, tm_a = [], 0, []
        for sn in EOAT_HARD3:
            seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=args.extra_models_dir)
            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode="A0", sync_events=sync_ev, use_vnext_v2=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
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
        "protocol": "BayesSurfel-vNext Sprint 2 (V2) Hard-Dynamic Suite (A0, zero post-t0 GT)",
        "seed": args.seed,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dexycb_grasped_only_20": {"V2_A0": dex_out},
        "hope_video_all10": {"V2_A0": hope_out},
        "ho3d_hard4": {"V2_A0": ho3d_out},
        "ymt_hard3": {"V2_A0": ymt_out},
        "eoat_hard3": eoat_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)


def main() -> None:
    _def_ext = os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6")
    _def_extra = os.environ.get("BAYESSURFEL_EXTRA_MODELS") or ""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["determinism", "hard_suite"], required=True)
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

    if args.stage == "determinism":
        run_determinism(args, xf, rm, sam)
    elif args.stage == "hard_suite":
        run_hard_suite(args, xf, rm, sam)


if __name__ == "__main__":
    main()
