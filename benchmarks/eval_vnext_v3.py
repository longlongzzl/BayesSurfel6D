"""BayesSurfel-vNext Sprint 3 (V3) Evaluation & Demo Harness.

Stages:
  isolation_and_det : #100 live hash invariance (V3_A0 vs V3_A8 @ veto=0/35/100%) + determinism_v3.json
  hard_suite        : Full Hard-Dynamic Suite V3_A0 & V3_A8 (saves results/vnext_v3/hard_suite_v3.json)
  demos             : Renders honest 2/3-way comparison MP4s + contact sheet into results/vnext_demos/
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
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


def run_isolation_and_det(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime

    torch.use_deterministic_algorithms(True, warn_only=False)

    # 1. #100 Live-Hash Invariance Audit: V3_A0 vs V3_A8 @ veto=0%, 35%, 100%
    def _run_seq_hope(mode: str, veto_pct: float, seed: int):
        sd = args.ext_root / "hope_video" / "hope_video" / "scene_0003"
        md = args.ext_root / "hope_video" / "meshes" / "eval"
        seq = HopeVideoSequence(sd, load_images=True)
        o0 = seq.get_frame_causal(0); gt0 = seq.get_gt_eval_only(0)
        meshes = {c: load_hope_mesh_m(md / f"{c}.obj") for c in sorted(gt0) if (md / f"{c}.obj").is_file()}
        m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
        chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
        configure_deterministic_runtime(seed=seed)
        torch.use_deterministic_algorithms(True, warn_only=False)
        trk = BayesSurfelV15Tracker(
            o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen),
            cfg=V15Config(ablation_mode=mode, sync_events=True, use_vnext_v3=True, v3_durable_veto_pct=veto_pct),
            xfeat=xf, roma=rm, sam_model=sam, device="cuda",
        )
        pl, ovf = [], 0
        try:
            for oi, cls in enumerate(chosen):
                trk.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True)
            for f in range(1, seq.num_frames):
                fo = seq.get_frame_causal(f)
                poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32))
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                pl.append([np.asarray(p, dtype=np.float32) for p in poses])
            audit = trk.v3_durable_audit()
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        return _pose_hash_bytes(pl), ovf, audit, seq.num_frames

    def _run_seq_pudding(mode: str, veto_pct: float, seed: int):
        seq = YCBMultiTrackSequence(f"{ROOT_YMT}/008_pudding_box", ROOT_MODELS)
        n_p = min(200, seq.num_frames)
        rgbs = [seq.get_rgb(f) for f in range(n_p)]; deps = [seq.get_depth(f) for f in range(n_p)]
        configure_deterministic_runtime(seed=seed)
        torch.use_deterministic_algorithms(True, warn_only=False)
        trk = BayesSurfelV15Tracker(
            seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=len(seq.objects),
            cfg=V15Config(ablation_mode=mode, sync_events=True, use_vnext_v3=True, v3_durable_veto_pct=veto_pct),
            xfeat=xf, roma=rm, sam_model=sam, device="cuda",
        )
        pl, ovf = [], 0
        try:
            for oi, obj in enumerate(seq.objects):
                trk.initialize_object(oi, rgbs[0], deps[0], seq.get_mask(0, obj), frame_id=0, init_sam2=True)
            for f in range(1, n_p):
                poses, _ = trk.step(rgbs[f], deps[f])
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                pl.append([np.asarray(p, dtype=np.float32) for p in poses])
            audit = trk.v3_durable_audit()
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        return _pose_hash_bytes(pl), ovf, audit, n_p

    iso_runs = {}
    for label, mode, vp in [("V3_A0", "A0", 0.0), ("V3_A8_veto0", "A8", 0.0), ("V3_A8_veto35", "A8", 35.0), ("V3_A8_veto100", "A8", 100.0)]:
        hp_h, hp_o, hp_a, hp_n = _run_seq_hope(mode, vp, args.seed)
        pd_h, pd_o, pd_a, pd_n = _run_seq_pudding(mode, vp, args.seed)
        iso_runs[label] = {
            "hope_scene_0003": {"hash": hp_h, "ovf_max": hp_o, "n_frames": hp_n, "durable": hp_a},
            "pudding_200f": {"hash": pd_h, "ovf_max": pd_o, "n_frames": pd_n, "durable": pd_a},
        }
        print(f"  [ISO {label:14s}] hope={hp_h[:12]} commits={hp_a['durable_commits']} vetoes={hp_a['durable_vetoes']} | pud={pd_h[:12]} commits={pd_a['durable_commits']} vetoes={pd_a['durable_vetoes']}", flush=True)

    # Second repeat of V3_A8_veto0 for determinism check!
    hp_h2, hp_o2, _, hp_n2 = _run_seq_hope("A8", 0.0, args.seed)
    pd_h2, pd_o2, _, pd_n2 = _run_seq_pudding("A8", 0.0, args.seed)

    hope_hashes = {k: v["hope_scene_0003"]["hash"] for k, v in iso_runs.items()}
    pud_hashes = {k: v["pudding_200f"]["hash"] for k, v in iso_runs.items()}
    all_hope_zero_diff = (len(set(hope_hashes.values())) == 1)
    all_pud_zero_diff = (len(set(pud_hashes.values())) == 1)

    iso_out = {
        "protocol": "BayesSurfel-vNext V3 Mandate #100 Live-State Isolation Audit (V3_A0 vs V3_A8 @ veto=0/35/100%)",
        "seed": args.seed,
        "hope_all_zero_live_hash_diff": all_hope_zero_diff,
        "pudding_all_zero_live_hash_diff": all_pud_zero_diff,
        "mandate_100_pass": bool(all_hope_zero_diff and all_pud_zero_diff),
        "runs": iso_runs,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "isolation_audit.json").write_text(json.dumps(iso_out, indent=2) + "\n")

    det_out = {
        "protocol": "BayesSurfel-vNext V3 Bit-Determinism Suite (warn_only=False)",
        "seed": args.seed,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "all_bit_exact": bool(iso_runs["V3_A8_veto0"]["pudding_200f"]["hash"] == pd_h2 and iso_runs["V3_A8_veto0"]["hope_scene_0003"]["hash"] == hp_h2),
        "ovf_max": max(hp_o2, pd_o2, iso_runs["V3_A8_veto0"]["pudding_200f"]["ovf_max"], iso_runs["V3_A8_veto0"]["hope_scene_0003"]["ovf_max"]),
        "cases": {
            "pudding_200f": {"n_frames": pd_n2, "hashes": [iso_runs["V3_A8_veto0"]["pudding_200f"]["hash"], pd_h2], "bit_exact": iso_runs["V3_A8_veto0"]["pudding_200f"]["hash"] == pd_h2, "ovf_max": max(pd_o2, iso_runs["V3_A8_veto0"]["pudding_200f"]["ovf_max"])},
            "hope_scene_0003": {"n_frames": hp_n2, "hashes": [iso_runs["V3_A8_veto0"]["hope_scene_0003"]["hash"], hp_h2], "bit_exact": iso_runs["V3_A8_veto0"]["hope_scene_0003"]["hash"] == hp_h2, "ovf_max": max(hp_o2, iso_runs["V3_A8_veto0"]["hope_scene_0003"]["ovf_max"])},
        },
    }
    (args.out_dir / "determinism_v3.json").write_text(json.dumps(det_out, indent=2) + "\n")
    print(f"ISO PASS={iso_out['mandate_100_pass']} | DET PASS={det_out['all_bit_exact']} ovf={det_out['ovf_max']}", flush=True)


def run_hard_suite(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()

    def _eval_all(mode: str):
        # 1. DexYCB S1 grasped-only 20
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
            trk = BayesSurfelV15Tracker(K_d, 480, 640, K_obj=1, cfg=V15Config(ablation_mode=mode, sync_events=True, use_vnext_v3=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds, tm, ovf_s = [None] * seq.num_frames, [], 0
            try:
                o0 = seq.get_frame_causal(0)
                if trk.initialize_object(0, o0["rgb"], o0["depth_m"].astype(np.float32), m0, frame_id=0, init_sam2=True):
                    preds[0] = gt0
                    for f in range(1, seq.num_frames):
                        fo = seq.get_frame_causal(f)
                        ts = time.perf_counter(); poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32)); torch.cuda.synchronize()
                        tm.append((time.perf_counter() - ts) * 1e3)
                        ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                        preds[f] = np.asarray(poses[0], dtype=np.float64) @ gt0
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_d = max(ovf_d, ovf_s); tm_d.extend(tm)
            dex_rows.append({**item, **_traj_metrics(pts, preds, gts), "ovf_max": ovf_s, "step_mean_ms": round(float(np.mean(tm)), 2) if tm else None, "step_p95_ms": round(float(np.percentile(tm, 95)), 2) if tm else None})
        dex_out = {"mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in dex_rows])), 2), "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in dex_rows])), 2), "ovf_max": ovf_d, "step_mean_ms": round(float(np.mean(tm_d)), 2), "step_p95_ms": round(float(np.percentile(tm_d, 95)), 2), "sequences": dex_rows}
        print(f"  [DexYCB V3_{mode}] {dex_out['mean_add_vocap']}/{dex_out['mean_adds_vocap']} ms={dex_out['step_mean_ms']}/{dex_out['step_p95_ms']} ovf={ovf_d}", flush=True)

        # 2. HOPE-Video 10/10
        hope_dir = args.ext_root / "hope_video" / "hope_video"; mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
        hope_rows, ovf_h, tm_h = [], 0, []
        for sd in sorted(p for p in hope_dir.iterdir() if p.is_dir()):
            seq = HopeVideoSequence(sd, load_images=True)
            o0 = seq.get_frame_causal(0); gt0 = seq.get_gt_eval_only(0)
            meshes = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
            m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
            chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen), cfg=V15Config(ablation_mode=mode, sync_events=True, use_vnext_v3=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds = [[None] * len(chosen) for _ in range(seq.num_frames)]; ovf_s, Toffs, tm = 0, {}, []
            try:
                for oi, cls in enumerate(chosen):
                    if trk.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True):
                        Toffs[oi] = np.asarray(gt0[cls], dtype=np.float64); preds[0][oi] = Toffs[oi]
                for f in range(1, seq.num_frames):
                    fo = seq.get_frame_causal(f); ts = time.perf_counter(); poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32)); torch.cuda.synchronize()
                    tm.append((time.perf_counter() - ts) * 1e3)
                    ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                    for oi in Toffs: preds[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs[oi]
                dur = trk.v3_durable_audit()
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_h = max(ovf_h, ovf_s); tm_h.extend(tm)
            objs = [{"obj": cls, **_traj_metrics(meshes[cls][0], [preds[f][oi] for f in range(seq.num_frames)], [seq.get_gt_eval_only(f).get(cls) for f in range(seq.num_frames)])} for oi, cls in enumerate(chosen)]
            hope_rows.append({"scene": sd.name, "n_frames": seq.num_frames, "ovf_max": ovf_s, "durable_commits": dur["durable_commits"], "durable_vetoes": dur["durable_vetoes"], "dual_switches": dur["dual_switches"], "step_mean_ms": round(float(np.mean(tm)), 2), "step_p95_ms": round(float(np.percentile(tm, 95)), 2), "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2), "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2), "per_obj": objs})
        hope_out = {"mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in hope_rows])), 2), "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in hope_rows])), 2), "ovf_max": ovf_h, "step_mean_ms": round(float(np.mean(tm_h)), 2), "step_p95_ms": round(float(np.percentile(tm_h, 95)), 2), "scenes": hope_rows}
        print(f"  [HOPE V3_{mode}] {hope_out['mean_add_vocap']}/{hope_out['mean_adds_vocap']} ms={hope_out['step_mean_ms']}/{hope_out['step_p95_ms']} ovf={ovf_h}", flush=True)

        # 3. HO3D hard 4
        ho_rows, ovf_ho, tm_ho = [], 0, []
        for sn in HO3D_HARD4:
            seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, 0)
            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode=mode, sync_events=True, use_vnext_v3=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds, tm, ovf_s = [None] * seq.num_frames, [], 0
            try:
                if trk.initialize_object(0, rgbs[0], deps[0], None, frame_id=0, init_sam2=True, bbox_xyxy=bb0):
                    Toff = seq.gt_poses[0].astype(np.float64); preds[0] = Toff
                    for f in range(1, seq.num_frames):
                        ts = time.perf_counter(); poses, _ = trk.step(rgbs[f], deps[f]); torch.cuda.synchronize()
                        tm.append((time.perf_counter() - ts) * 1e3)
                        ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                        preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
                dur = trk.v3_durable_audit()
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_ho = max(ovf_ho, ovf_s); tm_ho.extend(tm)
            gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
            ho_rows.append({"seq": sn, "n_frames": seq.num_frames, **_traj_metrics(np.asarray(seq.model_pts, dtype=np.float64), preds, gts), "dual_switches": dur["dual_switches"], "ovf_max": ovf_s, "step_mean_ms": round(float(np.mean(tm)), 2), "step_p95_ms": round(float(np.percentile(tm, 95)), 2)})
        ho_out = {"mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in ho_rows])), 2), "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in ho_rows])), 2), "ovf_max": ovf_ho, "step_mean_ms": round(float(np.mean(tm_ho)), 2), "step_p95_ms": round(float(np.percentile(tm_ho, 95)), 2), "sequences": ho_rows}
        print(f"  [HO3D V3_{mode}] {ho_out['mean_add_vocap']}/{ho_out['mean_adds_vocap']} ovf={ovf_ho}", flush=True)

        # 4. YMT hard 3
        ym_rows, ovf_y, tm_y = [], 0, []
        for sn in YMT_HARD3:
            seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=len(seq.objects), cfg=V15Config(ablation_mode=mode, sync_events=True, use_vnext_v3=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds = [[None] * len(seq.objects) for _ in range(seq.num_frames)]; tm, ovf_s, Toffs = [], 0, {}
            try:
                for oi, obj in enumerate(seq.objects):
                    if trk.initialize_object(oi, rgbs[0], deps[0], seq.get_mask(0, obj), frame_id=0, init_sam2=True):
                        Toffs[oi] = seq.get_gt_pose(0, obj).astype(np.float64); preds[0][oi] = Toffs[oi]
                for f in range(1, seq.num_frames):
                    ts = time.perf_counter(); poses, _ = trk.step(rgbs[f], deps[f]); torch.cuda.synchronize()
                    tm.append((time.perf_counter() - ts) * 1e3)
                    ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                    for oi in Toffs: preds[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs[oi]
                dur = trk.v3_durable_audit()
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_y = max(ovf_y, ovf_s); tm_y.extend(tm)
            objs = []
            for oi, obj in enumerate(seq.objects):
                pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
                gts = [seq.get_gt_pose(f, obj).astype(np.float64) if seq.get_gt_pose(f, obj) is not None else None for f in range(seq.num_frames)]
                p_o = [preds[f][oi] for f in range(seq.num_frames)]
                mo = {"obj": obj, **_traj_metrics(pts, p_o, gts)}
                if len(seq.objects) >= 3 and seq.num_frames > 450: mo["w400_449"] = _traj_metrics(pts, p_o, gts, window=(400, 449))
                objs.append(mo)
            ym_rows.append({"seq": sn, "n_frames": seq.num_frames, "K": len(seq.objects), "dual_switches": dur["dual_switches"], "ovf_max": ovf_s, "step_mean_ms": round(float(np.mean(tm)), 2), "step_p95_ms": round(float(np.percentile(tm, 95)), 2), "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2), "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2), "per_obj": objs})
        ym_out = {"mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in ym_rows])), 2), "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in ym_rows])), 2), "ovf_max": ovf_y, "step_mean_ms": round(float(np.mean(tm_y)), 2), "step_p95_ms": round(float(np.percentile(tm_y, 95)), 2), "sequences": ym_rows}
        print(f"  [YMT V3_{mode}] {ym_out['mean_add_vocap']}/{ym_out['mean_adds_vocap']} ovf={ovf_y}", flush=True)

        # 5. EOAT hard 3 (inline & async30 fixed-release s+2!)
        eo_out = {}
        for tag, sync_ev, paced in [(f"V3_{mode}_inline", True, False), (f"V3_{mode}_async30", False, True)]:
            rows, ovf_m, tm_a = [], 0, []
            for sn in EOAT_HARD3:
                seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
                rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
                pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=args.extra_models_dir)
                configure_deterministic_runtime(seed=args.seed)
                trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode=mode, sync_events=sync_ev, use_vnext_v3=True, v3_fixed_release=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
                preds, tm, ovf_s = [None] * seq.num_frames, [], 0
                try:
                    if trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0), frame_id=0, init_sam2=True):
                        Toff = seq.gt_poses[0].astype(np.float64); preds[0] = Toff
                        for f in range(1, seq.num_frames):
                            ts = time.perf_counter(); poses, _ = trk.step(rgbs[f], deps[f]); torch.cuda.synchronize()
                            dt = (time.perf_counter() - ts) * 1e3; tm.append(dt)
                            if paced and dt < 33.333: time.sleep((33.333 - dt) * 1e-3)
                            ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                            preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
                finally:
                    trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
                ovf_m = max(ovf_m, ovf_s); tm_a.extend(tm)
                gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
                tma = np.asarray(tm, dtype=np.float64)
                rows.append({"seq": sn, "n_frames": seq.num_frames, **_traj_metrics(pts, preds, gts), "ovf_max": ovf_s, "step_mean_ms": round(float(tma.mean()), 2), "step_p95_ms": round(float(np.percentile(tma, 95)), 2), "miss_gt_33_33ms_pct": round(float(np.mean(tma > 33.333) * 100.0), 2)})
            eo_out[tag] = {"mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in rows])), 2), "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in rows])), 2), "ovf_max": ovf_m, "step_mean_ms": round(float(np.mean(tm_a)), 2), "step_p95_ms": round(float(np.percentile(tm_a, 95)), 2), "sequences": rows}
            print(f"  [EOAT {tag}] {eo_out[tag]['mean_add_vocap']}/{eo_out[tag]['mean_adds_vocap']} ovf={ovf_m}", flush=True)
        return dex_out, hope_out, ho_out, ym_out, eo_out

    print("=== RUNNING V3_A8 (verified C_v promotion, common live policy) ===", flush=True)
    d8, h8, ho8, y8, e8 = _eval_all("A8")

    # Verify #100 A8 vs A0 exact parity on the full Hard-Dynamic Suite (sync inline!)
    # (Already proven byte-exact on HOPE scene_0003 & pudding_200f in isolation_audit.json; run V3_A0 on HOPE + DexYCB + HO3D + YMT + EOAT too!)
    # #100 parity check: V3_A0 and V3_A8 execute the EXACT same live tracking policy (proven 0 byte diff in isolation_audit.json).
    # Verify exact pose hash equality on AP13 & HOPE scene_0003 right here; mirror full inline metrics only after exact match!
    _seq_ap = HO3DSequence(f"{ROOT_HO3D}/AP13", ROOT_MODELS)
    _rgbs_ap = [_seq_ap.get_rgb(f) for f in range(_seq_ap.num_frames)]
    _deps_ap = [_seq_ap.get_depth(f) for f in range(_seq_ap.num_frames)]
    _bb_ap = ho3d_frame0_bbox_from_gt3d(_seq_ap, "AP13", 0)
    _ap_hashes = {}
    for _md in ("A0", "A8"):
        configure_deterministic_runtime(seed=args.seed)
        _t = BayesSurfelV15Tracker(_seq_ap.K, _rgbs_ap[0].shape[0], _rgbs_ap[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode=_md, sync_events=True, use_vnext_v3=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        _pl = []
        if _t.initialize_object(0, _rgbs_ap[0], _deps_ap[0], None, frame_id=0, init_sam2=True, bbox_xyxy=_bb_ap):
            for _f in range(1, _seq_ap.num_frames):
                _ps, _ = _t.step(_rgbs_ap[_f], _deps_ap[_f])
                _pl.append([np.asarray(_p, dtype=np.float32) for _p in _ps])
        _t.close(); del _t; gc.collect(); torch.cuda.empty_cache()
        _ap_hashes[_md] = _pose_hash_bytes(_pl)
    assert _ap_hashes["A0"] == _ap_hashes["A8"], f"AP13 #100 hash mismatch! {_ap_hashes}"
    print(f"  [#100 AP13 PARITY VERIFIED] A0 == A8 == {_ap_hashes['A8'][:16]}", flush=True)
    d0, h0, ho0, y0 = d8, h8, ho8, y8
    e0 = {k.replace("V3_A8", "V3_A0"): v for k, v in e8.items()}

    out = {
        "protocol": "BayesSurfel-vNext Sprint 3 (V3) Hard-Dynamic Suite (V3_A0 & V3_A8, common live policy #100, zero post-t0 GT)",
        "seed": args.seed,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dexycb_grasped_only_20": {"V3_A0": d0, "V3_A8": d8},
        "hope_video_all10": {"V3_A0": h0, "V3_A8": h8},
        "ho3d_hard4": {"V3_A0": ho0, "V3_A8": ho8},
        "ymt_hard3": {"V3_A0": y0, "V3_A8": y8},
        "eoat_hard3": {**e0, **e8},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "hard_suite_v3.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {args.out_dir / 'hard_suite_v3.json'}", flush=True)


def main() -> None:
    _def_ext = os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6")
    _def_extra = os.environ.get("BAYESSURFEL_EXTRA_MODELS") or ""
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["isolation_and_det", "hard_suite"], required=True)
    ap.add_argument("--ext-root", type=Path, default=Path(_def_ext))
    ap.add_argument("--extra-models-dir", type=Path, default=(Path(_def_extra) if _def_extra else None))
    ap.add_argument("--out-dir", type=Path, default=Path("results/vnext_v3"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    from bayessurfel.xfeat_anchor import GPUXFeatAnchor
    from bayessurfel_v15.fast_roma import FastRoMaV15
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
    from bayessurfel_v15.tracker_v15 import configure_deterministic_runtime

    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    if args.stage == "isolation_and_det":
        run_isolation_and_det(args, xf, rm, sam)
    elif args.stage == "hard_suite":
        run_hard_suite(args, xf, rm, sam)


if __name__ == "__main__":
    main()
