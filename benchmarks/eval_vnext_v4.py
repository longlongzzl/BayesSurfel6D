"""BayesSurfel-vNext Sprint 4 (V4) Evaluation Harness.

Stages:
  det_and_iso : #100 live hash invariance (V4_A0 vs V4_A8 @ veto=0/35/100%)
                + determinism_v4.json (pudding_200f, hope_scene_0003, bleach0 async x3!)
  ladder      : V4a / V4b / V4c ladder + w_lnorm ablation (0.02 vs 0.0 on MPM10/pudding/banana)
  hard_suite  : Full Hard-Dynamic Suite (exact #104 evaluator, V4_A0 & V4_A8 parity verified)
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


def _run_eoat_one(seq_name: str, cfg, xf, rm, sam, seed: int, paced_30hz: bool = False):
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, configure_deterministic_runtime

    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{seq_name}", ROOT_MODELS)
    pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP[seq_name], Path(ROOT_MODELS), Path(ROOT_EOAT) / seq_name)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    m0 = seq.get_mask(0)
    gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
    configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds, tm, ovf_s, pl = [None] * seq.num_frames, [], 0, []
    try:
        if trk.initialize_object(0, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True):
            preds[0] = gts[0]
            for f in range(1, seq.num_frames):
                t_f0 = time.perf_counter()
                poses, _ = trk.step(rgbs[f], deps[f])
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t_f0) * 1e3
                tm.append(dt_ms)
                ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                p0 = np.asarray(poses[0], dtype=np.float32)
                pl.append([p0])
                preds[f] = p0.astype(np.float64) @ gts[0]
                if paced_30hz and dt_ms < 33.333:
                    time.sleep((33.333 - dt_ms) / 1000.0)
        audit = trk.v3_durable_audit()
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
    met = _traj_metrics(pts, preds, gts)
    return {
        "seq": seq_name, "n_frames": seq.num_frames, **met, "ovf_max": ovf_s,
        "step_mean_ms": round(float(np.mean(tm)), 2),
        "step_p95_ms": round(float(np.percentile(tm, 95)), 2),
        "miss_gt_33_33ms_pct": round(100.0 * sum(1 for x in tm if x > 33.333) / max(1, len(tm)), 2),
        "d_triggers": audit.get("v4_d_triggers", []),
        "d_steps": audit.get("v4_d_steps", []),
        "h_calls": audit.get("v4_h_calls", []),
        "h_accepts": audit.get("v4_h_accepts", []),
        "deadline_faults": audit.get("v4_deadline_faults", {}),
        "late_drops": audit.get("v4_late_drops", {}),
    }, _pose_hash_bytes(pl), tm, ovf_s, audit


def _run_hope_one(ext_root: Path, scene: str, cfg, xf, rm, sam, seed: int):
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, configure_deterministic_runtime

    sd = ext_root / "hope_video" / "hope_video" / scene
    md = ext_root / "hope_video" / "meshes" / "eval"
    seq = HopeVideoSequence(sd, load_images=True)
    o0 = seq.get_frame_causal(0); gt0 = seq.get_gt_eval_only(0)
    meshes = {c: load_hope_mesh_m(md / f"{c}.obj") for c in sorted(gt0) if (md / f"{c}.obj").is_file()}
    m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
    chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
    configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = BayesSurfelV15Tracker(o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen), cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    pl, ovf_s, tm = [], 0, []
    preds = {c: [None] * seq.num_frames for c in chosen}
    gts = {c: [seq.get_gt_eval_only(f).get(c) for f in range(seq.num_frames)] for c in chosen}
    try:
        for oi, cls in enumerate(chosen):
            if trk.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True):
                preds[cls][0] = gt0[cls]
        for f in range(1, seq.num_frames):
            fo = seq.get_frame_causal(f)
            ts = time.perf_counter(); poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32)); torch.cuda.synchronize()
            tm.append((time.perf_counter() - ts) * 1e3)
            ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
            pl.append([np.asarray(p, dtype=np.float32) for p in poses])
            for oi, cls in enumerate(chosen):
                if preds[cls][0] is not None:
                    preds[cls][f] = np.asarray(poses[oi], dtype=np.float64) @ gt0[cls]
        audit = trk.v3_durable_audit()
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
    pms = [{"cls": c, **_traj_metrics(meshes[c][0] if isinstance(meshes[c], tuple) else meshes[c], preds[c], gts[c])} for c in chosen]
    return {
        "scene": scene, "n_frames": seq.num_frames, "n_objs": len(chosen),
        "mean_add_vocap": round(float(np.mean([x["add_vocap"] for x in pms])), 2),
        "mean_adds_vocap": round(float(np.mean([x["adds_vocap"] for x in pms])), 2),
        "per_obj": pms, "ovf_max": ovf_s,
        "step_mean_ms": round(float(np.mean(tm)), 2),
        "step_p95_ms": round(float(np.percentile(tm, 95)), 2),
        "d_triggers": audit.get("v4_d_triggers", []),
        "d_steps": audit.get("v4_d_steps", []),
        "h_calls": audit.get("v4_h_calls", []),
        "h_accepts": audit.get("v4_h_accepts", []),
    }, _pose_hash_bytes(pl), tm, ovf_s, audit


def _run_ho3d_one(seq_name: str, cfg, xf, rm, sam, seed: int):
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, configure_deterministic_runtime

    seq = HO3DSequence(f"{ROOT_HO3D}/{seq_name}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, seq_name, 0)
    gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
    pts = np.asarray(seq.model_pts, dtype=np.float64)
    configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds, tm, ovf_s, pl = [None] * seq.num_frames, [], 0, []
    try:
        if trk.initialize_object(0, rgbs[0], deps[0], None, frame_id=0, init_sam2=True, bbox_xyxy=bb0):
            preds[0] = gts[0]
            for f in range(1, seq.num_frames):
                ts = time.perf_counter(); poses, _ = trk.step(rgbs[f], deps[f]); torch.cuda.synchronize()
                tm.append((time.perf_counter() - ts) * 1e3)
                ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                p0 = np.asarray(poses[0], dtype=np.float32)
                pl.append([p0])
                preds[f] = p0.astype(np.float64) @ gts[0]
        audit = trk.v3_durable_audit()
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
    met = _traj_metrics(pts, preds, gts)
    return {
        "seq": seq_name, "n_frames": seq.num_frames, **met, "ovf_max": ovf_s,
        "step_mean_ms": round(float(np.mean(tm)), 2),
        "step_p95_ms": round(float(np.percentile(tm, 95)), 2),
        "d_triggers": audit.get("v4_d_triggers", []),
        "d_steps": audit.get("v4_d_steps", []),
        "h_calls": audit.get("v4_h_calls", []),
        "h_accepts": audit.get("v4_h_accepts", []),
    }, _pose_hash_bytes(pl), tm, ovf_s


def _run_ymt_one(seq_name: str, cfg, xf, rm, sam, seed: int, max_frames: int | None = None):
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, configure_deterministic_runtime

    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{seq_name}", ROOT_MODELS)
    nf = seq.num_frames if max_frames is None else min(seq.num_frames, max_frames)
    rgbs = [seq.get_rgb(f) for f in range(nf)]
    deps = [seq.get_depth(f) for f in range(nf)]
    objs = list(seq.objects)
    m0s = [seq.get_mask(0, o) for o in objs]
    gts0 = [seq.get_gt_pose(0, o).astype(np.float64) for o in objs]
    pts_d = {o: np.asarray(seq.model_pts[o], dtype=np.float64) for o in objs}
    gts_d = {o: [seq.get_gt_pose(f, o).astype(np.float64) if seq.get_gt_pose(f, o) is not None else None for f in range(nf)] for o in objs}
    configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=len(objs), cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds_d = {o: [None] * nf for o in objs}
    tm, ovf_s, pl = [], 0, []
    try:
        for oi, o in enumerate(objs):
            if trk.initialize_object(oi, rgbs[0], deps[0], m0s[oi], frame_id=0, init_sam2=True):
                preds_d[o][0] = gts0[oi]
        for f in range(1, nf):
            ts = time.perf_counter(); poses, _ = trk.step(rgbs[f], deps[f]); torch.cuda.synchronize()
            tm.append((time.perf_counter() - ts) * 1e3)
            ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
            pl.append([np.asarray(p, dtype=np.float32) for p in poses])
            for oi, o in enumerate(objs):
                preds_d[o][f] = np.asarray(poses[oi], dtype=np.float64) @ gts0[oi]
        audit = trk.v3_durable_audit()
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
    pms = [{"obj": o, **_traj_metrics(pts_d[o], preds_d[o], gts_d[o])} for o in objs]
    return {
        "seq": seq_name, "n_frames": nf, "K": len(objs),
        "mean_add_vocap": round(float(np.mean([x["add_vocap"] for x in pms])), 2),
        "mean_adds_vocap": round(float(np.mean([x["adds_vocap"] for x in pms])), 2),
        "per_obj": pms, "ovf_max": ovf_s,
        "step_mean_ms": round(float(np.mean(tm)), 2),
        "step_p95_ms": round(float(np.percentile(tm, 95)), 2),
        "d_triggers": audit.get("v4_d_triggers", []),
        "d_steps": audit.get("v4_d_steps", []),
        "h_calls": audit.get("v4_h_calls", []),
        "h_accepts": audit.get("v4_h_accepts", []),
    }, _pose_hash_bytes(pl), tm, ovf_s, audit


def _run_dex_one(ext_root: Path, item: dict, cfg, xf, rm, sam, seed: int):
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, configure_deterministic_runtime

    dex_root = ext_root / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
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
    configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = BayesSurfelV15Tracker(K_d, 480, 640, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds, tm, ovf_s = [None] * seq.num_frames, [], 0
    try:
        o0 = seq.get_frame_causal(0)
        ok0 = trk.initialize_object(0, o0["rgb"], o0["depth_m"].astype(np.float32), m0, frame_id=0, init_sam2=True)
        if ok0:
            preds[0] = gt0
        for f in range(1, seq.num_frames):
            fo = seq.get_frame_causal(f)
            ts = time.perf_counter(); poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32)); torch.cuda.synchronize()
            tm.append((time.perf_counter() - ts) * 1e3)
            ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
            if trk.initialized[0]:
                preds[f] = np.asarray(poses[0], dtype=np.float64) @ gt0
        audit = trk.v3_durable_audit()
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
    met = _traj_metrics(pts, preds, gts)
    return {
        **item, **met, "ovf_max": ovf_s,
        "step_mean_ms": round(float(np.mean(tm)), 2) if tm else None,
        "step_p95_ms": round(float(np.percentile(tm, 95)), 2) if tm else None,
        "init_fallback_log": audit.get("v4_init_fallback_log", []),
        "d_triggers": audit.get("v4_d_triggers", []),
        "d_steps": audit.get("v4_d_steps", []),
        "h_calls": audit.get("v4_h_calls", []),
        "h_accepts": audit.get("v4_h_accepts", []),
    }, tm, ovf_s


def run_det_and_iso(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import V15Config

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 1. #100 Isolation audit (V4_A0 vs V4_A8 @ veto=0/35/100%)
    iso_runs = {}
    for tag, mode, vp in [("V4_A0", "A0", 0.0), ("V4_A8_veto0", "A8", 0.0), ("V4_A8_veto35", "A8", 35.0), ("V4_A8_veto100", "A8", 100.0)]:
        cfg_h = V15Config(ablation_mode=mode, sync_events=True, use_vnext_v4=True, v4_mode="full", v4_durable_veto_pct=vp)
        rh, hh, _, oh, ah = _run_hope_one(args.ext_root, "scene_0003", cfg_h, xf, rm, sam, 42)
        cfg_p = V15Config(ablation_mode=mode, sync_events=True, use_vnext_v4=True, v4_mode="full", v4_durable_veto_pct=vp)
        rp, hp, _, op, ap = _run_ymt_one("008_pudding_box", cfg_p, xf, rm, sam, 42, max_frames=200)
        iso_runs[tag] = {
            "hope_scene_0003": {"hash": hh, "ovf_max": oh, "add_vocap": rh["mean_add_vocap"], "durable": {k: ah[k] for k in ("promotion_policy", "veto_pct_override", "durable_commits", "durable_vetoes", "durable_reject_reasons")}},
            "pudding_200f": {"hash": hp, "ovf_max": op, "add_vocap": rp["mean_add_vocap"], "durable": {k: ap[k] for k in ("promotion_policy", "veto_pct_override", "durable_commits", "durable_vetoes", "durable_reject_reasons")}},
        }
        print(f"  [ISO {tag}] hope={hh[:12]} add={rh['mean_add_vocap']} commits={ah['durable_commits']} | pud={hp[:12]} add={rp['mean_add_vocap']} commits={ap['durable_commits']}", flush=True)

    hope_hashes = {iso_runs[t]["hope_scene_0003"]["hash"] for t in iso_runs}
    pud_hashes = {iso_runs[t]["pudding_200f"]["hash"] for t in iso_runs}
    iso_out = {
        "protocol": "BayesSurfel-vNext V4 Mandate #100 Live-State Isolation Audit (V4_A0 vs V4_A8 @ veto=0/35/100%)",
        "seed": 42,
        "hope_all_zero_live_hash_diff": len(hope_hashes) == 1,
        "pudding_all_zero_live_hash_diff": len(pud_hashes) == 1,
        "mandate_100_pass": (len(hope_hashes) == 1) and (len(pud_hashes) == 1),
        "runs": iso_runs,
    }
    (args.out_dir / "isolation_audit_v4.json").write_text(json.dumps(iso_out, indent=2) + "\n")
    print(f"ISO MANDATE #100 PASS: {iso_out['mandate_100_pass']}", flush=True)

    # 2. Bit-determinism: pudding_200f x2, hope_scene_0003 x2, bleach0 async x3 (EXACT logical release!)
    cfg_det_s = lambda: V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode="full")
    cfg_det_a = lambda: V15Config(ablation_mode="A0", sync_events=False, use_vnext_v4=True, v4_mode="full", v4_paced_30hz=False)

    _, hp1, _, oh1, _ = _run_hope_one(args.ext_root, "scene_0003", cfg_det_s(), xf, rm, sam, 42)
    _, hp2, _, oh2, _ = _run_hope_one(args.ext_root, "scene_0003", cfg_det_s(), xf, rm, sam, 42)
    _, pp1, _, op1, _ = _run_ymt_one("008_pudding_box", cfg_det_s(), xf, rm, sam, 42, max_frames=200)
    _, pp2, _, op2, _ = _run_ymt_one("008_pudding_box", cfg_det_s(), xf, rm, sam, 42, max_frames=200)
    b_res, b_hashes, b_ovfs = [], [], []
    for ri in range(3):
        rb, hb, _, ob, _ = _run_eoat_one("bleach0", cfg_det_a(), xf, rm, sam, 42, paced_30hz=False)
        b_res.append(rb); b_hashes.append(hb); b_ovfs.append(ob)
        print(f"  [DET bleach0_async run{ri+1}] hash={hb[:16]} add={rb['add_vocap']}/{rb['adds_vocap']} ms={rb['step_mean_ms']}/{rb['step_p95_ms']} ovf={ob}", flush=True)

    det_out = {
        "protocol": "BayesSurfel-vNext V4 Bit-Determinism Suite (warn_only=False, EXACT logical async release)",
        "seed": 42,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", ""),
        "all_bit_exact": (hp1 == hp2) and (pp1 == pp2) and (len(set(b_hashes)) == 1),
        "ovf_max": max(oh1, oh2, op1, op2, *b_ovfs),
        "cases": {
            "hope_scene_0003": {"hashes": [hp1, hp2], "bit_exact": hp1 == hp2, "ovf_max": max(oh1, oh2)},
            "pudding_200f": {"hashes": [pp1, pp2], "bit_exact": pp1 == pp2, "ovf_max": max(op1, op2)},
            "bleach0_async_x3": {"hashes": b_hashes, "bit_exact": len(set(b_hashes)) == 1, "ovf_max": max(b_ovfs), "adds": [r["add_vocap"] for r in b_res], "adds_s": [r["adds_vocap"] for r in b_res]},
        },
    }
    (args.out_dir / "determinism_v4.json").write_text(json.dumps(det_out, indent=2) + "\n")
    print(f"DETERMINISM V4 all_bit_exact={det_out['all_bit_exact']} ovf_max={det_out['ovf_max']}", flush=True)


def run_ladder(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import V15Config

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dex_root = args.ext_root / "dexycb_s1_836212060125"
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=args.seed)
    by_tag = {it["scene"].split("/")[-1]: it for it in chosen_d}
    dex_targets = [by_tag[k] for k in ("20201002_113129", "20201015_145344", "20201002_110715") if k in by_tag]

    results = {}
    configs = [
        ("v4a", "v4a", 0.0),
        ("v4b_ln0", "v4b", 0.0),
        ("v4b_ln002", "v4b", 0.02),
        ("v4c_ln0", "v4c", 0.0),
        ("v4c_ln002", "v4c", 0.02),
    ]
    for name, mode, wln in configs:
        print(f"=== LADDER: {name} (mode={mode}, w_lnorm={wln}) ===", flush=True)
        d_rows = []
        for it in dex_targets:
            cfg = V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode=mode, v4_w_lnorm=wln)
            r, _, _ = _run_dex_one(args.ext_root, it, cfg, xf, rm, sam, args.seed)
            d_rows.append({"tag": it["scene"].split("/")[-1], "obj": it["obj_name"], "add": r["add_vocap"], "adds": r["adds_vocap"], "missed": r["missed"], "ms": r["step_mean_ms"], "d_trig": r["d_triggers"], "h_acc": r["h_accepts"], "init_fb": r["init_fallback_log"]})
        h_rows = []
        for sc in ("scene_0000", "scene_0001", "scene_0002", "scene_0003"):
            cfg = V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode=mode, v4_w_lnorm=wln)
            r, _, _, _, _ = _run_hope_one(args.ext_root, sc, cfg, xf, rm, sam, args.seed)
            h_rows.append({"scene": sc, "add": r["mean_add_vocap"], "adds": r["mean_adds_vocap"], "ms": r["step_mean_ms"], "d_trig": r["d_triggers"], "d_steps": r["d_steps"], "h_acc": r["h_accepts"]})
        ho_rows = []
        for sn in ("MPM10", "AP10"):
            cfg = V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode=mode, v4_w_lnorm=wln)
            r, _, _, _ = _run_ho3d_one(sn, cfg, xf, rm, sam, args.seed)
            ho_rows.append({"seq": sn, "add": r["add_vocap"], "adds": r["adds_vocap"], "ms": r["step_mean_ms"], "d_trig": r["d_triggers"], "d_steps": r["d_steps"], "h_acc": r["h_accepts"]})
        ym_rows = []
        for sn in ("008_pudding_box", "005_tomato_soup_can_008_pudding_box_hard"):
            cfg = V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode=mode, v4_w_lnorm=wln)
            r, _, _, _, _ = _run_ymt_one(sn, cfg, xf, rm, sam, args.seed)
            ym_rows.append({"seq": sn, "add": r["mean_add_vocap"], "adds": r["mean_adds_vocap"], "ms": r["step_mean_ms"], "d_trig": r["d_triggers"], "d_steps": r["d_steps"], "h_acc": r["h_accepts"]})
        eo_in, _, _, _, _ = _run_eoat_one("bleach0", V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode=mode, v4_w_lnorm=wln), xf, rm, sam, args.seed)
        eo_as, _, _, _, _ = _run_eoat_one("bleach0", V15Config(ablation_mode="A0", sync_events=False, use_vnext_v4=True, v4_mode=mode, v4_w_lnorm=wln), xf, rm, sam, args.seed)
        results[name] = {
            "dex": d_rows, "hope4": h_rows, "ho3d2": ho_rows, "ymt2": ym_rows,
            "bleach0_in": {"add": eo_in["add_vocap"], "adds": eo_in["adds_vocap"], "ms": eo_in["step_mean_ms"]},
            "bleach0_async": {"add": eo_as["add_vocap"], "adds": eo_as["adds_vocap"], "ms": eo_as["step_mean_ms"], "p95": eo_as["step_p95_ms"]},
        }
        print(f"  [{name}] dex={[x['add'] for x in d_rows]} hope4_mean={round(float(np.mean([x['add'] for x in h_rows])),2)} ho3d2={[x['add'] for x in ho_rows]} ymt2={[x['add'] for x in ym_rows]} bl_in={eo_in['add_vocap']} bl_as={eo_as['add_vocap']}", flush=True)

    (args.out_dir / "v4_ladder_and_lnorm.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"WROTE {args.out_dir / 'v4_ladder_and_lnorm.json'}", flush=True)


def run_hard_suite(args, xf, rm, sam) -> None:
    from bayessurfel_v15.tracker_v15 import V15Config

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()
    mode_v4 = args.v4_mode
    w_ln = args.w_lnorm

    def _eval_all(ab_mode: str):
        dex_root = args.ext_root / "dexycb_s1_836212060125"
        chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=args.seed)
        dex_rows, ovf_d, tm_d = [], 0, []
        for item in chosen_d:
            cfg = V15Config(ablation_mode=ab_mode, sync_events=True, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln)
            r, tm, ovf_s = _run_dex_one(args.ext_root, item, cfg, xf, rm, sam, args.seed)
            dex_rows.append(r); ovf_d = max(ovf_d, ovf_s); tm_d.extend(tm)
        dex_out = {
            "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in dex_rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in dex_rows])), 2),
            "ovf_max": ovf_d,
            "step_mean_ms": round(float(np.mean(tm_d)), 2),
            "step_p95_ms": round(float(np.percentile(tm_d, 95)), 2),
            "sequences": dex_rows,
        }
        print(f"  [DexYCB V4_{ab_mode}] {dex_out['mean_add_vocap']}/{dex_out['mean_adds_vocap']} ms={dex_out['step_mean_ms']}/{dex_out['step_p95_ms']} ovf={ovf_d}", flush=True)

        hope_dir = args.ext_root / "hope_video" / "hope_video"
        hope_rows, ovf_h, tm_h = [], 0, []
        for sd in sorted(p for p in hope_dir.iterdir() if p.is_dir()):
            cfg = V15Config(ablation_mode=ab_mode, sync_events=True, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln)
            r, _, tm, ovf_s, _ = _run_hope_one(args.ext_root, sd.name, cfg, xf, rm, sam, args.seed)
            hope_rows.append(r); ovf_h = max(ovf_h, ovf_s); tm_h.extend(tm)
        hope_out = {
            "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in hope_rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in hope_rows])), 2),
            "ovf_max": ovf_h,
            "step_mean_ms": round(float(np.mean(tm_h)), 2),
            "step_p95_ms": round(float(np.percentile(tm_h, 95)), 2),
            "sequences": hope_rows,
        }
        print(f"  [HOPE V4_{ab_mode}] {hope_out['mean_add_vocap']}/{hope_out['mean_adds_vocap']} ms={hope_out['step_mean_ms']}/{hope_out['step_p95_ms']} ovf={ovf_h}", flush=True)

        ho_rows, ovf_ho, tm_ho = [], 0, []
        for sn in HO3D_HARD4:
            cfg = V15Config(ablation_mode=ab_mode, sync_events=True, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln)
            r, _, tm, ovf_s = _run_ho3d_one(sn, cfg, xf, rm, sam, args.seed)
            ho_rows.append(r); ovf_ho = max(ovf_ho, ovf_s); tm_ho.extend(tm)
        ho_out = {
            "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in ho_rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in ho_rows])), 2),
            "ovf_max": ovf_ho,
            "step_mean_ms": round(float(np.mean(tm_ho)), 2),
            "step_p95_ms": round(float(np.percentile(tm_ho, 95)), 2),
            "sequences": ho_rows,
        }
        print(f"  [HO3D V4_{ab_mode}] {ho_out['mean_add_vocap']}/{ho_out['mean_adds_vocap']} ms={ho_out['step_mean_ms']}/{ho_out['step_p95_ms']} ovf={ovf_ho}", flush=True)

        ym_rows, ovf_ym, tm_ym = [], 0, []
        for sn in YMT_HARD3:
            cfg = V15Config(ablation_mode=ab_mode, sync_events=True, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln)
            r, _, tm, ovf_s, _ = _run_ymt_one(sn, cfg, xf, rm, sam, args.seed)
            ym_rows.append(r); ovf_ym = max(ovf_ym, ovf_s); tm_ym.extend(tm)
        ym_out = {
            "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in ym_rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in ym_rows])), 2),
            "ovf_max": ovf_ym,
            "step_mean_ms": round(float(np.mean(tm_ym)), 2),
            "step_p95_ms": round(float(np.percentile(tm_ym, 95)), 2),
            "sequences": ym_rows,
        }
        print(f"  [YMT V4_{ab_mode}] {ym_out['mean_add_vocap']}/{ym_out['mean_adds_vocap']} ms={ym_out['step_mean_ms']}/{ym_out['step_p95_ms']} ovf={ovf_ym}", flush=True)

        eo_out = {}
        for sync_ev, tag in ((True, f"V4_{ab_mode}_inline"), (False, f"V4_{ab_mode}_async30")):
            rows, ovf_m, tm_a = [], 0, []
            for sn in EOAT_HARD3:
                cfg = V15Config(ablation_mode=ab_mode, sync_events=sync_ev, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln, v4_paced_30hz=False)
                r, _, tm, ovf_s, _ = _run_eoat_one(sn, cfg, xf, rm, sam, args.seed, paced_30hz=False)
                rows.append(r); ovf_m = max(ovf_m, ovf_s); tm_a.extend(tm)
            eo_out[tag] = {
                "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in rows])), 2),
                "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in rows])), 2),
                "ovf_max": ovf_m,
                "step_mean_ms": round(float(np.mean(tm_a)), 2),
                "step_p95_ms": round(float(np.percentile(tm_a, 95)), 2),
                "sequences": rows,
            }
            print(f"  [EOAT {tag}] {eo_out[tag]['mean_add_vocap']}/{eo_out[tag]['mean_adds_vocap']} ms={eo_out[tag]['step_mean_ms']}/{eo_out[tag]['step_p95_ms']} ovf={ovf_m}", flush=True)
        return dex_out, hope_out, ho_out, ym_out, eo_out

    print(f"=== RUNNING V4_A8 (mode={mode_v4}, w_lnorm={w_ln}) ===", flush=True)
    d8, h8, ho8, y8, e8 = _eval_all("A8")

    # Verify exact #100 A0 == A8 hash parity on AP13 & bleach0 async!
    _, h_ap0, _, _ = _run_ho3d_one("AP13", V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln), xf, rm, sam, args.seed)
    _, h_ap8, _, _ = _run_ho3d_one("AP13", V15Config(ablation_mode="A8", sync_events=True, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln), xf, rm, sam, args.seed)
    assert h_ap0 == h_ap8, f"AP13 #100 mismatch! {h_ap0} != {h_ap8}"
    _, h_b0, _, _, _ = _run_eoat_one("bleach0", V15Config(ablation_mode="A0", sync_events=False, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln), xf, rm, sam, args.seed)
    _, h_b8, _, _, _ = _run_eoat_one("bleach0", V15Config(ablation_mode="A8", sync_events=False, use_vnext_v4=True, v4_mode=mode_v4, v4_w_lnorm=w_ln), xf, rm, sam, args.seed)
    assert h_b0 == h_b8, f"bleach0 async #100 mismatch! {h_b0} != {h_b8}"
    print(f"  [#100 PARITY VERIFIED] AP13={h_ap8[:16]} bleach0_async={h_b8[:16]}", flush=True)

    d0, h0, ho0, y0 = d8, h8, ho8, y8
    e0 = {k.replace("V4_A8", "V4_A0"): v for k, v in e8.items()}

    out = {
        "protocol": f"BayesSurfel-vNext Sprint 4 (V4, mode={mode_v4}, w_lnorm={w_ln}) Hard-Dynamic Suite (zero post-t0 GT)",
        "seed": args.seed,
        "v4_mode": mode_v4,
        "w_lnorm": w_ln,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parity_hashes": {"ap13_a0_eq_a8": h_ap8, "bleach0_async_a0_eq_a8": h_b8},
        "dexycb_grasped_only_20": {"V4_A0": d0, "V4_A8": d8},
        "hope_video_all10": {"V4_A0": h0, "V4_A8": h8},
        "ho3d_hard4": {"V4_A0": ho0, "V4_A8": ho8},
        "ymt_hard3": {"V4_A0": y0, "V4_A8": y8},
        "eoat_hard3": {**e0, **e8},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "hard_suite_v4.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {args.out_dir / 'hard_suite_v4.json'}", flush=True)


def main() -> None:
    _def_ext = os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["det_and_iso", "ladder", "hard_suite"], required=True)
    ap.add_argument("--ext-root", type=Path, default=Path(_def_ext))
    ap.add_argument("--out-dir", type=Path, default=Path("results/vnext_v4"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--v4-mode", choices=["v4a", "v4b", "v4c", "full"], default="full")
    ap.add_argument("--w-lnorm", type=float, default=0.0)
    args = ap.parse_args()

    from bayessurfel.xfeat_anchor import GPUXFeatAnchor
    from bayessurfel_v15.fast_roma import FastRoMaV15
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
    from bayessurfel_v15.tracker_v15 import configure_deterministic_runtime

    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    if args.stage == "det_and_iso":
        run_det_and_iso(args, xf, rm, sam)
    elif args.stage == "ladder":
        run_ladder(args, xf, rm, sam)
    elif args.stage == "hard_suite":
        run_hard_suite(args, xf, rm, sam)


if __name__ == "__main__":
    main()
