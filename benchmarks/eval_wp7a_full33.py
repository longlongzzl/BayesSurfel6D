"""WP-7A: Deterministic A0 Full-33 real evaluation (inline + 30 Hz async, official EOAT parity)."""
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
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime
from benchmarks.eval_eoat_official_parity import load_official_model_points, vocap_official
from benchmarks.eval_v14_all33_frozen import (
    ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT,
    ho3d_frame0_bbox_from_gt3d,
)
from benchmarks.eval_v15_all33_frozen import EOAT_SEQS, HO3D_SEQS, YMT_SEQS


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unavailable"


def _eval_ho3d_one(sn: str, xf, rm, sam_model, *, sync_events: bool, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    H, W = rgbs[0].shape[:2]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, t0)
    cfg = V15Config(ablation_mode="A0", sync_events=sync_events)
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
    preds = [np.eye(4, dtype=np.float64) for _ in range(seq.num_frames)]
    times_ms = []
    ovf_max = 0
    try:
        ok = trk.initialize_object(0, rgbs[t0], deps[t0], None, frame_id=t0, init_sam2=True, bbox_xyxy=bb0)
        assert ok, f"HO3D {sn} init failed"
        Toff = seq.gt_poses[t0].astype(np.float64)
        preds[t0] = Toff
        for f in range(t0 + 1, seq.num_frames):
            t_s = time.perf_counter()
            poses, info = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t_s) * 1e3
            times_ms.append(dt_ms)
            if not sync_events and dt_ms < 33.333:
                time.sleep((33.333 - dt_ms) * 1e-3)
            ovf_max = max(ovf_max, int(info.get("tile_overflow", 0)) if isinstance(info, dict) else 0)
            preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
        gc_s = trk.gc_stats()
        unflips = list(trk.schur_unflips)
        freezes = list(trk.sym_map_freezes)
    finally:
        trk.close()
        del trk
        gc.collect()
        torch.cuda.empty_cache()

    valid_idx = [f for f in range(t0, seq.num_frames) if seq.valid_gt[f]]
    pts = np.asarray(seq.model_pts, dtype=np.float64)
    add_e, adds_e = [], []
    for f in valid_idx:
        p, g = preds[f], seq.gt_poses[f].astype(np.float64)
        pp = pts @ p[:3, :3].T + p[:3, 3]
        gg = pts @ g[:3, :3].T + g[:3, 3]
        add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
        adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
    add_a, adds_a = np.asarray(add_e), np.asarray(adds_e)
    return {
        "seq": sn, "dataset": "HO3D-v3", "n_input": seq.num_frames, "n_timed": len(times_ms), "n_scored": len(valid_idx),
        "add_vocap": round(vocap_official(add_a), 2), "adds_vocap_gt2pred": round(vocap_official(adds_a), 2),
        "add_cdf": round(float(compute_bop_auc(add_a)), 2), "adds_cdf": round(float(compute_bop_auc(adds_a)), 2),
        "step_mean_ms": round(float(np.mean(times_ms)), 3) if times_ms else None,
        "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3) if times_ms else None,
        "tile_overflow_max": ovf_max, "schur_unflips": unflips, "sym_map_freezes": freezes, "gc_stats": gc_s,
    }


def _eval_eoat_one(sn: str, xf, rm, sam_model, extra_models_dir: Path | None, *, sync_events: bool, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    m0 = seq.get_mask(0)
    H, W = rgbs[0].shape[:2]
    cfg = V15Config(ablation_mode="A0", sync_events=sync_events)
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
    preds = [np.eye(4, dtype=np.float64) for _ in range(seq.num_frames)]
    times_ms = []
    ovf_max = 0
    try:
        ok = trk.initialize_object(0, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True)
        assert ok, f"EOAT {sn} init failed"
        Toff = seq.gt_poses[0].astype(np.float64)
        preds[0] = Toff
        for f in range(1, seq.num_frames):
            t_s = time.perf_counter()
            poses, info = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t_s) * 1e3
            times_ms.append(dt_ms)
            if not sync_events and dt_ms < 33.333:
                time.sleep((33.333 - dt_ms) * 1e-3)
            ovf_max = max(ovf_max, int(info.get("tile_overflow", 0)) if isinstance(info, dict) else 0)
            preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
        gc_s = trk.gc_stats()
        unflips = list(trk.schur_unflips)
        freezes = list(trk.sym_map_freezes)
    finally:
        trk.close()
        del trk
        gc.collect()
        torch.cuda.empty_cache()

    obj_name = YCBINEOAT_OBJ_MAP[sn]
    pts, pts_src = load_official_model_points(obj_name, Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=extra_models_dir)
    add_e, adds_e = [], []
    for f in range(seq.num_frames):
        g_raw = seq.gt_poses[f]
        if g_raw is None:
            continue
        g = np.asarray(g_raw, dtype=np.float64)
        if not np.isfinite(g).all():
            continue
        p = preds[f]
        pp = pts @ p[:3, :3].T + p[:3, 3]
        gg = pts @ g[:3, :3].T + g[:3, 3]
        add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
        adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
    add_a, adds_a = np.asarray(add_e), np.asarray(adds_e)
    return {
        "seq": sn, "dataset": "YCBInEOAT", "obj": obj_name, "pts_source": pts_src,
        "n_input": seq.num_frames, "n_timed": len(times_ms), "n_scored": len(add_a),
        "add_vocap": round(vocap_official(add_a), 2), "adds_vocap_gt2pred": round(vocap_official(adds_a), 2),
        "step_mean_ms": round(float(np.mean(times_ms)), 3) if times_ms else None,
        "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3) if times_ms else None,
        "tile_overflow_max": ovf_max, "schur_unflips": unflips, "sym_map_freezes": freezes, "gc_stats": gc_s,
        "_add_errs": add_a, "_adds_errs": adds_a,
    }


def _eval_ymt_one(sn: str, xf, rm, sam_model, *, sync_events: bool, seed: int, use_roma_gate: bool = False) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    K_obj = len(seq.objects)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    H, W = rgbs[0].shape[:2]
    cfg = V15Config(ablation_mode="A0", sync_events=sync_events, use_roma_surface_disp_gate=use_roma_gate)
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")

    init_f = {}
    Toffs = {}
    for oid, obj in enumerate(seq.objects):
        for f in range(seq.num_frames):
            m = seq.get_mask(f, obj)
            if m is not None and (m > 0).sum() >= 120:
                init_f[oid] = f
                break
    preds = np.full((seq.num_frames, K_obj, 4, 4), np.nan, dtype=np.float64)
    times_ms = []
    ovf_max = 0
    try:
        t_start = min(init_f.values())
        for oid, obj in enumerate(seq.objects):
            if init_f.get(oid) == t_start:
                ok = trk.initialize_object(oid, rgbs[t_start], deps[t_start], seq.get_mask(t_start, obj), frame_id=t_start, init_sam2=True)
                if ok:
                    g0 = seq.get_gt_pose(t_start, obj)
                    Toffs[oid] = np.asarray(g0, dtype=np.float64) if g0 is not None else np.eye(4, dtype=np.float64)
                    preds[t_start, oid] = Toffs[oid]
        for f in range(t_start + 1, seq.num_frames):
            for oid, obj in enumerate(seq.objects):
                if oid not in Toffs and init_f.get(oid) == f:
                    ok = trk.initialize_object(oid, rgbs[f], deps[f], seq.get_mask(f, obj), frame_id=f, init_sam2=True)
                    if ok:
                        g0 = seq.get_gt_pose(f, obj)
                        Toffs[oid] = np.asarray(g0, dtype=np.float64) if g0 is not None else np.eye(4, dtype=np.float64)
                        preds[f, oid] = Toffs[oid]
            t_s = time.perf_counter()
            poses, info = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t_s) * 1e3
            times_ms.append(dt_ms)
            if not sync_events and dt_ms < 33.333:
                time.sleep((33.333 - dt_ms) * 1e-3)
            ovf_max = max(ovf_max, int(info.get("tile_overflow", 0)) if isinstance(info, dict) else 0)
            for oid in Toffs:
                preds[f, oid] = np.asarray(poses[oid], dtype=np.float64) @ Toffs[oid]
        gc_s = trk.gc_stats()
        unflips = list(trk.schur_unflips)
        freezes = list(trk.sym_map_freezes)
    finally:
        trk.close()
        del trk
        gc.collect()
        torch.cuda.empty_cache()

    per_obj = []
    for oid, obj in enumerate(seq.objects):
        pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
        add_e, adds_e = [], []
        for f in range(init_f.get(oid, seq.num_frames), seq.num_frames):
            g = seq.get_gt_pose(f, obj)
            if g is None or not np.isfinite(g).all():
                continue
            if hasattr(seq, "is_visible") and f != init_f.get(oid) and not seq.is_visible(f, obj):
                continue
            p = preds[f, oid]
            if not np.isfinite(p).all():
                add_e.append(np.inf); adds_e.append(np.inf); continue
            pp = pts @ p[:3, :3].T + p[:3, 3]
            gg = pts @ g[:3, :3].T + g[:3, 3]
            add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
            adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
        if add_e:
            add_a, adds_a = np.asarray(add_e), np.asarray(adds_e)
            per_obj.append({
                "obj": obj, "n_scored": len(add_a),
                "add_vocap": round(vocap_official(add_a), 2),
                "adds_vocap_gt2pred": round(vocap_official(adds_a), 2),
                "add_exact": round(float(np.maximum(0.0, 1.0 - add_a / 0.1).mean() * 100.0), 2),
                "adds_exact": round(float(np.maximum(0.0, 1.0 - adds_a / 0.1).mean() * 100.0), 2),
                "missed": int(np.sum(~np.isfinite(add_a))),
            })
    return {
        "seq": sn, "dataset": "YCBMultiTrack-Real", "k_obj": K_obj,
        "n_input": seq.num_frames, "n_timed": len(times_ms), "n_scored": int(sum(o["n_scored"] for o in per_obj)),
        "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in per_obj])), 2) if per_obj else None,
        "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in per_obj])), 2) if per_obj else None,
        "mean_add_exact": round(float(np.mean([o["add_exact"] for o in per_obj])), 2) if per_obj else None,
        "mean_adds_exact": round(float(np.mean([o["adds_exact"] for o in per_obj])), 2) if per_obj else None,
        "step_mean_ms": round(float(np.mean(times_ms)), 3) if times_ms else None,
        "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3) if times_ms else None,
        "tile_overflow_max": ovf_max, "schur_unflips": unflips, "sym_map_freezes": freezes, "gc_stats": gc_s,
        "per_obj": per_obj,
    }


def _run_suite(mode_name: str, sync_events: bool, xf, rm, sam_model, extra_models_dir: Path | None, seed: int, *, ho3d_list=None, eoat_list=None, ymt_list=None) -> dict:
    ho3d, eoat, ymt = [], [], []
    eoat_add_all, eoat_adds_all = [], []
    h_use = ho3d_list if ho3d_list is not None else HO3D_SEQS
    e_use = eoat_list if eoat_list is not None else EOAT_SEQS
    y_use = ymt_list if ymt_list is not None else YMT_SEQS
    print(f"=== [{mode_name}] sync_events={sync_events} seed={seed} ({len(h_use)}/{len(e_use)}/{len(y_use)}) ===", flush=True)
    for sn in h_use:
        r = _eval_ho3d_one(sn, xf, rm, sam_model, sync_events=sync_events, seed=seed)
        ho3d.append(r)
        print(f"  [HO3D {sn}] ADD={r['add_vocap']} ADD-S={r['adds_vocap_gt2pred']} {r['step_mean_ms']}ms ovf={r['tile_overflow_max']}", flush=True)
    for sn in e_use:
        r = _eval_eoat_one(sn, xf, rm, sam_model, extra_models_dir, sync_events=sync_events, seed=seed)
        eoat_add_all.append(r.pop("_add_errs"))
        eoat_adds_all.append(r.pop("_adds_errs"))
        eoat.append(r)
        print(f"  [EOAT {sn}] ADD={r['add_vocap']} ADD-S={r['adds_vocap_gt2pred']} {r['step_mean_ms']}ms ovf={r['tile_overflow_max']}", flush=True)
    for sn in y_use:
        r = _eval_ymt_one(sn, xf, rm, sam_model, sync_events=sync_events, seed=seed)
        ymt.append(r)
        print(f"  [YMT  {sn}] ADD={r['mean_add_vocap']} ADD-S={r['mean_adds_vocap_gt2pred']} {r['step_mean_ms']}ms ovf={r['tile_overflow_max']}", flush=True)

    return {
        "mode": mode_name, "sync_events": sync_events, "seed": seed,
        "tile_overflow_total_max": max(
            max(r["tile_overflow_max"] for r in ho3d),
            max(r["tile_overflow_max"] for r in eoat),
            max(r["tile_overflow_max"] for r in ymt),
        ),
        "ho3d_13": {
            "n_seqs": len(ho3d),
            "unweighted_mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in ho3d])), 2),
            "unweighted_mean_adds_vocap_gt2pred": round(float(np.mean([r["adds_vocap_gt2pred"] for r in ho3d])), 2),
            "mean_step_ms": round(float(np.mean([r["step_mean_ms"] for r in ho3d])), 3),
            "total_frames_scored": int(sum(r["n_scored"] for r in ho3d)),
            "schur_unflips_total": int(sum(sum(r["schur_unflips"]) for r in ho3d)),
            "sym_map_freezes_total": int(sum(sum(r["sym_map_freezes"]) for r in ho3d)),
            "seqs": ho3d,
        },
        "eoat_9": {
            "n_seqs": len(eoat),
            "pooled_official_add_vocap": round(vocap_official(np.concatenate(eoat_add_all)), 2),
            "pooled_official_adds_vocap_gt2pred": round(vocap_official(np.concatenate(eoat_adds_all)), 2),
            "unweighted_mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in eoat])), 2),
            "unweighted_mean_adds_vocap_gt2pred": round(float(np.mean([r["adds_vocap_gt2pred"] for r in eoat])), 2),
            "mean_step_ms": round(float(np.mean([r["step_mean_ms"] for r in eoat])), 3),
            "total_frames_scored": int(sum(r["n_scored"] for r in eoat)),
            "schur_unflips_total": int(sum(sum(r["schur_unflips"]) for r in eoat)),
            "sym_map_freezes_total": int(sum(sum(r["sym_map_freezes"]) for r in eoat)),
            "seqs": eoat,
        },
        "ymt_11": {
            "n_seqs": len(ymt),
            "unweighted_mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in ymt])), 2),
            "unweighted_mean_adds_vocap_gt2pred": round(float(np.mean([r["mean_adds_vocap_gt2pred"] for r in ymt])), 2),
            "unweighted_mean_add_exact": round(float(np.mean([r["mean_add_exact"] for r in ymt])), 2),
            "unweighted_mean_adds_exact": round(float(np.mean([r["mean_adds_exact"] for r in ymt])), 2),
            "mean_step_ms": round(float(np.mean([r["step_mean_ms"] for r in ymt])), 3),
            "total_frames_scored": int(sum(r["n_scored"] for r in ymt)),
            "schur_unflips_total": int(sum(sum(r["schur_unflips"]) for r in ymt)),
            "sym_map_freezes_total": int(sum(sum(r["sym_map_freezes"]) for r in ymt)),
            "seqs": ymt,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--extra-models-dir", type=Path, default=None)
    ap.add_argument("--roma-gate-ablation", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    configure_deterministic_runtime(seed=args.seed)
    gpu_before = _nvidia_smi()
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda")

    inline = _run_suite("inline_sync_full33", True, xf, rm, sam_model, args.extra_models_dir, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".inline.tmp.json").write_text(json.dumps(inline, indent=2) + "\n", encoding="utf-8")
    async30 = _run_suite(
        "async_30hz_paced_rep9", False, xf, rm, sam_model, args.extra_models_dir, args.seed,
        ho3d_list=["AP11", "MPM12", "SB13"],
        eoat_list=["bleach0", "cracker_box_reorient", "tomato_soup_can_yalehand0"],
        ymt_list=["008_pudding_box", "005_tomato_soup_can_008_pudding_box_hard", "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"],
    )

    roma_delta = None
    if args.roma_gate_ablation:
        probe_seqs = ["008_pudding_box", "005_tomato_soup_can_008_pudding_box_hard", "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"]
        roma_delta = []
        for sn in probe_seqs:
            off_r = _eval_ymt_one(sn, xf, rm, sam_model, sync_events=True, seed=args.seed, use_roma_gate=False)
            on_r = _eval_ymt_one(sn, xf, rm, sam_model, sync_events=True, seed=args.seed, use_roma_gate=True)
            roma_delta.append({
                "seq": sn,
                "gate_off_add": off_r["mean_add_vocap"], "gate_off_adds": off_r["mean_adds_vocap_gt2pred"],
                "gate_on_add": on_r["mean_add_vocap"], "gate_on_adds": on_r["mean_adds_vocap_gt2pred"],
                "delta_add": round(on_r["mean_add_vocap"] - off_r["mean_add_vocap"], 2),
                "delta_adds": round(on_r["mean_adds_vocap_gt2pred"] - off_r["mean_adds_vocap_gt2pred"], 2),
            })

    report = {
        "seed": args.seed,
        "decoder_dtype": "bfloat16",
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "inline_sync": inline,
        "async_30hz": async30,
        "roma_surface_disp_gate_delta": roma_delta,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
