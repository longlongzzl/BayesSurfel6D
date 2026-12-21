"""WP-7B: Paced 30 Hz async R0-R4 matrix + continuous 1s VRAM soak curve (K=1 & K=3).

R0: inline baseline (A0, sync_events=True)
R1: paced 30 Hz async A0 (WP-7B fixes: sam_max_mask_age=2, epoch guard, async KF epoch)
R2: paced 30 Hz async A0 + use_roma_surface_disp_gate=True (parity fix check)
R3: paced 30 Hz async A8 (fixed causal inline verifier + disp-gate + smooth clean lock)
R4: unpaced async A0 (starvation control)

VRAM soak samples allocated / reserved / inactive_split_bytes every 1.0 s during continuous
K=1 & K=3 loops (>=180 s each) to distinguish real leak vs PyTorch allocator cache plateau.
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
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from benchmarks.eval_eoat_official_parity import load_official_model_points, vocap_official
from benchmarks.eval_v15_all33_frozen import ROOT_EOAT, ROOT_MODELS, ROOT_YMT


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _run_eoat(sn: str, rcfg: dict, xf, rm, sam_model, extra_models_dir: Path | None, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    m0 = seq.get_mask(0)
    H, W = rgbs[0].shape[:2]
    cfg = V15Config(
        ablation_mode=rcfg["ablation"],
        sync_events=rcfg["sync_events"],
        use_roma_surface_disp_gate=rcfg["roma_gate"],
    )
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
    preds = [np.eye(4, dtype=np.float64) for _ in range(seq.num_frames)]
    times_ms = []
    ovf = 0
    try:
        ok = trk.initialize_object(0, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True)
        assert ok, f"init failed {sn}"
        Toff = seq.gt_poses[0].astype(np.float64)
        preds[0] = Toff
        for f in range(1, seq.num_frames):
            ts = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1e3
            times_ms.append(dt)
            if rcfg["paced_30hz"] and dt < 33.333:
                time.sleep((33.333 - dt) * 1e-3)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
        telem = {
            "stale_epoch_drops": int(sum(trk.async_stale_epoch_drops)),
            "roma_surface_rejects": int(sum(trk.roma_surface_rejects)),
            "async_roma_surface_rejects": int(sum(trk.async_roma_surface_rejects)),
            "roma_calls": int(sum(trk.roma_calls)),
            "roma_anchors": int(sum(trk.roma_anchors)),
            "verifier_calls": int(sum(trk.verifier_calls)),
            "verifier_accepts": int(sum(trk.verifier_accepts)),
            "verifier_rejects": int(sum(trk.verifier_rejects)),
            "verifier_kappa_finite": int(sum(trk.verifier_kappa_finite)),
            "verifier_post_rejects": int(sum(trk.verifier_post_rejects)),
        }
    finally:
        trk.close()
        del trk
        gc.collect()
        torch.cuda.empty_cache()

    obj_name = YCBINEOAT_OBJ_MAP[sn]
    pts, _ = load_official_model_points(obj_name, Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=extra_models_dir)
    add_e, adds_e = [], []
    for f in range(seq.num_frames):
        g = seq.gt_poses[f]
        if g is None:
            continue
        p = preds[f]
        if not np.isfinite(p).all():
            add_e.append(np.inf); adds_e.append(np.inf); continue
        pp = pts @ p[:3, :3].T + p[:3, 3]
        gg = pts @ g[:3, :3].T + g[:3, 3]
        add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
        adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
    return {
        "seq": sn, "dataset": "EOAT", "n_frames": seq.num_frames,
        "add_vocap": round(vocap_official(np.asarray(add_e)), 2),
        "adds_vocap": round(vocap_official(np.asarray(adds_e)), 2),
        "step_mean_ms": round(float(np.mean(times_ms)), 3),
        "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "ovf_max": ovf,
        **telem,
    }


def _run_ymt(sn: str, rcfg: dict, xf, rm, sam_model, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    K_obj = len(seq.objects)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    H, W = rgbs[0].shape[:2]
    cfg = V15Config(
        ablation_mode=rcfg["ablation"],
        sync_events=rcfg["sync_events"],
        use_roma_surface_disp_gate=rcfg["roma_gate"],
    )
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
    preds = np.full((seq.num_frames, K_obj, 4, 4), np.nan, dtype=np.float64)
    Toffs = {}
    times_ms = []
    ovf = 0
    try:
        for oid, obj in enumerate(seq.objects):
            ok = trk.initialize_object(oid, rgbs[0], deps[0], seq.get_mask(0, obj), frame_id=0, init_sam2=True)
            if ok:
                g0 = seq.get_gt_pose(0, obj)
                Toffs[oid] = np.asarray(g0, dtype=np.float64) if g0 is not None else np.eye(4, dtype=np.float64)
                preds[0, oid] = Toffs[oid]
        for f in range(1, seq.num_frames):
            ts = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1e3
            times_ms.append(dt)
            if rcfg["paced_30hz"] and dt < 33.333:
                time.sleep((33.333 - dt) * 1e-3)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            for oid in Toffs:
                preds[f, oid] = np.asarray(poses[oid], dtype=np.float64) @ Toffs[oid]
        telem = {
            "stale_epoch_drops": int(sum(trk.async_stale_epoch_drops)),
            "roma_surface_rejects": int(sum(trk.roma_surface_rejects)),
            "async_roma_surface_rejects": int(sum(trk.async_roma_surface_rejects)),
            "roma_calls": int(sum(trk.roma_calls)),
            "roma_anchors": int(sum(trk.roma_anchors)),
            "verifier_calls": int(sum(trk.verifier_calls)),
            "verifier_accepts": int(sum(trk.verifier_accepts)),
            "verifier_rejects": int(sum(trk.verifier_rejects)),
            "verifier_kappa_finite": int(sum(trk.verifier_kappa_finite)),
            "verifier_post_rejects": int(sum(trk.verifier_post_rejects)),
        }
    finally:
        trk.close()
        del trk
        gc.collect()
        torch.cuda.empty_cache()

    add_list, adds_list = [], []
    for oid, obj in enumerate(seq.objects):
        pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
        ae, se = [], []
        for f in range(seq.num_frames):
            g = seq.get_gt_pose(f, obj)
            if g is None or not np.isfinite(g).all():
                continue
            p = preds[f, oid]
            if not np.isfinite(p).all():
                ae.append(np.inf); se.append(np.inf); continue
            pp = pts @ p[:3, :3].T + p[:3, 3]
            gg = pts @ g[:3, :3].T + g[:3, 3]
            ae.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
            se.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
        add_list.append(vocap_official(np.asarray(ae)))
        adds_list.append(vocap_official(np.asarray(se)))
    return {
        "seq": sn, "dataset": "YMT", "k_obj": K_obj, "n_frames": seq.num_frames,
        "add_vocap": round(float(np.mean(add_list)), 2),
        "adds_vocap": round(float(np.mean(adds_list)), 2),
        "step_mean_ms": round(float(np.mean(times_ms)), 3),
        "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "ovf_max": ovf,
        **telem,
    }


def _run_vram_soak(sn: str, duration_s: float, xf, rm, sam_model, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    K_obj = len(seq.objects)
    rgbs = [seq.get_rgb(f) for f in range(min(300, seq.num_frames))]
    deps = [seq.get_depth(f) for f in range(min(300, seq.num_frames))]
    H, W = rgbs[0].shape[:2]
    cfg = V15Config(ablation_mode="A8", sync_events=True, use_roma_surface_disp_gate=True)
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
    samples = []
    steps = 0
    ovf = 0
    try:
        for oid, obj in enumerate(seq.objects):
            trk.initialize_object(oid, rgbs[0], deps[0], seq.get_mask(0, obj), frame_id=0, init_sam2=True)
        t_start = time.perf_counter()
        t_next = t_start
        idx = 1
        while (time.perf_counter() - t_start) < duration_s:
            trk.step(rgbs[idx], deps[idx])
            steps += 1
            idx += 1
            if idx >= len(rgbs):
                idx = 1
            now = time.perf_counter()
            if now >= t_next:
                ms = torch.cuda.memory_stats()
                samples.append({
                    "t_s": round(now - t_start, 2),
                    "steps": steps,
                    "alloc_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 2),
                    "reserved_mib": round(torch.cuda.memory_reserved() / (1024 ** 2), 2),
                    "inactive_split_mib": round(ms.get("inactive_split_bytes.all.current", 0) / (1024 ** 2), 2),
                    "active_mib": round(ms.get("active_bytes.all.current", 0) / (1024 ** 2), 2),
                })
                t_next = now + 1.0
        ovf = int(trk.bufs["tile_overflow"].max().item())
    finally:
        trk.close()
        del trk
        gc.collect()
        torch.cuda.empty_cache()

    ts = np.array([s["t_s"] for s in samples], dtype=np.float64)
    alloc = np.array([s["alloc_mib"] for s in samples], dtype=np.float64)
    resv = np.array([s["reserved_mib"] for s in samples], dtype=np.float64)
    mid = len(samples) // 2
    alloc_slope_mib_per_min = float(np.polyfit(ts, alloc, 1)[0] * 60.0) if len(ts) >= 2 else 0.0
    resv_slope_mib_per_min = float(np.polyfit(ts, resv, 1)[0] * 60.0) if len(ts) >= 2 else 0.0
    half2_vs_half1_alloc = float(alloc[mid:].mean() - alloc[:mid].mean()) if mid >= 1 else 0.0
    half2_vs_half1_resv = float(resv[mid:].mean() - resv[:mid].mean()) if mid >= 1 else 0.0
    return {
        "seq": sn, "k_obj": K_obj, "duration_s": round(float(ts[-1]) if len(ts) else 0.0, 2),
        "total_steps": steps, "n_samples": len(samples), "ovf_max": ovf,
        "alloc_start_mib": round(float(alloc[0]), 2), "alloc_end_mib": round(float(alloc[-1]), 2),
        "alloc_max_mib": round(float(alloc.max()), 2),
        "alloc_slope_mib_per_min": round(alloc_slope_mib_per_min, 3),
        "alloc_half2_minus_half1_mib": round(half2_vs_half1_alloc, 3),
        "reserved_start_mib": round(float(resv[0]), 2), "reserved_end_mib": round(float(resv[-1]), 2),
        "reserved_max_mib": round(float(resv.max()), 2),
        "reserved_slope_mib_per_min": round(resv_slope_mib_per_min, 3),
        "reserved_half2_minus_half1_mib": round(half2_vs_half1_resv, 3),
        "verdict": "plateau_stable" if abs(alloc_slope_mib_per_min) < 2.0 and abs(half2_vs_half1_alloc) < 10.0 else "growth_suspected",
        "samples": samples,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-models-dir", type=Path, default=None)
    ap.add_argument("--out-async", type=Path, required=True)
    ap.add_argument("--out-vram", type=Path, required=True)
    ap.add_argument("--soak-s", type=float, default=180.0)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    gpu_before = _nvidia_smi()
    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda", image_size=512)

    matrix = {
        "R0_inline_a0": dict(ablation="A0", sync_events=True, paced_30hz=False, roma_gate=False),
        "R1_paced30_async_a0": dict(ablation="A0", sync_events=False, paced_30hz=True, roma_gate=False),
        "R2_paced30_async_a0_romagate": dict(ablation="A0", sync_events=False, paced_30hz=True, roma_gate=True),
        "R3_paced30_async_a8_fixed": dict(ablation="A8", sync_events=False, paced_30hz=True, roma_gate=True),
        "R4_unpaced_async_a0_control": dict(ablation="A0", sync_events=False, paced_30hz=False, roma_gate=False),
    }

    t0 = time.perf_counter()
    results = {}
    for rname, rcfg in matrix.items():
        print(f"=== {rname} ===", flush=True)
        r_b = _run_eoat("bleach0", rcfg, xf, rm, sam_model, args.extra_models_dir, args.seed)
        r_c = _run_eoat("cracker_box_reorient", rcfg, xf, rm, sam_model, args.extra_models_dir, args.seed)
        r_p = _run_ymt("008_pudding_box", rcfg, xf, rm, sam_model, args.seed)
        results[rname] = {"bleach0": r_b, "cracker_box_reorient": r_c, "008_pudding_box": r_p}
        print(
            f"  bleach0={r_b['add_vocap']}/{r_b['adds_vocap']}({r_b['step_p95_ms']}ms) "
            f"cracker={r_c['add_vocap']}/{r_c['adds_vocap']}({r_c['step_p95_ms']}ms) "
            f"pudding={r_p['add_vocap']}/{r_p['adds_vocap']}({r_p['step_p95_ms']}ms) "
            f"ver={r_b['verifier_accepts']}/{r_b['verifier_calls']},{r_p['verifier_accepts']}/{r_p['verifier_calls']}",
            flush=True,
        )

    async_out = {
        "protocol": "WP-7B async R0-R4 with sam_max_mask_age=2, per-object epoch guard, async KF epoch guard, async/inline RoMa disp-gate parity",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gpu_before": gpu_before,
        "gpu_after_async": _nvidia_smi(),
        "runs": results,
    }
    args.out_async.parent.mkdir(parents=True, exist_ok=True)
    args.out_async.write_text(json.dumps(async_out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_async}", flush=True)

    print(f"=== VRAM SOAK K=1 ({args.soak_s}s) ===", flush=True)
    s_k1 = _run_vram_soak("008_pudding_box", args.soak_s, xf, rm, sam_model, args.seed)
    print(f"  K=1 {s_k1['verdict']} slope={s_k1['alloc_slope_mib_per_min']}MiB/min steps={s_k1['total_steps']}", flush=True)

    print(f"=== VRAM SOAK K=3 ({args.soak_s}s) ===", flush=True)
    s_k3 = _run_vram_soak("006_mustard_bottle_010_potted_meat_can_005_tomato_soup_can", args.soak_s, xf, rm, sam_model, args.seed)
    print(f"  K=3 {s_k3['verdict']} slope={s_k3['alloc_slope_mib_per_min']}MiB/min steps={s_k3['total_steps']}", flush=True)

    vram_out = {
        "protocol": f"Continuous 1s VRAM telemetry soak (A8 fixed, K=1 & K=3, {args.soak_s}s each)",
        "gpu_after_soak": _nvidia_smi(),
        "K1": s_k1,
        "K3": s_k3,
    }
    args.out_vram.write_text(json.dumps(vram_out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_vram}", flush=True)


if __name__ == "__main__":
    main()
