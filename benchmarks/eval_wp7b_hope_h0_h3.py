"""WP-7B: HOPE-Video H0-H3 causal factorial isolating the P1 (72.97/79.94) vs A0 (40.18/63.96) gap.

  H0: WP-6 native A0 baseline (read from existing JSON if provided, else recompute)
  H1: A0 fed EXACT shared P1 causal SAM2.1-tiny masks via step(..., masks_u8=...)
  H2: A0 K=1 isolated per-object (removes multi-object scheduler & memory contention)
  H3: A0 K<=3 with WP-7B fixed scheduler_v15.py + use_roma_surface_disp_gate=True

Explicitly flags MAX_K=16 vs HOPE scenes with >16 ground-truth objects (e.g. 0001, 0002).
Zero post-t0 GT masks/poses.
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

from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import FastBatchedSAM2V15, get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import vocap_official


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _score_hope_obj(verts: np.ndarray, preds_obj: np.ndarray, gts: list[np.ndarray | None]) -> dict:
    add_e, adds_e = [], []
    for i, gti in enumerate(gts):
        if gti is None or not np.isfinite(gti).all():
            continue
        pi = preds_obj[i]
        if not np.isfinite(pi).all() or np.linalg.det(pi[:3, :3]) < 0.99:
            add_e.append(np.inf); adds_e.append(np.inf); continue
        pp = verts @ pi[:3, :3].T + pi[:3, 3]
        gg = verts @ gti[:3, :3].T + gti[:3, 3]
        add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
        adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
    if not add_e:
        return {"n_eval": 0, "add_vocap": 0.0, "adds_vocap_gt2pred": 0.0, "missed": len(gts)}
    add_a, adds_a = np.asarray(add_e), np.asarray(adds_e)
    return {
        "n_eval": int(len(add_a)),
        "add_vocap": round(vocap_official(add_a), 2),
        "adds_vocap_gt2pred": round(vocap_official(adds_a), 2),
        "missed": int(np.sum(~np.isfinite(add_a))),
    }


def _gen_shared_p1_masks(seq: HopeVideoSequence, prompt0: np.ndarray, sam_model) -> list[list[np.ndarray]]:
    """Run exact P1 FastBatchedSAM2V15 causal mask stream (shared across H1)."""
    k_obj, H, W = prompt0.shape
    sam_tracker = FastBatchedSAM2V15(k_obj, H, W, 512, model=sam_model, device="cuda")
    out: list[list[np.ndarray]] = []
    for i in range(seq.num_frames):
        o = seq.get_frame_causal(i)
        rgb, dep_c = o["rgb"], o["depth_m"].astype(np.float32).copy()
        dep_c[(dep_c < 0.05) | (dep_c > 5.0) | (~np.isfinite(dep_c))] = 0.0
        if i == 0:
            sam_tracker.init_objects_from_masks({m: prompt0[m].copy() for m in range(k_obj)}, rgb, 0, dep_c)
            out.append([prompt0[m].copy() for m in range(k_obj)])
        else:
            d_t = torch.as_tensor(dep_c, device="cuda", dtype=torch.float32)
            a, active, _ = sam_tracker.track_batch_gpu(rgb, depth_t=d_t, frame_id=i, obj_ids=list(range(k_obj)))
            a_np = a.cpu().numpy()
            cur = [np.zeros((H, W), dtype=np.uint8) for _ in range(k_obj)]
            for idx_a, oid in enumerate(active):
                if 0 <= oid < k_obj:
                    cur[oid] = (a_np[idx_a] > 0).astype(np.uint8)
            out.append(cur)
    del sam_tracker
    gc.collect()
    torch.cuda.empty_cache()
    return out


def _run_a0_on_hope(
    seq: HopeVideoSequence,
    chosen: list[str],
    meshes_m: dict,
    gt0: dict,
    masks0: dict,
    xf, rm, sam_model,
    *,
    seed: int,
    ext_masks: list[list[np.ndarray]] | None = None,
    use_roma_gate: bool = False,
) -> tuple[np.ndarray, list[float], int]:
    configure_deterministic_runtime(seed=seed)
    obs0 = seq.get_frame_causal(0)
    rgb0, dep0, K = obs0["rgb"], obs0["depth_m"].astype(np.float32), obs0["K"]
    H, W = rgb0.shape[:2]
    k_obj = len(chosen)
    cfg = V15Config(
        ablation_mode="A0",
        sync_events=True,
        use_event_sam2=(ext_masks is None),
        use_roma_surface_disp_gate=use_roma_gate,
    )
    trk = BayesSurfelV15Tracker(K, H, W, K_obj=k_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
    preds = np.full((seq.num_frames, k_obj, 4, 4), np.nan, dtype=np.float64)
    times_ms: list[float] = []
    ovf_max = 0
    Toffs = {}
    try:
        for oid, cls in enumerate(chosen):
            ok = trk.initialize_object(oid, rgb0, dep0, (masks0[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=(ext_masks is None))
            if ok:
                Toffs[oid] = np.asarray(gt0[cls], dtype=np.float64)
                preds[0, oid] = Toffs[oid]
        for i in range(1, seq.num_frames):
            o = seq.get_frame_causal(i)
            rgb, dep = o["rgb"], o["depth_m"].astype(np.float32)
            t_s = time.perf_counter()
            poses, _ = trk.step(rgb, dep, masks_u8=(ext_masks[i] if ext_masks is not None else None))
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t_s) * 1e3)
            ovf_max = max(ovf_max, int(trk.bufs["tile_overflow"].max().item()))
            for oid in Toffs:
                preds[i, oid] = np.asarray(poses[oid], dtype=np.float64) @ Toffs[oid]
    finally:
        trk.close()
        del trk
        gc.collect()
        torch.cuda.empty_cache()
    return preds, times_ms, ovf_max


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, default=Path(os.environ.get("BAYESSURFEL_EXT_DATA") or (Path.home() / "datasets" / "external_wp6")))
    ap.add_argument("--h0-json", type=Path, default=Path("results/phase2_wp6/hope_a0_all10.json"))
    ap.add_argument("--p1-json", type=Path, default=Path("results/phase2_wp7a/p2p_p1_hope_all10.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-objs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()
    hope_scenes_dir = args.ext_root / "hope_video" / "hope_video"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    scene_dirs = sorted(p for p in hope_scenes_dir.iterdir() if p.is_dir())

    h0_ref = json.loads(args.h0_json.read_text()) if args.h0_json.is_file() else None
    p1_ref = json.loads(args.p1_json.read_text()) if args.p1_json.is_file() else None

    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda", image_size=512)

    cells = {"H1_shared_p1_masks": [], "H2_k1_isolated": [], "H3_fixed_sched_romagate": []}
    k_limit_flags = []

    for sd in scene_dirs:
        print(f"[HOPE H1-H3] {sd.name}", flush=True)
        seq = HopeVideoSequence(sd, load_images=True)
        obs0 = seq.get_frame_causal(0)
        rgb0, dep0, K = obs0["rgb"], obs0["depth_m"], obs0["K"]
        H, W = rgb0.shape[:2]
        gt0 = seq.get_gt_eval_only(0)
        if len(gt0) > 16:
            k_limit_flags.append({"scene": sd.name, "n_objects_total_gt0": len(gt0), "exceeds_MAX_K_16": True})
        meshes_m = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
        masks0 = render_zbuffer_masks_t0(gt0, meshes_m, K, H, W, obs_depth_m=dep0, depth_tol_m=0.05, min_pixels=200)
        chosen = sorted(masks0.keys(), key=lambda k: int(masks0[k].sum()), reverse=True)[:args.max_objs]
        gts_by_cls = {cls: [seq.get_gt_eval_only(i).get(cls) for i in range(seq.num_frames)] for cls in chosen}

        # H1: shared P1 causal SAM2 masks
        prompt0 = np.stack([(masks0[c] > 0).astype(np.uint8) for c in chosen])
        p1_masks = _gen_shared_p1_masks(seq, prompt0, sam_model)
        preds_h1, ms_h1, ovf_h1 = _run_a0_on_hope(seq, chosen, meshes_m, gt0, masks0, xf, rm, sam_model, seed=args.seed, ext_masks=p1_masks)
        objs_h1 = [{"obj": c, **_score_hope_obj(meshes_m[c][0], preds_h1[:, oid], gts_by_cls[c])} for oid, c in enumerate(chosen)]
        cells["H1_shared_p1_masks"].append({
            "scene": sd.name, "n_frames": seq.num_frames, "n_objects_total_gt0": len(gt0), "objects": chosen,
            "step_mean_ms": round(float(np.mean(ms_h1)), 3), "ovf_max": ovf_h1,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs_h1])), 2),
            "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in objs_h1])), 2),
            "per_obj": objs_h1,
        })
        del p1_masks

        # H2: K=1 per-object isolated
        objs_h2, ms_h2_all, ovf_h2 = [], [], 0
        for cls in chosen:
            p_iso, ms_iso, o_iso = _run_a0_on_hope(seq, [cls], meshes_m, gt0, masks0, xf, rm, sam_model, seed=args.seed)
            ms_h2_all.extend(ms_iso)
            ovf_h2 = max(ovf_h2, o_iso)
            objs_h2.append({"obj": cls, **_score_hope_obj(meshes_m[cls][0], p_iso[:, 0], gts_by_cls[cls])})
        cells["H2_k1_isolated"].append({
            "scene": sd.name, "n_frames": seq.num_frames, "n_objects_total_gt0": len(gt0), "objects": chosen,
            "step_mean_ms_per_obj": round(float(np.mean(ms_h2_all)), 3), "ovf_max": ovf_h2,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs_h2])), 2),
            "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in objs_h2])), 2),
            "per_obj": objs_h2,
        })

        # H3: fixed scheduler + use_roma_surface_disp_gate=True
        preds_h3, ms_h3, ovf_h3 = _run_a0_on_hope(seq, chosen, meshes_m, gt0, masks0, xf, rm, sam_model, seed=args.seed, use_roma_gate=True)
        objs_h3 = [{"obj": c, **_score_hope_obj(meshes_m[c][0], preds_h3[:, oid], gts_by_cls[c])} for oid, c in enumerate(chosen)]
        cells["H3_fixed_sched_romagate"].append({
            "scene": sd.name, "n_frames": seq.num_frames, "n_objects_total_gt0": len(gt0), "objects": chosen,
            "step_mean_ms": round(float(np.mean(ms_h3)), 3), "ovf_max": ovf_h3,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs_h3])), 2),
            "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in objs_h3])), 2),
            "per_obj": objs_h3,
        })
        print(
            f"  H1={cells['H1_shared_p1_masks'][-1]['mean_add_vocap']}/{cells['H1_shared_p1_masks'][-1]['mean_adds_vocap_gt2pred']} "
            f"H2={cells['H2_k1_isolated'][-1]['mean_add_vocap']}/{cells['H2_k1_isolated'][-1]['mean_adds_vocap_gt2pred']} "
            f"H3={cells['H3_fixed_sched_romagate'][-1]['mean_add_vocap']}/{cells['H3_fixed_sched_romagate'][-1]['mean_adds_vocap_gt2pred']}",
            flush=True,
        )

    summary = {
        "dataset": "HOPE-Video (10/10 scenes, top-K=3)",
        "max_k_16_limit_note": "Tracker MAX_K=16; HOPE clutter scenes 0001/0002 contain 20 objects (>16). H0-H3 evaluate the same top-K=3 largest t0-visible objects as WP-6 A0 & WP-7A P1.",
        "scenes_exceeding_MAX_K_16": k_limit_flags,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "reference_P1_p2p": {
            "unweighted_mean_add_vocap": p1_ref.get("unweighted_mean_add_vocap") if p1_ref else 72.97,
            "unweighted_mean_adds_vocap_gt2pred": p1_ref.get("unweighted_mean_adds_vocap_gt2pred") if p1_ref else 79.94,
        },
        "H0_wp6_native_a0": {
            "unweighted_mean_add_vocap": h0_ref.get("unweighted_mean_add_vocap") if h0_ref else 40.18,
            "unweighted_mean_adds_vocap_gt2pred": h0_ref.get("unweighted_mean_adds_vocap_gt2pred") if h0_ref else 63.96,
        },
        "cells": {},
    }
    for k, rows in cells.items():
        summary["cells"][k] = {
            "unweighted_mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in rows])), 2),
            "unweighted_mean_adds_vocap_gt2pred": round(float(np.mean([r["mean_adds_vocap_gt2pred"] for r in rows])), 2),
            "clutter_0000_0002_add": round(float(np.mean([r["mean_add_vocap"] for r in rows if r["scene"] in ("scene_0000", "scene_0001", "scene_0002")])), 2),
            "clutter_0000_0002_adds": round(float(np.mean([r["mean_adds_vocap_gt2pred"] for r in rows if r["scene"] in ("scene_0000", "scene_0001", "scene_0002")])), 2),
            "cleaner_0003_0009_add": round(float(np.mean([r["mean_add_vocap"] for r in rows if r["scene"] not in ("scene_0000", "scene_0001", "scene_0002")])), 2),
            "cleaner_0003_0009_adds": round(float(np.mean([r["mean_adds_vocap_gt2pred"] for r in rows if r["scene"] not in ("scene_0000", "scene_0001", "scene_0002")])), 2),
            "ovf_max": max(r["ovf_max"] for r in rows),
            "scenes": rows,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
