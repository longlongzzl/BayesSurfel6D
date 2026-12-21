"""Frozen BayesSurfel-PGO v8.0 All-13 Official HO3D-v3 Benchmark (Causal Online SAM2.1-Tiny).

Evaluates the exact frozen dual-stream asynchronous BayesSurfel-PGO v8.0 across ALL 13/13 official HO3D-v3
sequences using strictly causal Frame-0-initialized SAM2.1-Tiny masks (ZERO GT masks after Frame 0!).
Reports exact Tracker-Only AND True End-to-End (SAM2.1-Tiny + Tracker) Mean / Median / P95 / P99 latencies!
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import os
import sys
import time

sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.foundationpose_5090 import FoundationPose5090
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
from bayessurfel.roma_pgo import FastRoMaMatcher
from bayessurfel.sam2_online import OnlineSAM2TinyTracker
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch, compute_bop_auc


ROOT_HO3D = os.path.join(_REPO_ROOT, "datasets/HO3D_v3/evaluation")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")
MASK_CACHE_DIR = os.path.join(_REPO_ROOT, "results/ho3d_sam2_masks")


def load_causal_sam2_masks(seq_name: str, stride: int = 1):
    cache_path = os.path.join(MASK_CACHE_DIR, f"{seq_name}_s{stride}.npz")
    if os.path.isfile(cache_path):
        dat = np.load(cache_path)
        packed, H, W = dat["masks_packed"], int(dat["H"]), int(dat["W"])
        ms_arr = dat["sam2_ms"].tolist()
        masks = [np.unpackbits(packed[i])[: H * W].reshape(H, W) for i in range(packed.shape[0])]
        return masks, ms_arr
    # Derive stride>1 strictly causally from cached s1 masks by zero-holding or passing None between SAM2 ticks!
    c1 = os.path.join(MASK_CACHE_DIR, f"{seq_name}_s1.npz")
    dat = np.load(c1)
    packed, H, W = dat["masks_packed"], int(dat["H"]), int(dat["W"])
    ms1 = dat["sam2_ms"].tolist()
    masks = []
    ms_out = []
    for i in range(packed.shape[0]):
        if i == 0 or (i % stride == 0):
            masks.append(np.unpackbits(packed[i])[: H * W].reshape(H, W))
            if i > 0:
                ms_out.append(ms1[i - 1])
        else:
            masks.append(None)  # Pure mask-free inner Surfel-EM tracking between SAM2 frames!
            ms_out.append(0.0)
    return masks, ms_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--out", default=os.path.join(_REPO_ROOT, "results/ho3d_v3_all13_sam2_sota.json"))
    ap.add_argument("--save-poses", default=os.path.join(_REPO_ROOT, "results/ho3d_poses"))
    args = ap.parse_args()

    all_seqs = sorted([
        d for d in os.listdir(ROOT_HO3D)
        if os.path.isdir(os.path.join(ROOT_HO3D, d, "rgb"))
    ])
    if args.seqs:
        all_seqs = [s for s in all_seqs if s in args.seqs]

    eng = FusedBayesSurfelCUDA()
    xf = GPUXFeatAnchor.get()
    rm = FastRoMaMatcher.get(res=336)
    cfg = BayesSurfelPGOConfig(async_pgo=(not args.sync))

    print(f"Running Frozen {BayesSurfelPGOTracker.VERSION} (async={cfg.async_pgo}, SAM2 stride={args.stride}) on {len(all_seqs)} HO3D-v3 seqs", flush=True)

    per_seq = {}
    for sn in all_seqs:
        seq = HO3DSequence(os.path.join(ROOT_HO3D, sn), ROOT_MODELS)
        t0 = int(np.argmax(seq.valid_gt))
        rgbs = [seq.get_rgb(f) for f in range(t0, seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(t0, seq.num_frames)]
        H, W = rgbs[0].shape[:2]
        masks, sam2_ms = load_causal_sam2_masks(sn, stride=args.stride)
        Tg0 = seq.gt_poses[t0]

        trk = BayesSurfelPGOTracker(seq.K, H=H, W=W, K_obj=1, cfg=cfg, cuda_engine=eng, xfeat_anchor=xf, roma_matcher=rm)
        Tp0 = trk.initialize_object(0, rgbs[0], deps[0], masks[0])
        T_off = np.linalg.inv(Tp0) @ Tg0

        preds = [Tp0 @ T_off]
        trk_ms = []
        for ri in range(1, len(rgbs)):
            mi = masks[ri] if ri < len(masks) else None
            ps, inf = trk.step(rgbs[ri], deps[ri], [mi] if mi is not None else None)
            trk_ms.append(inf["ms"])
            preds.append(ps[0] @ T_off)
        trk.close()

        valid_rel = [f - t0 for f in range(t0, seq.num_frames) if seq.valid_gt[f]]
        pv = [preds[i] for i in valid_rel]
        gv = [seq.gt_poses[t0 + i] for i in valid_rel]
        add, adds, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts)

        tm = np.asarray(trk_ms, dtype=np.float64)
        sm = np.asarray(sam2_ms[: len(tm)], dtype=np.float64)
        e2e = tm + sm
        wm = np.asarray(trk.worker_ms_hist, dtype=np.float64) if trk.worker_ms_hist else np.array([0.0])

        r = {
            "sequence": sn,
            "object": seq.obj_name,
            "num_frames": len(rgbs),
            "n_eval": len(pv),
            "sam2_stride": args.stride,
            "add_auc": round(compute_bop_auc(add, 0.1), 2),
            "adds_auc": round(compute_bop_auc(adds, 0.1), 2),
            "med_rot_deg": round(float(np.median(rot)), 2),
            "med_trans_mm": round(float(np.median(trn)), 2),
            "trk_ms_mean": round(float(tm.mean()), 2),
            "trk_ms_med": round(float(np.median(tm)), 2),
            "trk_ms_p95": round(float(np.percentile(tm, 95)), 2),
            "trk_ms_p99": round(float(np.percentile(tm, 99)), 2),
            "trk_fps_mean": round(1000.0 / max(float(tm.mean()), 1e-3), 1),
            "trk_fps_med": round(1000.0 / max(float(np.median(tm)), 1e-3), 1),
            "worker_ms_mean": round(float(wm.mean()), 1),
            "worker_ms_p95": round(float(np.percentile(wm, 95)), 1),
            "e2e_ms_mean": round(float(e2e.mean()), 2),
            "e2e_ms_med": round(float(np.median(e2e)), 2),
            "e2e_ms_p95": round(float(np.percentile(e2e, 95)), 2),
            "e2e_ms_p99": round(float(np.percentile(e2e, 99)), 2),
            "e2e_fps_mean": round(1000.0 / max(float(e2e.mean()), 1e-3), 1),
            "e2e_fps_med": round(1000.0 / max(float(np.median(e2e)), 1e-3), 1),
            "surfels": int(trk.active[0].sum().item()),
            "relocs": int(trk.reloc_count[0]),
            "kfs": int(len(trk.keyframes[0])),
            "async_submitted": int(trk.async_jobs_submitted[0]),
            "async_applied": int(trk.async_jobs_applied[0]),
        }
        per_seq[sn] = r
        if args.save_poses and args.stride == 1 and not args.sync:
            os.makedirs(args.save_poses, exist_ok=True)
            np.save(os.path.join(args.save_poses, f"ho3d_bs_sam2_{sn}.npy"), np.asarray(preds, dtype=np.float32))

        print(
            f"  [{sn:6s} | {seq.obj_name:20s}] ADD={r['add_auc']:5.2f}% ADD-S={r['adds_auc']:5.2f}% "
            f"rot={r['med_rot_deg']:5.1f}d t={r['med_trans_mm']:4.1f}mm | "
            f"Trk={r['trk_fps_mean']:5.1f} mean (P95={r['trk_ms_p95']:4.1f}ms) | "
            f"E2E={r['e2e_fps_mean']:4.1f} mean / {r['e2e_fps_med']:4.1f} med (P95={r['e2e_ms_p95']:4.1f}ms) | kf={r['kfs']}",
            flush=True,
        )

    vals = list(per_seq.values())
    out = {
        "version": f"{BayesSurfelPGOTracker.VERSION} ({'Async' if cfg.async_pgo else 'Sync'}, Causal SAM2.1-Tiny s={args.stride})",
        "summary": {
            "n_seqs": len(vals),
            "sam2_stride": args.stride,
            "async_pgo": cfg.async_pgo,
            "mean_add_auc": round(float(np.mean([v["add_auc"] for v in vals])), 2),
            "mean_adds_auc": round(float(np.mean([v["adds_auc"] for v in vals])), 2),
            "mean_rot_deg": round(float(np.mean([v["med_rot_deg"] for v in vals])), 2),
            "mean_trans_mm": round(float(np.mean([v["med_trans_mm"] for v in vals])), 2),
            "mean_trk_fps_mean": round(float(np.mean([v["trk_fps_mean"] for v in vals])), 1),
            "mean_trk_fps_med": round(float(np.mean([v["trk_fps_med"] for v in vals])), 1),
            "mean_trk_ms_p95": round(float(np.mean([v["trk_ms_p95"] for v in vals])), 2),
            "mean_trk_ms_p99": round(float(np.mean([v["trk_ms_p99"] for v in vals])), 2),
            "mean_e2e_fps_mean": round(float(np.mean([v["e2e_fps_mean"] for v in vals])), 1),
            "mean_e2e_fps_med": round(float(np.mean([v["e2e_fps_med"] for v in vals])), 1),
            "mean_e2e_ms_p95": round(float(np.mean([v["e2e_ms_p95"] for v in vals])), 2),
            "mean_e2e_ms_p99": round(float(np.mean([v["e2e_ms_p99"] for v in vals])), 2),
            "mean_worker_ms_mean": round(float(np.mean([v.get("worker_ms_mean", 0.0) for v in vals])), 1),
            "mean_worker_ms_p95": round(float(np.mean([v.get("worker_ms_p95", 0.0) for v in vals])), 1),
        },
        "per_seq": per_seq,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    s = out["summary"]
    print(
        f"\n>>> HO3D-v3 ({s['n_seqs']} seqs, {out['version']}): "
        f"ADD={s['mean_add_auc']:.2f}% | ADD-S={s['mean_adds_auc']:.2f}% | rot={s['mean_rot_deg']:.1f}d | t={s['mean_trans_mm']:.1f}mm | "
        f"Trk={s['mean_trk_fps_mean']:.1f} mean (P95={s['mean_trk_ms_p95']:.1f}ms) | "
        f"E2E={s['mean_e2e_fps_mean']:.1f} mean / {s['mean_e2e_fps_med']:.1f} med (P95={s['mean_e2e_ms_p95']:.1f}ms)",
        flush=True,
    )


if __name__ == "__main__":
    main()
