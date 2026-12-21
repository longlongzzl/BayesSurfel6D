"""Head-to-Head Real-World In-Hand Benchmark on Official HO3D-v3 (BundleSDF / FoundationPose eval split):
   Zero-CAD + ZERO-MASK-AFTER-FRAME-0 BayesSurfel-6D v2
   vs
   Official NVlabs/FoundationPose (CAD-Known Refiner)
   on the EXACT SAME RTX 5090 GPU!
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

from bayessurfel.async_semantics import AsyncDINOv2Stream
from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.foundationpose_5090 import FoundationPose5090
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.real_tracker import RealWorldBayesSurfelTracker
from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch, compute_bop_auc


ROOT_HO3D = os.path.join(_REPO_ROOT, "datasets/HO3D_v3/evaluation")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")


def eval_ho3d_sequence(seq_name: str, engine, dino, fp, save_dir: str | None = None):
    seq = HO3DSequence(os.path.join(ROOT_HO3D, seq_name), ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgb0, d0 = seq.get_rgb(t0), seq.get_depth(t0)
    m0 = seq.get_init_mask(t0, fp)
    Tg0 = seq.gt_poses[t0]

    # 1. Zero-CAD + ZERO-MASK-AFTER-FRAME-0 BayesSurfel-6D v3!
    tracker = RealWorldBayesSurfelTracker(
        seq.K, H=rgb0.shape[0], W=rgb0.shape[1], K_obj=1,
        filter_depth=True, use_masks_after_init=False,  # PURE ZERO-MASK AFTER FRAME 0!
        w_sil=0.0,
        dino_stream=dino, cuda_engine=engine,
    )
    Tp0 = tracker.initialize_object(0, rgb0, d0, m0)
    T_off = np.linalg.inv(Tp0) @ Tg0

    bs_preds, gts_eval, bs_ms = [Tp0 @ T_off], [Tg0], []
    bs_all = np.zeros((seq.num_frames, 4, 4), dtype=np.float32)
    bs_all[t0] = Tp0 @ T_off

    for f in range(t0 + 1, seq.num_frames):
        rgb, d = seq.get_rgb(f), seq.get_depth(f)
        poses, info = tracker.step(rgb, d, masks_u8=None)
        bs_ms.append(info["ms"])
        Tp = poses[0] @ T_off
        bs_all[f] = Tp
        if seq.valid_gt[f]:
            bs_preds.append(Tp)
            gts_eval.append(seq.gt_poses[f])

    bs_add, bs_adds, bs_rot, bs_tr = compute_add_adds_batch(bs_preds, gts_eval, seq.model_pts)

    # 2. Official FoundationPose (CAD-Known, GT init at t0 -> track_one iter=2, ZERO masks after t0!)
    fp_obj = fp.prepare_object(seq.mesh_path)
    T_fp = Tg0.copy()
    fp_preds, fp_ms = [T_fp], []
    fp_all = np.zeros((seq.num_frames, 4, 4), dtype=np.float32)
    fp_all[t0] = T_fp

    for f in range(t0 + 1, seq.num_frames):
        rgb, d = seq.get_rgb(f), seq.get_depth(f)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        T_fp = fp.track_one(fp_obj, T_fp, rgb, d, seq.K, iteration=2)
        torch.cuda.synchronize()
        fp_ms.append((time.perf_counter() - ts) * 1000.0)
        fp_all[f] = T_fp
        if seq.valid_gt[f]:
            fp_preds.append(T_fp)

    fp_add, fp_adds, fp_rot, fp_tr = compute_add_adds_batch(fp_preds, gts_eval, seq.model_pts)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, f"ho3d_bs_{seq_name}.npy"), bs_all)
        np.save(os.path.join(save_dir, f"ho3d_fp_{seq_name}.npy"), fp_all)

    out = {
        "sequence": seq_name,
        "object": seq.obj_name,
        "num_frames": seq.num_frames,
        "valid_gt": int(seq.valid_gt.sum()),
        "bayessurfel_zero_cad_zero_mask": {
            "add_auc": round(compute_bop_auc(bs_add, 0.1), 2),
            "adds_auc": round(compute_bop_auc(bs_adds, 0.1), 2),
            "med_rot_deg": round(float(np.median(bs_rot)), 2),
            "med_trans_mm": round(float(np.median(bs_tr)), 2),
            "mean_ms": round(float(np.mean(bs_ms)), 3),
            "med_ms": round(float(np.median(bs_ms)), 3),
            "fps_med": round(1000.0 / max(float(np.median(bs_ms)), 1e-3), 1),
            "surfels": int(tracker.active[0].sum().item()),
        },
        "foundationpose_cad_known": {
            "add_auc": round(compute_bop_auc(fp_add, 0.1), 2),
            "adds_auc": round(compute_bop_auc(fp_adds, 0.1), 2),
            "med_rot_deg": round(float(np.median(fp_rot)), 2),
            "med_trans_mm": round(float(np.median(fp_tr)), 2),
            "mean_ms": round(float(np.mean(fp_ms)), 3),
            "med_ms": round(float(np.median(fp_ms)), 3),
            "fps_med": round(1000.0 / max(float(np.median(fp_ms)), 1e-3), 1),
        },
    }
    print(f"\n=== HO3D-v3 {seq_name} ({seq.obj_name}, {seq.num_frames} frames, PURE ZERO-MASK) ===", flush=True)
    b = out["bayessurfel_zero_cad_zero_mask"]
    p = out["foundationpose_cad_known"]
    print(f"  [BayesSurfel-6D v3 ZERO-CAD+ZERO-MASK]: ADD={b['add_auc']:5.2f}% | ADD-S={b['adds_auc']:5.2f}% | rot={b['med_rot_deg']:5.1f}d | t={b['med_trans_mm']:4.1f}mm | {b['med_ms']:.2f}ms ({b['fps_med']:.0f} FPS) | surf={b['surfels']}", flush=True)
    print(f"  [FoundationPose    CAD-KNOWN         ]: ADD={p['add_auc']:5.2f}% | ADD-S={p['adds_auc']:5.2f}% | rot={p['med_rot_deg']:5.1f}d | t={p['med_trans_mm']:4.1f}mm | {p['med_ms']:.2f}ms ({p['fps_med']:.0f} FPS)", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["SM1"])
    ap.add_argument("--out", default=os.path.join(_REPO_ROOT, "results/ho3d_v3_h2h.json"))
    args = ap.parse_args()
    engine = FusedBayesSurfelCUDA()
    dino = AsyncDINOv2Stream(device="cuda")
    fp = FoundationPose5090(load_scorer=False)
    res = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            res = json.load(f)
    for s in args.seqs:
        res[s] = eval_ho3d_sequence(s, engine, dino, fp, save_dir=os.path.join(_REPO_ROOT, "results/ho3d_poses"))
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
