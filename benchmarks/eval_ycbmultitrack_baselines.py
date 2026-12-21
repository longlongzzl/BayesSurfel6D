"""Evaluate Competing Zero-CAD Baselines (KinectFusion-ICP & BundleTrack-XFeat Pose-Graph)
   across ALL 11 Real YCBMultiTrack-Real sequences (16,314 frames) on the EXACT SAME RTX 5090!
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import os
import sys

sys.path.insert(0, _REPO_ROOT)

import numpy as np

from bayessurfel.baselines_5090 import BundleTrackBaseline, KinectFusionICPBaseline
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc

ROOT_REAL = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Real")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")


def eval_baseline_seq(seq: YCBMultiTrackSequence, method: str, xfeat=None, save_poses_dir: str | None = None):
    K_obj = len(seq.objects)
    if method == "icp":
        trk = KinectFusionICPBaseline(seq.K, H=480, W=640, K_obj=K_obj)
    elif method == "bundletrack":
        trk = BundleTrackBaseline(seq.K, H=480, W=640, K_obj=K_obj, xfeat_anchor=xfeat)
    else:
        raise ValueError(method)

    t0s = [int(np.argmax(seq.observable[o])) for o in seq.objects]
    T_offs = [None] * K_obj
    preds_eval = [[] for _ in range(K_obj)]
    gts_eval = [[] for _ in range(K_obj)]
    all_poses = [np.zeros((seq.num_frames, 4, 4), dtype=np.float32) for _ in range(K_obj)]
    times_ms = []

    for f in range(seq.num_frames):
        rgb, d = seq.get_rgb(f), seq.get_depth(f)
        masks = [seq.get_mask(f, o) for o in seq.objects]
        newly = []
        for m, o in enumerate(seq.objects):
            if (not trk.initialized[m]) and f >= t0s[m] and seq.observable[o][f]:
                Tp0 = trk.initialize_object(m, rgb, d, masks[m])
                Tg0 = seq.get_gt_pose(f, o)
                T_offs[m] = np.linalg.inv(Tp0) @ Tg0
                preds_eval[m].append(Tp0 @ T_offs[m]); gts_eval[m].append(Tg0)
                all_poses[m][f] = Tp0 @ T_offs[m]
                newly.append(m)
        if any(trk.initialized[m] and (m not in newly) for m in range(K_obj)):
            poses, info = trk.step(rgb, d, masks)
            times_ms.append(info["ms"])
            for m, o in enumerate(seq.objects):
                if trk.initialized[m] and (m not in newly) and T_offs[m] is not None:
                    Tp = poses[m] @ T_offs[m]
                    all_poses[m][f] = Tp
                    if seq.observable[o][f]:
                        preds_eval[m].append(Tp); gts_eval[m].append(seq.get_gt_pose(f, o))

    per_obj = {}
    for m, o in enumerate(seq.objects):
        add, adds, rot, tr = compute_add_adds_batch(preds_eval[m], gts_eval[m], seq.model_pts[o])
        per_obj[o] = {
            "n_obs": len(preds_eval[m]),
            "add_auc": round(compute_bop_auc(add, 0.1), 2),
            "adds_auc": round(compute_bop_auc(adds, 0.1), 2),
            "med_rot_deg": round(float(np.median(rot)), 2),
            "med_trans_mm": round(float(np.median(tr)), 2),
        }
    if save_poses_dir:
        os.makedirs(save_poses_dir, exist_ok=True)
        for m, o in enumerate(seq.objects):
            np.save(os.path.join(save_poses_dir, f"{method}_{seq.name}__{o}.npy"), all_poses[m])

    return {
        "sequence": seq.name,
        "K_obj": K_obj,
        "num_frames": seq.num_frames,
        "mean_ms": round(float(np.mean(times_ms)), 3) if times_ms else 0.0,
        "med_ms": round(float(np.median(times_ms)), 3) if times_ms else 0.0,
        "fps_mean": round(1000.0 / max(float(np.mean(times_ms)), 1e-3), 1) if times_ms else 0.0,
        "fps_med": round(1000.0 / max(float(np.median(times_ms)), 1e-3), 1) if times_ms else 0.0,
        "objects": per_obj,
        "seq_add_auc": round(float(np.mean([v["add_auc"] for v in per_obj.values()])), 2),
        "seq_adds_auc": round(float(np.mean([v["adds_auc"] for v in per_obj.values()])), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["icp", "bundletrack"])
    ap.add_argument("--out", default=os.path.join(_REPO_ROOT, "results/ycbmultitrack_real_baselines.json"))
    ap.add_argument("--save-poses", default=os.path.join(_REPO_ROOT, "results/ycb_poses"))
    args = ap.parse_args()

    seqs = sorted([d for d in os.listdir(ROOT_REAL) if os.path.isdir(os.path.join(ROOT_REAL, d))])
    res = {}
    if os.path.exists(args.out):
        res = json.load(open(args.out))
    xfeat = GPUXFeatAnchor.get() if "bundletrack" in args.methods else None

    for meth in args.methods:
        res.setdefault(meth, {})
        print(f"\n================ BASELINE: {meth.upper()} (ALL {len(seqs)} SEQS) ================", flush=True)
        for s in seqs:
            seq = YCBMultiTrackSequence(os.path.join(ROOT_REAL, s), ROOT_MODELS)
            r = eval_baseline_seq(seq, meth, xfeat=xfeat, save_poses_dir=args.save_poses)
            res[meth][s] = r
            print(f"  [{meth:11s}] {s:58s} | ADD={r['seq_add_auc']:5.2f}% | ADD-S={r['seq_adds_auc']:5.2f}% | {r['fps_med']:4.0f}/{r['fps_mean']:4.0f} FPS", flush=True)
            with open(args.out, "w") as fp:
                json.dump(res, fp, indent=2)

    print(f"\nSaved baseline results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
