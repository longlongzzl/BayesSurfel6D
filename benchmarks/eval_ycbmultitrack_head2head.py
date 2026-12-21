"""Frozen BayesSurfel-PGO v8.0 Head-to-Head Real-World Benchmark on YCBMultiTrack-Real (ALL 11 seqs, 19 objs, 16,314f).

Reports exact Mean / Median / P95 / P99 latencies and preserves FoundationPose CAD-known results in the same JSON.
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

import cv2
import numpy as np
import torch

from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.foundationpose_5090 import FoundationPose5090
from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
from bayessurfel.roma_pgo import FastRoMaMatcher
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc


ROOT_REAL = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Real")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")


def eval_bayessurfel_seq(
    seq: YCBMultiTrackSequence, engine, xfeat, roma, cfg: BayesSurfelPGOConfig,
    save_poses_dir: str | None = None,
):
    K_obj = len(seq.objects)
    tracker = BayesSurfelPGOTracker(
        seq.K, H=480, W=640, K_obj=K_obj, cfg=cfg,
        filter_depth=True, cuda_engine=engine, xfeat_anchor=xfeat, roma_matcher=roma,
    )
    t0_per_obj = [int(np.argmax(seq.observable[o])) for o in seq.objects]
    T_offs: list[np.ndarray | None] = [None] * K_obj
    preds_eval = [[] for _ in range(K_obj)]
    gts_eval = [[] for _ in range(K_obj)]
    all_poses = [np.zeros((seq.num_frames, 4, 4), dtype=np.float32) for _ in range(K_obj)]
    times_ms = []

    for f in range(seq.num_frames):
        rgb = seq.get_rgb(f)
        d = seq.get_depth(f)
        masks = [seq.get_mask(f, o) for o in seq.objects]

        newly_inited = []
        for m, o in enumerate(seq.objects):
            if (not tracker.initialized[m]) and f >= t0_per_obj[m] and seq.observable[o][f]:
                Tp0 = tracker.initialize_object(m, rgb, d, masks[m])
                Tg0 = seq.get_gt_pose(f, o)
                T_offs[m] = np.linalg.inv(Tp0) @ Tg0
                preds_eval[m].append(Tp0 @ T_offs[m])
                gts_eval[m].append(Tg0)
                all_poses[m][f] = Tp0 @ T_offs[m]
                newly_inited.append(m)

        if any(tracker.initialized[m] and (m not in newly_inited) for m in range(K_obj)):
            poses, info = tracker.step(rgb, d, masks)
            times_ms.append(info["ms"])
            for m, o in enumerate(seq.objects):
                if tracker.initialized[m] and (m not in newly_inited) and T_offs[m] is not None:
                    Tp = poses[m] @ T_offs[m]
                    all_poses[m][f] = Tp
                    if seq.observable[o][f]:
                        preds_eval[m].append(Tp)
                        gts_eval[m].append(seq.get_gt_pose(f, o))
    tracker.close()

    per_obj = {}
    for m, o in enumerate(seq.objects):
        add, adds, rot, trans = compute_add_adds_batch(preds_eval[m], gts_eval[m], seq.model_pts[o])
        per_obj[o] = {
            "n_obs": len(preds_eval[m]),
            "add_auc": round(compute_bop_auc(add, 0.1), 2),
            "adds_auc": round(compute_bop_auc(adds, 0.1), 2),
            "med_rot_deg": round(float(np.median(rot)), 2),
            "med_trans_mm": round(float(np.median(trans)), 2),
            "relocs": int(tracker.reloc_count[m]),
            "surfels": int(tracker.active[m].sum().item()),
            "kfs": int(len(tracker.keyframes[m])),
        }
    if save_poses_dir:
        os.makedirs(save_poses_dir, exist_ok=True)
        for m, o in enumerate(seq.objects):
            np.save(os.path.join(save_poses_dir, f"bs_{seq.name}__{o}.npy"), all_poses[m])

    tm = np.asarray(times_ms, dtype=np.float64) if times_ms else np.array([1.0])
    wm = np.asarray(tracker.worker_ms_hist, dtype=np.float64) if tracker.worker_ms_hist else np.array([0.0])
    return {
        "sequence": seq.name,
        "K_obj": K_obj,
        "num_frames": seq.num_frames,
        "mean_ms": round(float(tm.mean()), 3),
        "med_ms": round(float(np.median(tm)), 3),
        "p95_ms": round(float(np.percentile(tm, 95)), 3),
        "p99_ms": round(float(np.percentile(tm, 99)), 3),
        "worker_ms_mean": round(float(wm.mean()), 1),
        "worker_ms_p95": round(float(np.percentile(wm, 95)), 1),
        "fps_mean": round(1000.0 / max(float(tm.mean()), 1e-3), 1),
        "fps_med": round(1000.0 / max(float(np.median(tm)), 1e-3), 1),
        "objects": per_obj,
        "seq_add_auc": round(float(np.mean([v["add_auc"] for v in per_obj.values()])), 2),
        "seq_adds_auc": round(float(np.mean([v["adds_auc"] for v in per_obj.values()])), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--out", default=os.path.join(_REPO_ROOT, "results/ycbmultitrack_real_h2h.json"))
    ap.add_argument("--save-poses", default=os.path.join(_REPO_ROOT, "results/ycb_poses"))
    args = ap.parse_args()

    all_seqs = sorted(os.listdir(ROOT_REAL))
    if args.seqs:
        all_seqs = [s for s in all_seqs if s in args.seqs]

    res = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            res = json.load(f)
    res["version"] = f"{BayesSurfelPGOTracker.VERSION} ({'Sync' if args.sync else 'Async'}, Frozen)"
    res.setdefault("bayessurfel_zero_cad", {})
    res.setdefault("foundationpose_cad_known", {})

    engine = FusedBayesSurfelCUDA()
    xfeat = GPUXFeatAnchor.get()
    roma = FastRoMaMatcher.get(res=336)
    cfg = BayesSurfelPGOConfig(async_pgo=(not args.sync))

    for sname in all_seqs:
        seq = YCBMultiTrackSequence(os.path.join(ROOT_REAL, sname), ROOT_MODELS)
        r_bs = eval_bayessurfel_seq(seq, engine, xfeat, roma, cfg, save_poses_dir=args.save_poses)
        res["bayessurfel_zero_cad"][sname] = r_bs
        print(
            f"[{sname[:42]:42s} K={r_bs['K_obj']}] ADD={r_bs['seq_add_auc']:5.2f}% ADD-S={r_bs['seq_adds_auc']:5.2f}% | "
            f"Mean={r_bs['fps_mean']:5.1f} FPS ({r_bs['mean_ms']:5.2f}ms) | Med={r_bs['fps_med']:5.1f} FPS | P95={r_bs['p95_ms']:4.1f}ms P99={r_bs['p99_ms']:4.1f}ms",
            flush=True,
        )
        for o, ov in r_bs["objects"].items():
            print(f"    - {o:22s}: ADD={ov['add_auc']:5.2f}% ADD-S={ov['adds_auc']:5.2f}% rot={ov['med_rot_deg']:5.1f}d t={ov['med_trans_mm']:4.1f}mm reloc={ov['relocs']} kf={ov['kfs']}", flush=True)

        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    all_objs = [ov for sv in res["bayessurfel_zero_cad"].values() for ov in sv["objects"].values()]
    svs = list(res["bayessurfel_zero_cad"].values())
    res["summary_v81"] = {
        "n_seqs": len(svs),
        "n_objs": len(all_objs),
        "obj_mean_add_auc": round(float(np.mean([x["add_auc"] for x in all_objs])), 2),
        "obj_mean_adds_auc": round(float(np.mean([x["adds_auc"] for x in all_objs])), 2),
        "seq_mean_add_auc": round(float(np.mean([s["seq_add_auc"] for s in svs])), 2),
        "seq_mean_adds_auc": round(float(np.mean([s["seq_adds_auc"] for s in svs])), 2),
        "mean_fps_mean": round(float(np.mean([s["fps_mean"] for s in svs])), 1),
        "mean_fps_med": round(float(np.mean([s["fps_med"] for s in svs])), 1),
        "mean_p95_ms": round(float(np.mean([s.get("p95_ms", 0.0) for s in svs])), 2),
        "mean_p99_ms": round(float(np.mean([s.get("p99_ms", 0.0) for s in svs])), 2),
        "mean_worker_ms_mean": round(float(np.mean([s.get("worker_ms_mean", 0.0) for s in svs])), 1),
        "mean_worker_ms_p95": round(float(np.mean([s.get("worker_ms_p95", 0.0) for s in svs])), 1),
    }
    res.pop("summary_v80", None)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    s = res["summary_v81"]
    print(
        f"\n>>> YCBMultiTrack-Real ALL ({s['n_seqs']} seqs, {s['n_objs']} objs, {res['version']}): "
        f"19-obj ADD={s['obj_mean_add_auc']:.2f}% / ADD-S={s['obj_mean_adds_auc']:.2f}% | "
        f"Mean={s['mean_fps_mean']:.1f} FPS / Med={s['mean_fps_med']:.1f} FPS | P95={s['mean_p95_ms']:.1f}ms P99={s['mean_p99_ms']:.1f}ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
