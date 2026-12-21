"""Large-Batch Official HO3D-v3 (All Available Evaluation Sequences, up to 13/13) 4-Method Live SOTA Benchmark!

Runs 4 LIVE trackers on the EXACT SAME RTX 5090 under PURE ZERO-MASK-AFTER-FRAME-0 protocol:
  1. BayesSurfel-6D v4.2 (ZERO-CAD + ZERO-MASK after f0)
  2. Official NVlabs FoundationPose (CAD-Known, ZERO-MASK after f0)
  3. BundleTrack-XFeat (ZERO-CAD Keyframe Pose-Graph + ICP, IROS 2021 GPU port)
  4. KinectFusion-ICP (ZERO-CAD baseline)

Also saves per-frame poses for all 4 methods so we can render upgraded 4-panel HO3D comparison videos!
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
from bayessurfel.baselines_5090 import BundleTrackBaseline, KinectFusionICPBaseline
from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.foundationpose_5090 import FoundationPose5090
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.real_tracker import RealWorldBayesSurfelTracker
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch, compute_bop_auc


ROOT_HO3D = os.path.join(_REPO_ROOT, "datasets/HO3D_v3/evaluation")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")


def is_seq_complete(seq_dir: str) -> bool:
    for sub in ("rgb", "depth", "meta"):
        if not os.path.isdir(os.path.join(seq_dir, sub)):
            return False
    n_rgb = len(os.listdir(os.path.join(seq_dir, "rgb")))
    n_dep = len(os.listdir(os.path.join(seq_dir, "depth")))
    n_met = len(os.listdir(os.path.join(seq_dir, "meta")))
    return n_rgb >= 200 and n_dep >= n_rgb - 5 and n_met >= n_rgb - 5


def eval_one_ho3d(seq_name: str, engine, dino, xfeat, fp, save_dir: str | None = None):
    seq = HO3DSequence(os.path.join(ROOT_HO3D, seq_name), ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgb0, d0 = seq.get_rgb(t0), seq.get_depth(t0)
    m0 = seq.get_init_mask(t0, fp)
    Tg0 = seq.gt_poses[t0]
    H, W = rgb0.shape[:2]

    # Preload valid RGB-D frames once (fast, ~1500 frames fits easily in RAM!)
    rgbs, deps = [], []
    for f in range(t0, seq.num_frames):
        rgbs.append(seq.get_rgb(f))
        deps.append(seq.get_depth(f))
    gts_eval = [seq.gt_poses[f] for f in range(t0, seq.num_frames) if seq.valid_gt[f]]
    valid_rel = [f - t0 for f in range(t0, seq.num_frames) if seq.valid_gt[f]]

    def score_preds(preds_rel, ms_list):
        preds_v = [preds_rel[i] for i in valid_rel]
        a, s, r, tr = compute_add_adds_batch(preds_v, gts_eval, seq.model_pts)
        return {
            "add_auc": round(compute_bop_auc(a, 0.1), 2),
            "adds_auc": round(compute_bop_auc(s, 0.1), 2),
            "med_rot_deg": round(float(np.median(r)), 2),
            "med_trans_mm": round(float(np.median(tr)), 2),
            "mean_ms": round(float(np.mean(ms_list)), 3),
            "med_ms": round(float(np.median(ms_list)), 3),
            "fps_med": round(1000.0 / max(float(np.median(ms_list)), 1e-3), 1),
            "fps_mean": round(1000.0 / max(float(np.mean(ms_list)), 1e-3), 1),
        }

    # 1. BayesSurfel-6D v4.2 (ZERO-CAD + PURE ZERO-MASK AFTER f0!)
    trk = RealWorldBayesSurfelTracker(
        seq.K, H=H, W=W, K_obj=1, filter_depth=True, use_masks_after_init=False,
        w_sil=0.0, dino_stream=dino, cuda_engine=engine, xfeat_anchor=xfeat,
    )
    Tp0 = trk.initialize_object(0, rgbs[0], deps[0], m0)
    T_off = np.linalg.inv(Tp0) @ Tg0
    bs_rel, bs_ms = [Tp0 @ T_off], []
    for i in range(1, len(rgbs)):
        poses, info = trk.step(rgbs[i], deps[i], masks_u8=None)
        bs_ms.append(info["ms"])
        bs_rel.append(poses[0] @ T_off)
    res_bs = score_preds(bs_rel, bs_ms)
    res_bs["surfels"] = int(trk.active[0].sum().item())
    res_bs["relocs"] = int(trk.reloc_count[0])

    # 2. Official FoundationPose (CAD-Known, ZERO-MASK after f0)
    fp_obj = fp.prepare_object(seq.mesh_path)
    T_fp = Tg0.copy()
    fp_rel, fp_ms = [T_fp.copy()], []
    for i in range(1, len(rgbs)):
        torch.cuda.synchronize(); ts = time.perf_counter()
        T_fp = fp.track_one(fp_obj, T_fp, rgbs[i], deps[i], seq.K, iteration=2)
        torch.cuda.synchronize(); fp_ms.append((time.perf_counter() - ts) * 1000.0)
        fp_rel.append(T_fp.copy())
    res_fp = score_preds(fp_rel, fp_ms)

    # 3. BundleTrack-XFeat (ZERO-CAD, ZERO-MASK after f0)
    bt = BundleTrackBaseline(seq.K, H=H, W=W, K_obj=1, xfeat_anchor=xfeat)
    bt0 = bt.initialize_object(0, rgbs[0], deps[0], m0)
    T_off_bt = np.linalg.inv(bt0) @ Tg0
    bt_rel, bt_ms = [bt0 @ T_off_bt], []
    for i in range(1, len(rgbs)):
        poses_bt, info_bt = bt.step(rgbs[i], deps[i], None)
        bt_ms.append(info_bt["ms"])
        bt_rel.append(poses_bt[0] @ T_off_bt)
    res_bt = score_preds(bt_rel, bt_ms)

    # 4. KinectFusion-ICP (ZERO-CAD, ZERO-MASK after f0)
    icp = KinectFusionICPBaseline(seq.K, H=H, W=W, K_obj=1)
    i0 = icp.initialize_object(0, rgbs[0], deps[0], m0)
    T_off_i = np.linalg.inv(i0) @ Tg0
    icp_rel, icp_ms = [i0 @ T_off_i], []
    for i in range(1, len(rgbs)):
        poses_i, info_i = icp.step(rgbs[i], deps[i], None)
        icp_ms.append(info_i["ms"])
        icp_rel.append(poses_i[0] @ T_off_i)
    res_icp = score_preds(icp_rel, icp_ms)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for tag, rel_list in [("bs", bs_rel), ("fp", fp_rel), ("bt", bt_rel), ("icp", icp_rel)]:
            arr = np.zeros((seq.num_frames, 4, 4), dtype=np.float32)
            for idx_r, T in enumerate(rel_list):
                arr[t0 + idx_r] = T
            np.save(os.path.join(save_dir, f"ho3d_{tag}_{seq_name}.npy"), arr)

    out = {
        "sequence": seq_name,
        "object": seq.obj_name,
        "num_frames": seq.num_frames,
        "valid_gt": int(seq.valid_gt.sum()),
        "bayessurfel_v42": res_bs,
        "foundationpose_cad": res_fp,
        "bundletrack_xfeat": res_bt,
        "kinectfusion_icp": res_icp,
    }
    print(f"\n=== HO3D-v3 {seq_name} ({seq.obj_name}, {seq.num_frames}f, PURE ZERO-MASK) ===", flush=True)
    for tag, d in [
        ("BayesSurfel-6D v4.2 (ZERO-CAD)", res_bs),
        ("FoundationPose      (CAD-KNOWN)", res_fp),
        ("BundleTrack-XFeat   (ZERO-CAD)", res_bt),
        ("KinectFusion-ICP    (ZERO-CAD)", res_icp),
    ]:
        print(f"  [{tag}]: ADD={d['add_auc']:5.2f}% | ADD-S={d['adds_auc']:5.2f}% | rot={d['med_rot_deg']:5.1f}d | t={d['med_trans_mm']:5.1f}mm | {d['fps_med']:4.0f}/{d['fps_mean']:4.0f} FPS", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=os.path.join(_REPO_ROOT, "results/ho3d_v3_all13_sota.json"))
    args = ap.parse_args()

    all_avail = sorted([d for d in os.listdir(ROOT_HO3D) if is_seq_complete(os.path.join(ROOT_HO3D, d))])
    seqs = args.seqs if args.seqs else all_avail
    print(f"Complete HO3D-v3 sequences found ({len(all_avail)}/13): {all_avail}", flush=True)

    res = {}
    if os.path.exists(args.out):
        res = json.load(open(args.out))
    res.setdefault("sequences", {})

    engine = FusedBayesSurfelCUDA()
    dino = AsyncDINOv2Stream(device="cuda")
    xfeat = GPUXFeatAnchor.get()
    fp = FoundationPose5090(load_scorer=False)

    for s in seqs:
        if (not args.force) and (s in res["sequences"]):
            print(f"Skipping cached {s}", flush=True)
            continue
        res["sequences"][s] = eval_one_ho3d(s, engine, dino, xfeat, fp, save_dir=os.path.join(_REPO_ROOT, "results/ho3d_poses"))
        # Recompute aggregate means
        sd = res["sequences"]
        done_keys = sorted(sd.keys())
        agg = {}
        for m in ("bayessurfel_v42", "foundationpose_cad", "bundletrack_xfeat", "kinectfusion_icp"):
            agg[m] = {
                "mean_add_auc": round(float(np.mean([sd[k][m]["add_auc"] for k in done_keys])), 2),
                "mean_adds_auc": round(float(np.mean([sd[k][m]["adds_auc"] for k in done_keys])), 2),
                "mean_fps_med": round(float(np.mean([sd[k][m]["fps_med"] for k in done_keys])), 1),
                "mean_fps_mean": round(float(np.mean([sd[k][m]["fps_mean"] for k in done_keys])), 1),
                "num_seqs": len(done_keys),
            }
        res["summary"] = agg
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    if "summary" in res:
        print(f"\n================ HO3D-v3 SUMMARY ({len(res['sequences'])} SEQS, PURE ZERO-MASK) ================", flush=True)
        for m, v in res["summary"].items():
            print(f"  {m:20s}: ADD={v['mean_add_auc']:5.2f}% | ADD-S={v['mean_adds_auc']:5.2f}% | {v['mean_fps_med']:4.0f}/{v['mean_fps_mean']:4.0f} FPS", flush=True)


if __name__ == "__main__":
    main()
