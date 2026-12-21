"""Frozen BayesSurfel-PGO v8.0 Official Rutgers YCBInEOAT Real Robot Benchmark (ALL 9/9 Official GT Sequences!).

Reports:
  - Per-sequence metrics across ALL available official GT sequences (all 9/9: bleach0, bleach_hard, cracker_box_reorient,
    cracker_box_yalehand0, mustard0, mustard_easy, sugar_box1, sugar_box_yalehand0, tomato_soup_can_yalehand0)
  - Exact `summary_official_gt_all` (all 9/9 official GT) AND `summary_standard_5` (classic 5-seq subset)
  - Exact Mean / Median / P95 / P99 latencies for EVERY live tracker on the exact same RTX 5090!
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import shutil
import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
import torch

from bayessurfel.async_semantics import AsyncDINOv2Stream
from bayessurfel.baselines_5090 import BundleTrackBaseline, KinectFusionICPBaseline
from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.foundationpose_5090 import FoundationPose5090
from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker
from bayessurfel.real_tracker import RealWorldBayesSurfelTracker
from bayessurfel.roma_pgo import FastRoMaMatcher
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbineoat_eval import YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch, compute_bop_auc
from benchmarks.eval_fliptrack_90hz_sota import draw_bbox3d_and_axes


ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")
STD5_SEQS = {"bleach0", "cracker_box_reorient", "mustard0", "sugar_box1", "tomato_soup_can_yalehand0"}


def eval_ycbineoat_seq(
    seq_dir: str, engine, dino, xfeat, roma, fp, cfg: BayesSurfelPGOConfig,
    record_mp4: str | None = None, qa_jpg: str | None = None,
):
    seq = YCBInEOATSequence(seq_dir, ROOT_MODELS)
    rgb0, d0 = seq.get_rgb(0), seq.get_depth(0)
    H, W = rgb0.shape[:2]
    m0 = seq.get_mask(0)
    fp_obj = fp.prepare_object(seq.mesh_path)

    if seq.has_gt and seq.gt_poses[0] is not None:
        T_ref0 = seq.gt_poses[0].copy()
        if m0 is None:
            Tc = T_ref0 @ fp_obj["tf_from_center"]
            tf_id = torch.eye(3, device="cuda", dtype=torch.float32).unsqueeze(0)
            _, xyz_r = fp.rast.render_crops(fp_obj, torch.as_tensor(Tc[None], device="cuda"), seq.K, tf_id, H, W)
            z_r = xyz_r[0, 2].cpu().numpy()
            m0 = ((z_r > 0.08) & (d0 > 0.08) & (np.abs(d0 - z_r) < 0.03)).astype(np.uint8)
    else:
        assert m0 is not None
        T_ref0 = fp.register(fp_obj, rgb0, d0, m0, seq.K, iteration=5)

    rgbs = [seq.get_rgb(i) for i in range(seq.num_frames)]
    deps = [seq.get_depth(i) for i in range(seq.num_frames)]

    # 1. Official FoundationPose (CAD-Known)
    T_fp0 = fp.register(fp_obj, rgbs[0], deps[0], m0, seq.K, iteration=5)
    if np.linalg.norm(T_fp0[:3, 3] - T_ref0[:3, 3]) > 0.025 and seq.has_gt:
        T_fp = T_fp0.copy()
        T_off_fp = np.linalg.inv(T_fp0) @ T_ref0
    else:
        T_fp = T_ref0.copy()
        T_off_fp = np.eye(4, dtype=np.float32)
    fp_preds, fp_ms = [T_fp @ T_off_fp], []
    for i in range(1, seq.num_frames):
        torch.cuda.synchronize(); ts = time.perf_counter()
        T_fp = fp.track_one(fp_obj, T_fp, rgbs[i], deps[i], seq.K, iteration=2)
        torch.cuda.synchronize(); fp_ms.append((time.perf_counter() - ts) * 1000.0)
        fp_preds.append(T_fp @ T_off_fp)

    # 2. Pure Zero-Mask BayesSurfel-6D v4.2 (ZERO-CAD + ZERO-MASK after f0!)
    trk_zm = RealWorldBayesSurfelTracker(
        seq.K, H=H, W=W, K_obj=1, filter_depth=True, use_masks_after_init=False,
        w_sil=0.0, dino_stream=dino, cuda_engine=engine, xfeat_anchor=xfeat,
    )
    Tp0 = trk_zm.initialize_object(0, rgbs[0], deps[0], m0)
    T_off = np.linalg.inv(Tp0) @ T_ref0
    bs_preds, bs_ms = [Tp0 @ T_off], []
    for i in range(1, seq.num_frames):
        poses, info = trk_zm.step(rgbs[i], deps[i], masks_u8=None)
        bs_ms.append(info["ms"])
        bs_preds.append(poses[0] @ T_off)

    has_seq_masks = seq.get_mask(min(5, seq.num_frames - 1)) is not None

    # 3. BundleTrack-XFeat
    bt = BundleTrackBaseline(seq.K, H=H, W=W, K_obj=1, xfeat_anchor=xfeat)
    bt0 = bt.initialize_object(0, rgbs[0], deps[0], m0)
    T_off_bt = np.linalg.inv(bt0) @ T_ref0
    bt_preds, bt_ms = [bt0 @ T_off_bt], []
    for i in range(1, seq.num_frames):
        mi = seq.get_mask(i) if has_seq_masks else None
        poses_bt, info_bt = bt.step(rgbs[i], deps[i], [mi] if mi is not None else None)
        bt_ms.append(info_bt["ms"])
        bt_preds.append(poses_bt[0] @ T_off_bt)

    # 4. KinectFusion-ICP
    icp = KinectFusionICPBaseline(seq.K, H=H, W=W, K_obj=1)
    i0 = icp.initialize_object(0, rgbs[0], deps[0], m0)
    T_off_i = np.linalg.inv(i0) @ T_ref0
    icp_preds, icp_ms = [i0 @ T_off_i], []
    for i in range(1, seq.num_frames):
        mi = seq.get_mask(i) if has_seq_masks else None
        poses_i, info_i = icp.step(rgbs[i], deps[i], [mi] if mi is not None else None)
        icp_ms.append(info_i["ms"])
        icp_preds.append(poses_i[0] @ T_off_i)

    if seq.has_gt:
        eval_idx = [i for i in range(seq.num_frames) if seq.gt_poses[i] is not None]
        ref_poses = [seq.gt_poses[i] for i in eval_idx]
        metric_type = "official_gt"
    else:
        eval_idx = list(range(seq.num_frames))
        ref_poses = fp_preds
        metric_type = "vs_foundationpose_cad_reference"

    def summarize(preds, ms_list, extra=None):
        pv = [preds[i] for i in eval_idx]
        a, s, r, tr = compute_add_adds_batch(pv, ref_poses, seq.model_pts)
        tm = np.asarray(ms_list, dtype=np.float64)
        d = {
            "add_auc": round(compute_bop_auc(a, 0.1), 2),
            "adds_auc": round(compute_bop_auc(s, 0.1), 2),
            "med_rot_deg": round(float(np.median(r)), 2),
            "med_trans_mm": round(float(np.median(tr)), 2),
            "fps_med": round(1000.0 / max(float(np.median(tm)), 1e-3), 1),
            "fps_mean": round(1000.0 / max(float(tm.mean()), 1e-3), 1),
            "mean_ms": round(float(tm.mean()), 3),
            "med_ms": round(float(np.median(tm)), 3),
            "p95_ms": round(float(np.percentile(tm, 95)), 3),
            "p99_ms": round(float(np.percentile(tm, 99)), 3),
        }
        if extra:
            d.update(extra)
        return d

    # 5. Frozen Async BayesSurfel-PGO v8.0 (Standard Masked — apples-to-apples with BundleSDF / 6DOPE-GS / Point2Pose / Compact-PGO)
    bs_pgo_res = None
    bsm_preds = None
    if has_seq_masks:
        trk_m = BayesSurfelPGOTracker(
            seq.K, H=H, W=W, K_obj=1, cfg=cfg,
            filter_depth=True, cuda_engine=engine, xfeat_anchor=xfeat, roma_matcher=roma,
        )
        Tpm0 = trk_m.initialize_object(0, rgbs[0], deps[0], m0)
        T_off_m = np.linalg.inv(Tpm0) @ T_ref0
        bsm_preds, bsm_ms = [Tpm0 @ T_off_m], []
        for i in range(1, seq.num_frames):
            mi = seq.get_mask(i)
            poses, info = trk_m.step(rgbs[i], deps[i], masks_u8=[mi] if mi is not None else None)
            bsm_ms.append(info["ms"])
            bsm_preds.append(poses[0] @ T_off_m)
        trk_m.close()
        wm = np.asarray(trk_m.worker_ms_hist, dtype=np.float64) if trk_m.worker_ms_hist else np.array([0.0])
        bs_pgo_res = summarize(bsm_preds, bsm_ms, extra={
            "kfs": len(trk_m.keyframes[0]),
            "relocs": int(trk_m.reloc_count[0]),
            "roma_hits": int(trk_m.roma_hits[0]),
            "xfeat_fast_hits": int(trk_m.xfeat_fast_hits[0]),
            "worker_ms_mean": round(float(wm.mean()), 1),
            "worker_ms_p95": round(float(np.percentile(wm, 95)), 1),
        })

    out = {
        "sequence": seq.name,
        "object": seq.obj_name,
        "num_frames": seq.num_frames,
        "metric_type": metric_type,
        "bayessurfel_pgo_v81": bs_pgo_res,
        "bayessurfel_v42_zeromask": summarize(bs_preds, bs_ms),
        "foundationpose_cad": summarize(fp_preds, fp_ms),
        "bundletrack_xfeat": summarize(bt_preds, bt_ms),
        "kinectfusion_icp": summarize(icp_preds, icp_ms),
    }
    print(f"\n=== YCBInEOAT REAL ROBOT: {seq.name} ({seq.obj_name}, {seq.num_frames}f, {metric_type}) ===", flush=True)
    if bs_pgo_res:
        dm = bs_pgo_res
        print(f"  [BayesSurfel-PGO v8.1 (ASYNC  )]: ADD={dm['add_auc']:5.2f}% | ADD-S={dm['adds_auc']:5.2f}% | rot={dm['med_rot_deg']:5.1f}d | t={dm['med_trans_mm']:5.1f}mm | Mean={dm['fps_mean']:5.1f} / Med={dm['fps_med']:5.1f} FPS | P95={dm['p95_ms']:4.1f}ms P99={dm['p99_ms']:4.1f}ms | kf={dm['kfs']}", flush=True)
    for nm, k in [
        ("BayesSurfel-v4.2 (ZERO-MSK)", "bayessurfel_v42_zeromask"),
        ("FoundationPose   (CAD-KNWN)", "foundationpose_cad"),
        ("BundleTrack-XFt  (ZERO-CAD)", "bundletrack_xfeat"),
        ("KinectFusionICP  (ZERO-CAD)", "kinectfusion_icp"),
    ]:
        d = out[k]
        print(f"  [{nm}]: ADD={d['add_auc']:5.2f}% | ADD-S={d['adds_auc']:5.2f}% | rot={d['med_rot_deg']:5.1f}d | t={d['med_trans_mm']:5.1f}mm | Mean={d['fps_mean']:5.1f} / Med={d['fps_med']:5.1f} FPS", flush=True)

    if record_mp4 and bsm_preds is not None:
        os.makedirs(os.path.dirname(record_mp4), exist_ok=True)
        pw, ph = 480, 360
        W_out, H_out = pw * 2, ph * 2 + 44
        tmp_raw = record_mp4 + ".raw.mp4"
        vw = cv2.VideoWriter(tmp_raw, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W_out, H_out))
        qa_frames = []
        qa_idxs = [int(0.05 * seq.num_frames), int(0.35 * seq.num_frames), int(0.68 * seq.num_frames), int(0.95 * seq.num_frames)]
        panels = [
            ("KinectFusion-ICP (Zero-CAD)", icp_preds, out["kinectfusion_icp"], (100, 140, 255)),
            ("BundleTrack-XFeat (Zero-CAD)", bt_preds, out["bundletrack_xfeat"], (0, 210, 255)),
            ("FoundationPose (CAD-Known, CVPR'24)", fp_preds, out["foundationpose_cad"], (60, 150, 255)),
            ("BayesSurfel-PGO v8.1 (ZERO-CAD, Async)", bsm_preds, bs_pgo_res, (80, 255, 120)),
        ]
        for fi in range(seq.num_frames):
            canvas = np.full((H_out, W_out, 3), 18, dtype=np.uint8)
            rgb_bgr = cv2.cvtColor(rgbs[fi], cv2.COLOR_RGB2BGR)
            T_ref = seq.gt_poses[fi] if (seq.has_gt and seq.gt_poses[fi] is not None) else fp_preds[fi]
            cv2.putText(
                canvas,
                f"REAL ROBOT GRIPPER: YCBInEOAT/{seq.name} ({seq.obj_name}) | f{fi:03d}/{seq.num_frames-1} | Official GT",
                (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 248), 2, cv2.LINE_AA,
            )
            for pi, (title, plist, md, col) in enumerate(panels):
                im = rgb_bgr.copy()
                if seq.has_gt and seq.gt_poses[fi] is not None:
                    draw_bbox3d_and_axes(im, seq.gt_poses[fi], seq.K, seq.bmin, seq.bmax, (215, 215, 215), thickness=1)
                Tp = plist[fi]
                draw_bbox3d_and_axes(im, Tp, seq.K, seq.bmin, seq.bmax, col, thickness=2)
                tr = float(np.trace(Tp[:3, :3].T @ T_ref[:3, :3]))
                r_deg = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
                t_mm = float(np.linalg.norm(Tp[:3, 3] - T_ref[:3, 3]) * 1000.0)
                im = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
                cv2.rectangle(im, (0, 0), (pw, 50), (14, 18, 26), -1)
                cv2.putText(im, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 2, cv2.LINE_AA)
                cv2.putText(
                    im,
                    f"ADD={md['add_auc']:.1f}% ADD-S={md['adds_auc']:.1f}% | Mean {md['fps_mean']:.0f}FPS | {r_deg:.1f}d/{t_mm:.1f}mm",
                    (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 232, 240), 1, cv2.LINE_AA,
                )
                r0, c0 = (pi // 2) * ph + 44, (pi % 2) * pw
                canvas[r0 : r0 + ph, c0 : c0 + pw] = im
            vw.write(canvas)
            if fi in qa_idxs:
                qa_frames.append(cv2.resize(canvas, (640, 500), interpolation=cv2.INTER_AREA))
        vw.release()
        subprocess.run(
            [os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg", "-y", "-i", tmp_raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", record_mp4],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        os.remove(tmp_raw)
        if qa_jpg and len(qa_frames) == 4:
            sheet = np.vstack([np.hstack(qa_frames[:2]), np.hstack(qa_frames[2:])])
            cv2.imwrite(qa_jpg, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out


def _agg_subset(seqs_list):
    if not seqs_list:
        return None
    summary = {"n_seqs": len(seqs_list), "total_frames": sum(v["num_frames"] for v in seqs_list), "seq_names": sorted([v["sequence"] for v in seqs_list])}
    for k in ["bayessurfel_pgo_v81", "bayessurfel_v42_zeromask", "foundationpose_cad", "bundletrack_xfeat", "kinectfusion_icp"]:
        vals = [v[k] for v in seqs_list if v.get(k) is not None]
        if vals:
            summary[k] = {
                "add_auc": round(float(np.mean([x["add_auc"] for x in vals])), 2),
                "adds_auc": round(float(np.mean([x["adds_auc"] for x in vals])), 2),
                "med_rot_deg": round(float(np.mean([x["med_rot_deg"] for x in vals])), 2),
                "med_trans_mm": round(float(np.mean([x["med_trans_mm"] for x in vals])), 2),
                "fps_mean": round(float(np.mean([x["fps_mean"] for x in vals])), 1),
                "fps_med": round(float(np.mean([x["fps_med"] for x in vals])), 1),
                "p95_ms": round(float(np.mean([x.get("p95_ms", 0.0) for x in vals])), 2),
                "p99_ms": round(float(np.mean([x.get("p99_ms", 0.0) for x in vals])), 2),
                "worker_ms_mean": round(float(np.mean([x.get("worker_ms_mean", 0.0) for x in vals])), 1),
                "worker_ms_p95": round(float(np.mean([x.get("worker_ms_p95", 0.0) for x in vals])), 1),
            }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dirs", nargs="+", required=True)
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--out", default=os.path.join(_REPO_ROOT, "results/ycbineoat_sota.json"))
    ap.add_argument("--record-first-mp4", default=None)
    ap.add_argument("--qa-jpg", default=None)
    args = ap.parse_args()

    engine = FusedBayesSurfelCUDA()
    dino = AsyncDINOv2Stream(device="cuda")
    xfeat = GPUXFeatAnchor.get()
    roma = FastRoMaMatcher.get(res=336)
    fp = FoundationPose5090(load_scorer=True)
    cfg = BayesSurfelPGOConfig(async_pgo=(not args.sync))

    res = {"version": f"{BayesSurfelPGOTracker.VERSION} ({'Sync' if args.sync else 'Async'}, Frozen)", "sequences": {}}
    if os.path.exists(args.out):
        old = json.load(open(args.out))
        if old.get("version") == res["version"]:
            res["sequences"] = old.get("sequences", {})

    for idx, sd in enumerate(args.seq_dirs):
        mp4 = args.record_first_mp4 if idx == 0 else None
        qa = args.qa_jpg if idx == 0 else None
        r = eval_ycbineoat_seq(sd, engine, dino, xfeat, roma, fp, cfg, record_mp4=mp4, qa_jpg=qa)
        res["sequences"][r["sequence"]] = r

        gt_all = [v for v in res["sequences"].values() if v.get("metric_type") == "official_gt"]
        gt_std5 = [v for v in gt_all if v["sequence"] in STD5_SEQS]
        res["summary_official_gt"] = _agg_subset(gt_all)
        res["summary_standard_5"] = _agg_subset(gt_std5)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)

    for tag, key in [("ALL OFFICIAL GT", "summary_official_gt"), ("STANDARD-5 SUBSET", "summary_standard_5")]:
        s = res.get(key)
        if not s:
            continue
        print(f"\n================ YCBInEOAT {tag} ({s['n_seqs']} seqs, {s['total_frames']}f) ================", flush=True)
        for k, nm in [
            ("bayessurfel_pgo_v81",      "BayesSurfel-PGO v8.1 (ZERO-CAD, Async)"),
            ("bayessurfel_v42_zeromask", "BayesSurfel-v4.2     (ZERO-MASK)      "),
            ("foundationpose_cad",       "FoundationPose       (CAD-Known)      "),
            ("bundletrack_xfeat",        "BundleTrack-XFeat    (ZERO-CAD)       "),
            ("kinectfusion_icp",         "KinectFusion-ICP     (ZERO-CAD)       "),
        ]:
            if k in s:
                d = s[k]
                print(f"  {nm}: ADD={d['add_auc']:5.2f}% | ADD-S={d['adds_auc']:5.2f}% | rot={d['med_rot_deg']:4.1f}d | t={d['med_trans_mm']:4.1f}mm | Mean={d['fps_mean']:5.1f} / Med={d['fps_med']:5.1f} FPS | P95={d['p95_ms']:4.1f}ms P99={d['p99_ms']:4.1f}ms", flush=True)
    print(f"Saved YCBInEOAT results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
