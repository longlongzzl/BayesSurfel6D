"""Phase 4 Read-Only Diagnostic Probes for BayesSurfel-vNext V4 -> V5 Co-Design.

Collects 4 empirical telemetry blocks into results/vnext_v4/v4_deep_diagnostics.json:
  1. accept_distribution : Every triggered Heavy-Path H candidate's (S_H, S_F, dS, G/M/P/K/B,
                           gt_add_F_mm, gt_add_H_mm, h_accepted, reject_reason).
  2. egomotion_dt_cam    : Full-frame background XFeat + depth rigid dT_cam RANSAC feasibility
                           across HOPE 10/10, EOAT, YMT, HO3D, DexYCB (px before vs after).
  3. bleach0_div_trace   : Deterministic f=120..190 frame-by-frame trace comparing bleach0_async
                           (851782aa130253bd) vs bleach0_inline (74.58) & first divergence frame.
  4. mpm10_v4b_vs_v4c    : Exact Accept/divergence diff on MPM10 (v4b_ln002 vs v4c_ln002)
     + dexycb_worst5     : Motion burst, depth dropout, and 113129 f=0..15 valid-normal counts.

Strictly ZERO post-t0 GT fed into trk.step(...); GT is read ONLY post-hoc for diagnostics.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bayessurfel_v15.tracker_v15 as tv15
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.xfeat_anchor import (
    GPUXFeatAnchor,
    clean_lift_depth_v1,
    fit_se3_triad_ransac_v1,
    match_mnn_lowe_lead_v1,
)
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import load_official_model_points
from benchmarks.eval_v15_all33_frozen import ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT, ho3d_frame0_bbox_from_gt3d
from benchmarks.eval_vnext_hard_suite import _load_dexycb_K, _nvidia_smi, _select_dexycb_grasped20


def _rot_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    c = float(np.clip(0.5 * (np.trace(R1.T @ R2) - 1.0), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


def _add_mm(pts: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> float:
    if pred is None or gt is None:
        return float("nan")
    pp = pts @ pred[:3, :3].T + pred[:3, 3]
    gg = pts @ gt[:3, :3].T + gt[:3, 3]
    return float(np.linalg.norm(pp - gg, axis=-1).mean() * 1000.0)


def _pose_from_trk(trk, m: int, gt0: np.ndarray) -> np.ndarray:
    R = trk.R_all[m].view(3, 3).detach().cpu().numpy().astype(np.float64)
    t = trk.t_all[m].detach().cpu().numpy().astype(np.float64)
    c = trk.init_centroid[m].detach().cpu().numpy().astype(np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t - R @ c
    if m in trk._v4_t0_gauge_inv_G:
        T = T @ trk._v4_t0_gauge_inv_G[m].astype(np.float64)
    return T @ gt0


def _attach_accept_logger(trk, pts_list: list[np.ndarray], gt0_list: list[np.ndarray], gts_fn, tag: str, out_recs: list[dict], counts: dict):
    """Wrap v4_score_accept_candidate + _v4_run_heavy_path_obj read-only (zero algorithm change!)."""
    orig_acc = tv15.v4_score_accept_candidate
    orig_hp = trk._v4_run_heavy_path_obj
    cur_ctx: dict = {}

    def _wrapped_hp(m, fid, d_t, mask_ts, mask_is_fresh, prev_s, cur_s, any_mask_valid, *, wide=False):
        counts["h_calls"] += 1
        cur_ctx.clear()
        cur_ctx["tag"] = tag
        cur_ctx["m"] = int(m)
        cur_ctx["fid"] = int(fid)
        gt_m = gts_fn(fid, m)
        cur_ctx["R_F"] = trk.R_all[m].detach().clone()
        cur_ctx["t_F"] = trk.t_all[m].detach().clone()
        cur_ctx["gt_add_F_mm"] = _add_mm(pts_list[m], _pose_from_trk(trk, m, gt0_list[m]), gt_m) if gt_m is not None else None
        cur_ctx["called_acc"] = False
        # Capture pose right before Accept restores F by wrapping _score_hypotheses_gpu transiently? No:
        # inside _v4_run_heavy_path_obj, when v4_score_accept_candidate runs, trk.R_all[m]/t_all[m] IS H!
        res = orig_hp(m, fid, d_t, mask_ts, mask_is_fresh, prev_s, cur_s, any_mask_valid, wide=wide)
        if not cur_ctx.get("called_acc"):
            counts["h_no_cand_or_abort"] += 1
        return res

    def _wrapped_acc(ev_F, ev_H, **kw):
        ok, rsn, sH, sF = orig_acc(ev_F, ev_H, **kw)
        cur_ctx["called_acc"] = True
        m = cur_ctx["m"]
        fid = cur_ctx["fid"]
        gt_m = gts_fn(fid, m)
        gt_add_H = _add_mm(pts_list[m], _pose_from_trk(trk, m, gt0_list[m]), gt_m) if gt_m is not None else None
        gt_add_F = cur_ctx["gt_add_F_mm"]
        out_recs.append({
            "tag": tag, "fid": fid, "m": m,
            "S_H": round(float(sH), 4), "S_F": round(float(sF), 4), "dS": round(float(sH - sF), 4),
            "G_F": round(float(ev_F["G"]), 4), "G_H": round(float(ev_H["G"]), 4),
            "M_F": round(float(ev_F["M"]), 4), "M_H": round(float(ev_H["M"]), 4),
            "P_F": round(float(ev_F["P"]), 4), "P_H": round(float(ev_H["P"]), 4),
            "K_F": round(float(ev_F["K"]), 4), "K_H": round(float(ev_H["K"]), 4),
            "B_F": round(float(ev_F["B"]), 4), "B_H": round(float(ev_H["B"]), 4),
            "K_avail": bool(ev_H.get("K_avail", False)),
            "K_inl": int(ev_H.get("K_inliers", 0)),
            "K_cells": int(ev_H.get("K_cells", 0)),
            "n_tight_F": int(ev_F.get("n_tight", 0)),
            "n_tight_H": int(ev_H.get("n_tight", 0)),
            "rot_diff_deg": round(float(kw.get("rot_diff_deg", 0.0)), 2),
            "trans_diff_m": round(float(kw.get("trans_diff_m", 0.0)), 4),
            "gt_add_F_mm": round(gt_add_F, 2) if (gt_add_F is not None and math.isfinite(gt_add_F)) else None,
            "gt_add_H_mm": round(gt_add_H, 2) if (gt_add_H is not None and math.isfinite(gt_add_H)) else None,
            "h_accepted": bool(ok),
            "reject_reason": str(rsn),
        })
        return ok, rsn, sH, sF

    tv15.v4_score_accept_candidate = _wrapped_acc
    trk._v4_run_heavy_path_obj = _wrapped_hp
    return orig_acc


def _summarize_accept(recs: list[dict]) -> dict:
    valid = [r for r in recs if r["gt_add_F_mm"] is not None and r["gt_add_H_mm"] is not None]
    h_better = [r for r in valid if r["gt_add_H_mm"] < r["gt_add_F_mm"] - 1.0]
    h_better_2 = [r for r in valid if r["gt_add_H_mm"] < r["gt_add_F_mm"] - 2.0]
    h_worse = [r for r in valid if r["gt_add_H_mm"] > r["gt_add_F_mm"] + 1.0]
    h_better_rej = [r for r in h_better if not r["h_accepted"]]
    h_worse_acc = [r for r in h_worse if r["h_accepted"]]
    def _mean_deltas(rows):
        if not rows:
            return {}
        return {
            f"d{c}": round(float(np.mean([r[f"{c}_H"] - r[f"{c}_F"] for r in rows])), 4)
            for c in ("G", "M", "P", "K", "B")
        } | {"dS": round(float(np.mean([r["dS"] for r in rows])), 4), "n": len(rows)}
    return {
        "n_candidates": len(recs),
        "n_gt_valid": len(valid),
        "n_accepted": sum(1 for r in recs if r["h_accepted"]),
        "n_h_better_gt1mm": len(h_better),
        "n_h_better_gt2mm": len(h_better_2),
        "n_h_better_rejected": len(h_better_rej),
        "h_better_reject_reasons": dict(Counter(r["reject_reason"] for r in h_better_rej).most_common()),
        "n_h_worse_gt1mm": len(h_worse),
        "n_h_worse_accepted": len(h_worse_acc),
        "all_reject_reasons": dict(Counter(r["reject_reason"] for r in recs if not r["h_accepted"]).most_common()),
        "mean_deltas_when_h_better": _mean_deltas(h_better),
        "mean_deltas_when_h_worse": _mean_deltas(h_worse),
        "h_better_mean_gain_mm": round(float(np.mean([r["gt_add_F_mm"] - r["gt_add_H_mm"] for r in h_better])), 2) if h_better else 0.0,
        "h_worse_mean_loss_mm": round(float(np.mean([r["gt_add_H_mm"] - r["gt_add_F_mm"] for r in h_worse])), 2) if h_worse else 0.0,
    }


def run_probe1_accept(args, xf, rm, sam) -> dict:
    print("=== PROBE 1: Accept(H,F) true distribution ===", flush=True)
    all_recs: list[dict] = []
    by_tag: dict[str, dict] = {}

    def _run_case(tag: str, fn):
        recs, cnts = [], {"h_calls": 0, "h_no_cand_or_abort": 0}
        fn(tag, recs, cnts)
        all_recs.extend(recs)
        sm = _summarize_accept(recs)
        sm["h_calls"] = cnts["h_calls"]
        sm["h_no_cand_or_abort"] = cnts["h_no_cand_or_abort"]
        by_tag[tag] = sm
        print(f"  [{tag}] calls={cnts['h_calls']} no_cand={cnts['h_no_cand_or_abort']} cands={sm['n_candidates']} acc={sm['n_accepted']} H>F(1mm)={sm['n_h_better_gt1mm']} (rej={sm['n_h_better_rejected']}) H<F={sm['n_h_worse_gt1mm']} (acc={sm['n_h_worse_accepted']})", flush=True)

    # HOPE 0000, 0002, 0003, 0008
    hope_dir = args.ext_root / "hope_video" / "hope_video"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    for sc in ("scene_0000", "scene_0002", "scene_0003", "scene_0008"):
        def _hope_fn(tag, recs, cnts, sc=sc):
            seq = HopeVideoSequence(hope_dir / sc, load_images=True)
            o0 = seq.get_frame_causal(0); gt0 = seq.get_gt_eval_only(0)
            meshes = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
            m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
            chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
            gts_all = [seq.get_gt_eval_only(f) for f in range(seq.num_frames)]
            tv15.configure_deterministic_runtime(seed=args.seed)
            trk = tv15.BayesSurfelV15Tracker(o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen), cfg=tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            orig = _attach_accept_logger(trk, [meshes[c][0] for c in chosen], [gt0[c] for c in chosen], lambda f, m: gts_all[f].get(chosen[m]), tag, recs, cnts)
            try:
                for oi, cls in enumerate(chosen):
                    trk.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True)
                for f in range(1, seq.num_frames):
                    fo = seq.get_frame_causal(f)
                    trk.step(fo["rgb"], fo["depth_m"].astype(np.float32))
            finally:
                tv15.v4_score_accept_candidate = orig
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        _run_case(f"HOPE_{sc}", _hope_fn)

    # EOAT bleach0, tomato_soup_can_yalehand0
    for sn in ("bleach0", "tomato_soup_can_yalehand0"):
        def _eoat_fn(tag, recs, cnts, sn=sn):
            seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
            pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
            deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
            tv15.configure_deterministic_runtime(seed=args.seed)
            trk = tv15.BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            orig = _attach_accept_logger(trk, [pts], [gts[0]], lambda f, m: gts[f], tag, recs, cnts)
            try:
                trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0), frame_id=0, init_sam2=True)
                for f in range(1, seq.num_frames):
                    trk.step(rgbs[f], deps[f])
            finally:
                tv15.v4_score_accept_candidate = orig
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        _run_case(f"EOAT_{sn}", _eoat_fn)

    # HO3D MPM10, AP10
    for sn in ("MPM10", "AP10"):
        def _ho3d_fn(tag, recs, cnts, sn=sn):
            seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
            deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, 0)
            gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
            pts = np.asarray(seq.model_pts, dtype=np.float64)
            tv15.configure_deterministic_runtime(seed=args.seed)
            trk = tv15.BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            orig = _attach_accept_logger(trk, [pts], [gts[0]], lambda f, m: gts[f], tag, recs, cnts)
            try:
                trk.initialize_object(0, rgbs[0], deps[0], None, frame_id=0, init_sam2=True, bbox_xyxy=bb0)
                for f in range(1, seq.num_frames):
                    trk.step(rgbs[f], deps[f])
            finally:
                tv15.v4_score_accept_candidate = orig
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        _run_case(f"HO3D_{sn}", _ho3d_fn)

    # YMT pudding, b_hard
    for sn in ("008_pudding_box", "005_tomato_soup_can_008_pudding_box_hard"):
        def _ymt_fn(tag, recs, cnts, sn=sn):
            seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
            deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            objs = list(seq.objects)
            gts0 = [seq.get_gt_pose(0, o).astype(np.float64) for o in objs]
            pts_l = [np.asarray(seq.model_pts[o], dtype=np.float64) for o in objs]
            gts_l = [[seq.get_gt_pose(f, o).astype(np.float64) if seq.get_gt_pose(f, o) is not None else None for o in objs] for f in range(seq.num_frames)]
            tv15.configure_deterministic_runtime(seed=args.seed)
            trk = tv15.BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=len(objs), cfg=tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            orig = _attach_accept_logger(trk, pts_l, gts0, lambda f, m: gts_l[f][m], tag, recs, cnts)
            try:
                for oi, o in enumerate(objs):
                    trk.initialize_object(oi, rgbs[0], deps[0], seq.get_mask(0, o), frame_id=0, init_sam2=True)
                for f in range(1, seq.num_frames):
                    trk.step(rgbs[f], deps[f])
            finally:
                tv15.v4_score_accept_candidate = orig
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        _run_case(f"YMT_{sn}", _ymt_fn)

    # Worst 5 DexYCB grasped
    dex_root = args.ext_root / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=args.seed)
    by_tag_d = {it["scene"].split("/")[-1]: it for it in chosen_d}
    for key in ("20201002_113129", "20201015_144823", "20201015_144545", "20201002_110715", "20201015_145344"):
        if key not in by_tag_d:
            continue
        it = by_tag_d[key]
        def _dex_fn(tag, recs, cnts, it=it):
            cam = dex_root / it["scene"] / "836212060125"
            seq = DexYCBOneViewSequence(cam, K_d, load_images=True)
            lbl0 = np.load(cam / "labels_000000.npz")
            m0 = (lbl0["seg"] == it["ycb_id"]).astype(np.uint8)
            gt0 = np.eye(4, dtype=np.float64); gt0[:3, :4] = lbl0["pose_y"][it["ycb_grasp_ind"]]
            gts = []
            for f in range(seq.num_frames):
                p34 = np.load(cam / f"labels_{f:06d}.npz")["pose_y"][it["ycb_grasp_ind"]]
                if np.isfinite(p34).all() and np.linalg.norm(p34[:, 3]) >= 1e-4:
                    gm = np.eye(4, dtype=np.float64); gm[:3, :4] = p34; gts.append(gm)
                else:
                    gts.append(None)
            pts = np.loadtxt(str(dex_root / "models" / it["obj_name"] / "points.xyz"), dtype=np.float64).reshape(-1, 3)
            tv15.configure_deterministic_runtime(seed=args.seed)
            trk = tv15.BayesSurfelV15Tracker(K_d, 480, 640, K_obj=1, cfg=tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            orig = _attach_accept_logger(trk, [pts], [gt0], lambda f, m: gts[f], tag, recs, cnts)
            try:
                o0 = seq.get_frame_causal(0)
                trk.initialize_object(0, o0["rgb"], o0["depth_m"].astype(np.float32), m0, frame_id=0, init_sam2=True)
                for f in range(1, seq.num_frames):
                    fo = seq.get_frame_causal(f)
                    trk.step(fo["rgb"], fo["depth_m"].astype(np.float32))
            finally:
                tv15.v4_score_accept_candidate = orig
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        _run_case(f"DEX_{key}", _dex_fn)

    overall = _summarize_accept(all_recs)
    print(f"  [OVERALL] {overall}", flush=True)
    return {"overall": overall, "by_seq": by_tag, "sample_records_head": all_recs[:50]}


@torch.no_grad()
def run_probe2_egomotion(args, xf: GPUXFeatAnchor) -> dict:
    print("=== PROBE 2: Full-frame background XFeat + depth dT_cam feasibility ===", flush=True)

    def _eval_seq(name: str, rgbs, deps, K, bg_masks_fn, obj_pts_fn, stride: int = 1):
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        H, W = rgbs[0].shape[:2]
        side = float(max(H, W))
        cx_b, cy_b = 0.5 * W, 0.5 * H
        t_ms, dt_mm, dr_deg, inls, frac, px_bef, px_aft = [], [], [], [], [], [], []
        prev_feat = None
        for f in range(0, len(rgbs), stride):
            rgb_t = torch.from_numpy(rgbs[f]).to("cuda", dtype=torch.float32) / 255.0
            d_t = torch.from_numpy(deps[f].astype(np.float32)).to("cuda")
            bg_np = bg_masks_fn(f)
            bg_t = torch.from_numpy(bg_np > 0).to("cuda")
            torch.cuda.synchronize()
            ts = time.perf_counter()
            xy_b, _, des_b, val_b = xf.extract_crops_batch_v1(rgb_t, [(cx_b, cy_b, side)], top_k=512, pad_to=512, sz=320)
            ok = val_b[0]
            xy = xy_b[0, ok]; des = des_b[0, ok]
            p3, zok, _ = clean_lift_depth_v1(d_t, xy, (fx, fy, cx, cy), mask_eroded_t=bg_t, min_depth_m=0.12, max_depth_m=4.5)
            xy = xy[zok]; des = des[zok]; p3 = p3[zok]
            cur_feat = (f, xy, des, p3)
            if prev_feat is not None and prev_feat[1].shape[0] >= 12 and xy.shape[0] >= 12:
                f_p, xy_p, des_p, p3_p = prev_feat
                ml, _ = match_mnn_lowe_lead_v1([des_p], [xy_p], [des], [xy], cos_min=0.72, lowe_ratio=0.88, cos_lead_min=0.04, cos_lead_self_min=0.02)
                mi, qi, _ = ml[0]
                if mi.numel() >= 12:
                    umin = xy_p[mi, 0].min(); udu = (xy_p[mi, 0].max() - umin).clamp(min=1.0)
                    vmin = xy_p[mi, 1].min(); vdv = (xy_p[mi, 1].max() - vmin).clamp(min=1.0)
                    cells = (((xy_p[mi, 1] - vmin) * 4.0 / vdv).long().clamp(0, 3) * 4) + ((xy_p[mi, 0] - umin) * 4.0 / udu).long().clamp(0, 3)
                    Rc, tc, _, st = fit_se3_triad_ransac_v1(
                        p3_p[mi], xy[qi], p3[qi], (fx, fy, cx, cy), cells,
                        seed=42 + f, n_triads=256, max_px=4.0, max_m=0.025,
                        min_inliers=12, min_inlier_frac=0.30, min_cells=4,
                        min_depth_m=0.12, max_depth_m=4.5, check_t_z_range=False,
                    )
                    torch.cuda.synchronize()
                    t_ms.append((time.perf_counter() - ts) * 1e3)
                    if Rc is not None and st.get("ok", False):
                        R_np = Rc.detach().cpu().numpy().astype(np.float64)
                        t_np = tc.detach().cpu().numpy().astype(np.float64)
                        dt_mm.append(float(np.linalg.norm(t_np) * 1000.0))
                        dr_deg.append(_rot_deg(R_np, np.eye(3)))
                        inls.append(int(st["n_inliers"]))
                        frac.append(float(st["inlier_frac"]))
                        # Project object GT centroids before vs after subtracting dT_cam
                        P0, P1 = obj_pts_fn(f_p, f)
                        for p_prev, p_cur in zip(P0, P1):
                            if p_prev is None or p_cur is None or p_prev[2] <= 0.08 or p_cur[2] <= 0.08:
                                continue
                            u_p, v_p = fx * p_prev[0] / p_prev[2] + cx, fy * p_prev[1] / p_prev[2] + cy
                            u_c, v_c = fx * p_cur[0] / p_cur[2] + cx, fy * p_cur[1] / p_cur[2] + cy
                            px_bef.append(float(math.hypot(u_c - u_p, v_c - v_p)))
                            p_pred = R_np @ p_prev + t_np
                            if p_pred[2] > 0.08:
                                u_pr, v_pr = fx * p_pred[0] / p_pred[2] + cx, fy * p_pred[1] / p_pred[2] + cy
                                px_aft.append(float(math.hypot(u_c - u_pr, v_c - v_pr)))
            prev_feat = cur_feat
        def _stats(arr):
            if not arr:
                return {"med": None, "p95": None, "max": None, "n": 0}
            a = np.asarray(arr, dtype=np.float64)
            return {"med": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2), "max": round(float(a.max()), 2), "n": int(len(a))}
        out = {
            "dT_trans_mm": _stats(dt_mm), "dT_rot_deg": _stats(dr_deg),
            "inliers": _stats(inls), "inlier_frac": _stats(frac),
            "solve_ms": _stats(t_ms),
            "obj_px_before": _stats(px_bef), "obj_px_after": _stats(px_aft),
        }
        print(f"  [EGO {name}] dT={out['dT_trans_mm']['med']}mm/{out['dT_rot_deg']['med']}deg inl={out['inliers']['med']} ({out['inlier_frac']['med']}) ms={out['solve_ms']['med']} px: {out['obj_px_before']['med']}/{out['obj_px_before']['p95']} -> {out['obj_px_after']['med']}/{out['obj_px_after']['p95']}", flush=True)
        return out

    res = {}
    # HOPE 10/10 (consecutive pairs)
    hope_dir = args.ext_root / "hope_video" / "hope_video"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    hope_res = {}
    for sd in sorted(p for p in hope_dir.iterdir() if p.is_dir()):
        seq = HopeVideoSequence(sd, load_images=True)
        rgbs = [seq.get_frame_causal(f)["rgb"] for f in range(seq.num_frames)]
        deps = [seq.get_frame_causal(f)["depth_m"] for f in range(seq.num_frames)]
        K = seq.get_frame_causal(0)["K"]
        gts = [seq.get_gt_eval_only(f) for f in range(seq.num_frames)]
        # Exclude active object bboxes via projected vertices (quick conservative mask)
        meshes = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj")[0] for c in sorted(gts[0]) if (mesh_dir / f"{c}.obj").is_file()}
        def _bg_hope(f, gts=gts, meshes=meshes, K=K, H=rgbs[0].shape[0], W=rgbs[0].shape[1]):
            bg = np.ones((H, W), dtype=np.uint8)
            fx, fy, cx, cy = float(K[0,0]), float(K[1,1]), float(K[0,2]), float(K[1,2])
            for c, T in gts[f].items():
                if c not in meshes or T is None:
                    continue
                q = meshes[c] @ T[:3, :3].T + T[:3, 3]
                z = q[:, 2]; ok = z > 0.08
                if not ok.any(): continue
                u = fx * q[ok, 0] / z[ok] + cx; v = fy * q[ok, 1] / z[ok] + cy
                x0 = max(0, int(u.min()) - 6); x1 = min(W, int(u.max()) + 6)
                y0 = max(0, int(v.min()) - 6); y1 = min(H, int(v.max()) + 6)
                bg[y0:y1, x0:x1] = 0
            return bg
        def _pts_hope(f0, f1, gts=gts):
            cs = sorted(set(gts[f0]) & set(gts[f1]))
            return ([gts[f0][c][:3, 3] for c in cs], [gts[f1][c][:3, 3] for c in cs])
        hope_res[sd.name] = _eval_seq(f"HOPE_{sd.name}", rgbs, deps, K, _bg_hope, _pts_hope, stride=2)
    res["hope_10"] = hope_res

    # EOAT
    for sn in ("bleach0", "cracker_box_reorient"):
        seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
        def _bg_eoat(f, seq=seq):
            m = seq.get_mask(f)
            if m is None: return np.ones(seq.get_rgb(0).shape[:2], dtype=np.uint8)
            return (cv2.dilate((m > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0).astype(np.uint8)
        def _pts_eoat(f0, f1, gts=gts):
            return ([gts[f0][:3, 3] if gts[f0] is not None else None], [gts[f1][:3, 3] if gts[f1] is not None else None])
        res[f"EOAT_{sn}"] = _eval_seq(f"EOAT_{sn}", rgbs, deps, seq.K, _bg_eoat, _pts_eoat, stride=3)

    # YMT
    for sn in ("008_pudding_box", "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"):
        seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        objs = list(seq.objects)
        def _bg_ymt(f, seq=seq, objs=objs):
            H, W = seq.get_rgb(0).shape[:2]
            fg = np.zeros((H, W), dtype=np.uint8)
            for o in objs:
                m = seq.get_mask(f, o)
                if m is not None: fg |= (m > 0).astype(np.uint8)
            return (cv2.dilate(fg, np.ones((11, 11), np.uint8)) == 0).astype(np.uint8)
        def _pts_ymt(f0, f1, seq=seq, objs=objs):
            p0 = [seq.get_gt_pose(f0, o)[:3, 3].astype(np.float64) if seq.get_gt_pose(f0, o) is not None else None for o in objs]
            p1 = [seq.get_gt_pose(f1, o)[:3, 3].astype(np.float64) if seq.get_gt_pose(f1, o) is not None else None for o in objs]
            return (p0, p1)
        res[f"YMT_{sn}"] = _eval_seq(f"YMT_{sn}", rgbs, deps, seq.K, _bg_ymt, _pts_ymt, stride=5)

    # HO3D
    for sn in ("MPM10", "AP10"):
        seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
        pts = np.asarray(seq.model_pts, dtype=np.float64)
        def _bg_ho3d(f, gts=gts, pts=pts, K=seq.K, H=rgbs[0].shape[0], W=rgbs[0].shape[1]):
            bg = np.ones((H, W), dtype=np.uint8)
            T = gts[f]
            if T is not None:
                fx, fy, cx, cy = float(K[0,0]), float(K[1,1]), float(K[0,2]), float(K[1,2])
                q = pts @ T[:3, :3].T + T[:3, 3]; ok = q[:, 2] > 0.08
                if ok.any():
                    u = fx * q[ok, 0] / q[ok, 2] + cx; v = fy * q[ok, 1] / q[ok, 2] + cy
                    bg[max(0, int(v.min())-25):min(H, int(v.max())+25), max(0, int(u.min())-25):min(W, int(u.max())+25)] = 0
            return bg
        def _pts_ho3d(f0, f1, gts=gts):
            return ([gts[f0][:3, 3] if gts[f0] is not None else None], [gts[f1][:3, 3] if gts[f1] is not None else None])
        res[f"HO3D_{sn}"] = _eval_seq(f"HO3D_{sn}", rgbs, deps, seq.K, _bg_ho3d, _pts_ho3d, stride=5)

    # DexYCB
    dex_root = args.ext_root / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=args.seed)
    by_tag_d = {it["scene"].split("/")[-1]: it for it in chosen_d}
    for key in ("20201015_144545", "20201002_110715"):
        if key not in by_tag_d: continue
        it = by_tag_d[key]
        cam = dex_root / it["scene"] / "836212060125"
        seq = DexYCBOneViewSequence(cam, K_d, load_images=True)
        rgbs = [seq.get_frame_causal(f)["rgb"] for f in range(seq.num_frames)]
        deps = [seq.get_frame_causal(f)["depth_m"] for f in range(seq.num_frames)]
        segs = [np.load(cam / f"labels_{f:06d}.npz")["seg"] for f in range(seq.num_frames)]
        gts = [np.load(cam / f"labels_{f:06d}.npz")["pose_y"][it["ycb_grasp_ind"]] for f in range(seq.num_frames)]
        res[f"DEX_{key}"] = _eval_seq(
            f"DEX_{key}", rgbs, deps, K_d,
            lambda f, segs=segs: (cv2.dilate((segs[f] > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0).astype(np.uint8),
            lambda f0, f1, gts=gts: ([gts[f0][:, 3].astype(np.float64)], [gts[f1][:, 3].astype(np.float64)]),
            stride=1,
        )
    return res


def run_probe3_bleach0(args, xf, rm, sam) -> dict:
    print("=== PROBE 3: bleach0_async (851782aa) vs bleach0_inline divergence trace ===", flush=True)
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/bleach0", ROOT_MODELS)
    pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP["bleach0"], Path(ROOT_MODELS), Path(ROOT_EOAT) / "bleach0")
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]

    def _trace(sync_ev: bool):
        tv15.configure_deterministic_runtime(seed=args.seed)
        torch.use_deterministic_algorithms(True, warn_only=False)
        cfg = tv15.V15Config(ablation_mode="A0", sync_events=sync_ev, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02, v4_paced_30hz=False)
        trk = tv15.BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        sub_ev, rel_ev = {}, {}
        if not sync_ev:
            orig_sub = trk._v4_ledger.submit
            orig_rel = trk._v4_ledger.release_for_frame
            def _ws(m, kind, submit_fid, job, **kw):
                k = orig_sub(m, kind, submit_fid, job, **kw)
                sub_ev.setdefault(int(submit_fid), []).append(f"{kind}->rel{int(submit_fid)+int(kw.get('delay_frames',2))}")
                return k
            def _wr(fid, **kw):
                out = orig_rel(fid, **kw)
                if out:
                    rel_ev[int(fid)] = [f"{rr['kind']}(src={rr.get('frame_idx')})" for _, rr in out]
                return out
            trk._v4_ledger.submit = _ws
            trk._v4_ledger.release_for_frame = _wr
        rows = {}
        try:
            trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0), frame_id=0, init_sam2=True)
            for f in range(1, min(220, seq.num_frames)):
                poses, info = trk.step(rgbs[f], deps[f])
                T_p = np.asarray(poses[0], dtype=np.float64) @ gts[0]
                err_mm = _add_mm(pts, T_p, gts[f]) if gts[f] is not None else None
                err_deg = _rot_deg(T_p[:3, :3], gts[f][:3, :3]) if gts[f] is not None else None
                rows[f] = {
                    "f": f,
                    "err_mm": round(err_mm, 2) if err_mm is not None else None,
                    "err_deg": round(err_deg, 2) if err_deg is not None else None,
                    "state": info["states"][0],
                    "mask_fresh": bool(info["mask_fresh"][0]),
                    "sam_trig": bool(0 in info["sam_triggered"]),
                    "roma_anc": int(info["roma_anchors"][0]),
                    "roma_calls": int(info["roma_calls"][0]),
                    "sub": sub_ev.get(f, []),
                    "rel": rel_ev.get(f, []),
                }
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        return rows

    r_in = _trace(True)
    r_as = _trace(False)
    first_div = None
    window = []
    for f in range(1, min(220, seq.num_frames)):
        a, b = r_in[f], r_as[f]
        dm = abs((a["err_mm"] or 0.0) - (b["err_mm"] or 0.0))
        dd = abs((a["err_deg"] or 0.0) - (b["err_deg"] or 0.0))
        if first_div is None and (dm > 10.0 or dd > 15.0):
            first_div = {"f": f, "d_mm": round(dm, 2), "d_deg": round(dd, 2), "inline": a, "async": b}
        if 120 <= f <= 190:
            window.append({"f": f, "in_mm": a["err_mm"], "as_mm": b["err_mm"], "in_deg": a["err_deg"], "as_deg": b["err_deg"],
                           "in_st": a["state"], "as_st": b["state"], "in_mf": a["mask_fresh"], "as_mf": b["mask_fresh"],
                           "in_ra": a["roma_anc"], "as_ra": b["roma_anc"], "as_sub": b["sub"], "as_rel": b["rel"]})
    print(f"  [bleach0] first divergence (>10mm or >15deg): {first_div}", flush=True)
    return {"first_divergence": first_div, "window_120_190": window}


def run_probe4_mpm_and_dex(args, xf, rm, sam) -> dict:
    print("=== PROBE 4: MPM10 v4b_ln002 vs v4c_ln002 diff + DexYCB worst 5 stats ===", flush=True)
    seq = HO3DSequence(f"{ROOT_HO3D}/MPM10", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, "MPM10", 0)
    gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
    pts = np.asarray(seq.model_pts, dtype=np.float64)

    def _run_mpm(mode: str):
        recs, cnts = [], {"h_calls": 0, "h_no_cand_or_abort": 0}
        tv15.configure_deterministic_runtime(seed=args.seed)
        trk = tv15.BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode=mode, v4_w_lnorm=0.02), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        orig = _attach_accept_logger(trk, [pts], [gts[0]], lambda f, m: gts[f], f"MPM10_{mode}", recs, cnts)
        errs = {}
        try:
            trk.initialize_object(0, rgbs[0], deps[0], None, frame_id=0, init_sam2=True, bbox_xyxy=bb0)
            for f in range(1, seq.num_frames):
                poses, _ = trk.step(rgbs[f], deps[f])
                if gts[f] is not None:
                    errs[f] = round(_add_mm(pts, np.asarray(poses[0], dtype=np.float64) @ gts[0], gts[f]), 2)
        finally:
            tv15.v4_score_accept_candidate = orig
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        acc = [r for r in recs if r["h_accepted"]]
        return {"summary": _summarize_accept(recs) | cnts, "accepted_events": acc, "errs": errs}

    mb = _run_mpm("v4b")
    mc = _run_mpm("v4c")
    first_mpm_div = None
    for f in range(1, seq.num_frames):
        if f in mb["errs"] and f in mc["errs"] and abs(mb["errs"][f] - mc["errs"][f]) > 5.0:
            first_mpm_div = {"f": f, "v4b_mm": mb["errs"][f], "v4c_mm": mc["errs"][f]}
            break
    print(f"  [MPM10 diff] v4b acc={len(mb['accepted_events'])} v4c acc={len(mc['accepted_events'])} first_div={first_mpm_div}", flush=True)

    # Worst 5 DexYCB CPU stats + 113129 f=0..15 valid normals
    dex_root = args.ext_root / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=args.seed)
    by_tag_d = {it["scene"].split("/")[-1]: it for it in chosen_d}
    dex_stats = {}
    for key in ("20201002_113129", "20201015_144823", "20201015_144545", "20201002_110715", "20201015_145344"):
        if key not in by_tag_d: continue
        it = by_tag_d[key]
        cam = dex_root / it["scene"] / "836212060125"
        seq_d = DexYCBOneViewSequence(cam, K_d, load_images=False)
        d_oks, t_steps, r_steps = [], [], []
        prev_p = None
        f0_15 = []
        for f in range(seq_d.num_frames):
            lb = np.load(cam / f"labels_{f:06d}.npz")
            dep = cv2.imread(str(cam / f"aligned_depth_to_color_{f:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001
            m = (lb["seg"] == it["ycb_id"])
            n_px = int(m.sum())
            v = m & (dep >= 0.10) & (dep <= 2.8)
            vd = int(v.sum())
            d_oks.append(100.0 * vd / max(1, n_px))
            p34 = lb["pose_y"][it["ycb_grasp_ind"]]
            if np.isfinite(p34).all():
                if prev_p is not None:
                    t_steps.append(float(np.linalg.norm(p34[:, 3] - prev_p[:, 3]) * 1000.0))
                    r_steps.append(_rot_deg(p34[:, :3], prev_p[:, :3]))
                prev_p = p34
            if key == "20201002_113129" and f <= 15:
                er = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                vde = int((er & (dep >= 0.10) & (dep <= 2.8)).sum())
                zmed = float(np.median(dep[v])) if vd > 0 else -1.0
                m_clean = v & (np.abs(dep - zmed) < 0.14) if vd > 0 else np.zeros_like(v)
                ys, xs = np.nonzero(m_clean)
                n4 = n2 = 0
                for y, x in zip(ys, xs):
                    if 1 <= y < dep.shape[0]-1 and 1 <= x < dep.shape[1]-1:
                        hl, hr = dep[y, x-1] > 0.1, dep[y, x+1] > 0.1
                        hu, hd = dep[y-1, x] > 0.1, dep[y+1, x] > 0.1
                        if hl and hr and hu and hd: n4 += 1
                        if (hl or hr) and (hu or hd): n2 += 1
                f0_15.append({"f": f, "px": n_px, "vd_bin": vd, "vd_er": vde, "mc": int(m_clean.sum()), "n_4nbr": n4, "n_2nbr": n2, "zmed": round(zmed, 3)})
        dex_stats[key] = {
            "obj": it["obj_name"], "nf": seq_d.num_frames,
            "d_ok_t0": round(d_oks[0], 1), "d_ok_min": round(float(np.min(d_oks)), 1), "d_ok_med": round(float(np.median(d_oks)), 1),
            "step_t_p95_mm": round(float(np.percentile(t_steps, 95)), 2), "step_t_max_mm": round(float(np.max(t_steps)), 2),
            "step_r_p95_deg": round(float(np.percentile(r_steps, 95)), 2), "step_r_max_deg": round(float(np.max(r_steps)), 2),
            "f0_15_normals": f0_15 if f0_15 else None,
        }
    return {
        "mpm10_v4b": mb["summary"], "mpm10_v4b_accepted": mb["accepted_events"],
        "mpm10_v4c": mc["summary"], "mpm10_v4c_accepted": mc["accepted_events"],
        "mpm10_first_div": first_mpm_div,
        "dexycb_worst5": dex_stats,
    }


def main() -> None:
    _def_ext = os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, default=Path(_def_ext))
    ap.add_argument("--out-path", type=Path, default=Path("results/vnext_v4/v4_deep_diagnostics.json"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    from bayessurfel_v15.fast_roma import FastRoMaV15
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2

    t0 = time.perf_counter()
    gpu_b = _nvidia_smi()
    tv15.configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    out = {
        "protocol": "BayesSurfel-vNext V4 Deep Diagnostics (4 read-only probes, zero post-t0 GT into tracker)",
        "seed": args.seed,
        "gpu_before": gpu_b,
        "probe1_accept_distribution": run_probe1_accept(args, xf, rm, sam),
        "probe2_egomotion_dt_cam": run_probe2_egomotion(args, xf),
        "probe3_bleach0_async_vs_inline": run_probe3_bleach0(args, xf, rm, sam),
        "probe4_mpm10_and_dexycb": run_probe4_mpm_and_dex(args, xf, rm, sam),
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"WROTE {args.out_path} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
