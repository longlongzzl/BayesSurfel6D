"""BayesSurfel-v15 Hard 10-Sequence Real-World Accuracy & Speed Stress Benchmark.

Evaluates under the EXACT same zero-leakage protocol as v14_all33_frozen (ZERO GT masks after Frame 0 / entrant t0;
HO3D Zero-CAD Frame-0 2D bbox -> SAM2), comparing side-by-side against v14.11.3 frozen results!
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import json
import os
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbineoat_eval import YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc
from benchmarks.eval_v14_all33_frozen import (
    ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT,
    deterministic_centered_model_pts, ho3d_frame0_bbox_from_gt3d,
)
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config


def run_ho3d(sn: str, xf, rm, sam_model, cfg: V15Config) -> dict:
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, t0)
    H, W = rgbs[0].shape[:2]

    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model)
    ok = trk.initialize_object(0, rgbs[t0], deps[t0], None, frame_id=t0, init_sam2=True, bbox_xyxy=bb0)
    assert ok, f"HO3D {sn} init failed"
    Toff = seq.gt_poses[t0]
    raw_preds = [np.eye(4, dtype=np.float32)]
    ts = []
    for f in range(t0 + 1, seq.num_frames):
        ta = time.perf_counter()
        poses, info = trk.step(rgbs[f], deps[f])
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - ta) * 1000.0)
        raw_preds.append(poses[0])
    sam_s = trk.sam_mgr.stats() if trk.sam_mgr else {}
    res_info = dict(info)
    trk.close()

    preds = [p @ Toff for p in raw_preds]
    vidx = [ri for ri in range(len(raw_preds)) if seq.valid_gt[t0 + ri]]
    pv = [preds[ri] for ri in vidx]
    gv = [seq.gt_poses[t0 + ri] for ri in vidx]
    add, adds, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts)
    return {
        "seq": sn, "bm": "ho3d_v3", "n": len(ts),
        "add": round(float(compute_bop_auc(add)), 2),
        "adds": round(float(compute_bop_auc(adds)), 2),
        "med_rot": round(float(np.median(rot)), 1),
        "med_trn": round(float(np.median(trn)), 1),
        "mean_ms": round(float(np.mean(ts)), 2),
        "p95_ms": round(float(np.percentile(ts, 95)), 2),
        "fps": round(1000.0 / float(np.mean(ts)), 1),
        "kfs": res_info["kfs"], "relocs": res_info["relocs"],
        "anchors": res_info["anchors"], "roma": res_info.get("roma_anchors", [0]),
        "sam": sam_s,
    }


def run_eoat(sn: str, xf, rm, sam_model, cfg: V15Config) -> dict:
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    m0 = seq.get_mask(0)
    H, W = rgbs[0].shape[:2]

    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model)
    ok = trk.initialize_object(0, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True)
    assert ok, f"EOAT {sn} init failed"
    Toff = seq.gt_poses[0]
    raw_preds = [np.eye(4, dtype=np.float32)]
    ts = []
    for f in range(1, seq.num_frames):
        ta = time.perf_counter()
        poses, info = trk.step(rgbs[f], deps[f])
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - ta) * 1000.0)
        raw_preds.append(poses[0])
    sam_s = trk.sam_mgr.stats() if trk.sam_mgr else {}
    res_info = dict(info)
    trk.close()

    preds = [p @ Toff for p in raw_preds]
    eidx = [i for i in range(seq.num_frames) if seq.gt_poses[i] is not None]
    pv = [preds[i] for i in eidx]
    gv = [seq.gt_poses[i] for i in eidx]
    pts_ctr, _, _ = deterministic_centered_model_pts(seq)
    add, adds, rot, trn = compute_add_adds_batch(pv, gv, pts_ctr)
    return {
        "seq": sn, "bm": "ycbineoat", "n": len(ts),
        "add": round(float(compute_bop_auc(add)), 2),
        "adds": round(float(compute_bop_auc(adds)), 2),
        "med_rot": round(float(np.median(rot)), 1),
        "med_trn": round(float(np.median(trn)), 1),
        "mean_ms": round(float(np.mean(ts)), 2),
        "p95_ms": round(float(np.percentile(ts, 95)), 2),
        "fps": round(1000.0 / float(np.mean(ts)), 1),
        "kfs": res_info["kfs"], "relocs": res_info["relocs"],
        "anchors": res_info["anchors"], "roma": res_info.get("roma_anchors", [0]),
        "sam": sam_s,
    }


def run_ymt(sn: str, xf, rm, sam_model, cfg: V15Config) -> dict:
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    K_obj = len(seq.objects)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    H, W = rgbs[0].shape[:2]

    # Find exact first visible entry frame t0 for each object
    entry_f = {}
    for m, o in enumerate(seq.objects):
        for f in range(seq.num_frames):
            if seq.observable[o][f]:
                mk = seq.get_mask(f, o)
                if mk is not None and int((mk > 0).sum()) >= 120:
                    entry_f[m] = f
                    break

    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model)
    Toffs: Dict[int, np.ndarray] = {}
    preds_per_obj: Dict[int, Dict[int, np.ndarray]] = {m: {} for m in range(K_obj)}
    ts = []
    last_info = {"kfs": [], "relocs": [], "anchors": [], "flips": []}

    for f in range(seq.num_frames):
        entrants = [m for m in range(K_obj) if entry_f.get(m) == f]
        if entrants:
            if len(entrants) > 1 and trk.sam_mgr is not None:
                ent_masks = {m: seq.get_mask(f, seq.objects[m]) for m in entrants}
                disj = trk.sam_mgr.init_objects_from_masks(ent_masks, rgbs[f], frame_id=f, depth_m=deps[f])
                for m in entrants:
                    ok = trk.initialize_object(m, rgbs[f], deps[f], disj[m], frame_id=f, init_sam2=False)
                    if ok:
                        Toffs[m] = seq.get_gt_pose(f, seq.objects[m])
                        preds_per_obj[m][f] = Toffs[m].copy()
            else:
                for m in entrants:
                    mk = seq.get_mask(f, seq.objects[m])
                    ok = trk.initialize_object(m, rgbs[f], deps[f], mk, frame_id=f, init_sam2=True)
                    if ok:
                        Toffs[m] = seq.get_gt_pose(f, seq.objects[m])
                        preds_per_obj[m][f] = Toffs[m].copy()

        active_non_ent = [m for m in range(K_obj) if trk.initialized[m] and m not in entrants]
        if active_non_ent:
            ta = time.perf_counter()
            poses, last_info = trk.step(rgbs[f], deps[f], skip_obj_ids=entrants)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - ta) * 1000.0)
            for m in active_non_ent:
                preds_per_obj[m][f] = poses[m] @ Toffs[m]

    sam_s = trk.sam_mgr.stats() if trk.sam_mgr else {}
    trk.close()

    per_obj = {}
    adds_l, addss_l = [], []
    for m, o in enumerate(seq.objects):
        pv, gv = [], []
        n_miss = 0
        for f in range(seq.num_frames):
            if not seq.observable[o][f]:
                continue
            gt = seq.get_gt_pose(f, o)
            if gt is None:
                continue
            if f in preds_per_obj[m]:
                pv.append(preds_per_obj[m][f])
                gv.append(gt)
            else:
                n_miss += 1
        add, adds, rot, trn = compute_add_adds_batch(pv, gv, seq.model_pts[o])
        if n_miss > 0:
            add = np.concatenate([add, np.ones(n_miss)])
            adds = np.concatenate([adds, np.ones(n_miss)])
        a1 = round(float(compute_bop_auc(add)), 2)
        a2 = round(float(compute_bop_auc(adds)), 2)
        adds_l.append(a1); addss_l.append(a2)
        per_obj[o] = {"add": a1, "adds": a2, "med_rot": round(float(np.median(rot)), 1), "med_trn": round(float(np.median(trn)), 1)}

    return {
        "seq": sn, "bm": "ycbmultitrack_real", "K": K_obj, "n": len(ts),
        "add": round(float(np.mean(adds_l)), 2),
        "adds": round(float(np.mean(addss_l)), 2),
        "per_obj": per_obj,
        "mean_ms": round(float(np.mean(ts)), 2),
        "p95_ms": round(float(np.percentile(ts, 95)), 2),
        "fps": round(1000.0 / float(np.mean(ts)), 1),
        "kfs": last_info["kfs"], "relocs": last_info["relocs"],
        "anchors": last_info["anchors"], "roma": last_info.get("roma_anchors", [0]*K_obj),
        "sam": sam_s,
    }


def main():
    v14 = json.load(open(os.path.join(_REPO_ROOT, "results/v14_11_3_frozen/v14_all33_fair_wallclock.json")))
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda")
    sam_model = get_shared_fast_sam2(image_size=512, device="cuda")
    cfg = V15Config(use_event_sam2=True, use_roma_fallback=True, sync_events=True)

    tests = [
        ("ho3d", "MPM10"),
        ("ho3d", "AP12"),
        ("ho3d", "MPM11"),
        ("eoat", "sugar_box_yalehand0"),
        ("eoat", "cracker_box_reorient"),
        ("ymt", "005_tomato_soup_can"),
        ("ymt", "008_pudding_box"),
        ("ymt", "021_bleach_cleanser"),
        ("ymt", "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"),
        ("ymt", "006_mustard_bottle_010_potted_meat_can_005_tomato_soup_can"),
    ]
    print(f"{'SEQ':56s} | {'v14 ADD':>7s} -> {'v15 ADD':>7s} ({'dADD':>6s}) | {'v15 ADDS':>8s} | {'ms (FPS)':>14s} | {'P95':>6s} | {'SAM%':>5s} | kfs/rel/anc/rma")
    print("-" * 145)
    results = []
    for kind, sn in tests:
        if kind == "ho3d":
            r = run_ho3d(sn, xf, rm, sam_model, cfg)
            v14_a = v14["ho3d_v3"]["per_seq"][sn]["add_auc"]
        elif kind == "eoat":
            r = run_eoat(sn, xf, rm, sam_model, cfg)
            v14_a = v14["ycbineoat"]["per_seq"][sn]["add_auc"]
        else:
            r = run_ymt(sn, xf, rm, sam_model, cfg)
            v14_a = v14["ycbmultitrack_real"]["per_seq"][sn]["seq_add_auc"]
        results.append(r)
        da = r["add"] - v14_a
        sam_pct = 100.0 * r["sam"].get("sam_calls", 0) / max(1, r["n"])
        print(f"{sn:56s} | {v14_a:7.2f} -> {r['add']:7.2f} ({da:+6.2f}) | {r['adds']:8.2f} | {r['mean_ms']:5.2f}ms ({r['fps']:5.0f}) | {r['p95_ms']:5.2f} | {sam_pct:4.1f}% | {r['kfs']}/{r['relocs']}/{r['anchors']}/{r['roma']}", flush=True)
        if "per_obj" in r:
            for on, po in r["per_obj"].items():
                o14 = v14["ycbmultitrack_real"]["per_seq"][sn]["objects"][on]["add_auc"]
                print(f"    -> {on:26s}: v14={o14:5.1f} -> v15={po['add']:5.1f} ({po['add']-o14:+5.1f}) ADDS={po['adds']:5.1f} rot={po['med_rot']}d trn={po['med_trn']}mm", flush=True)

    with open("/tmp/v15_stress_r1.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
