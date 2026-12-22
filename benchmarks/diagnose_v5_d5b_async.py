"""D5b: Surgical Async30 Cliff Diagnostic (#189).

Compares inline vs async_det (logical s+1/s+2) vs paced_30hz (wall-clock) vs v15.2 paced_30hz
(plus v5_quarantine_delayed=False ablations) on:
  - YMT 008_pudding_box (D5: 76.14 -> 26.06)
  - YMT K=3 021_bleach_cleanser_005_tomato_soup_can_008_pudding_box (D5: 79.12 -> 51.49)
  - HO3D AP13 (D5: 89.55 -> 21.30)
  - HO3D SM1 (D5: 90.97 -> 18.79)
Zero core edits. Saves results/vnext_v5/v5_d5b_async_diag.json.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bayessurfel_v15.tracker_v15 as tv15
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_bop_auc
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from benchmarks.eval_v15_all33_frozen import ROOT_HO3D, ROOT_MODELS, ROOT_YMT, ho3d_frame0_bbox_from_gt3d


def _rot_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def _pose_diff(P1: np.ndarray, P2: np.ndarray) -> tuple[float, float]:
    return float(np.linalg.norm(P1[:3, 3] - P2[:3, 3]) * 1000.0), _rot_deg(P1[:3, :3], P2[:3, :3])


def _add_adds_errs(preds, gts, pts):
    ae, ase = [], []
    for p, g in zip(preds, gts):
        if p is None or g is None or not np.isfinite(p).all() or not np.isfinite(g).all() or np.linalg.det(p[:3, :3]) < 0.99:
            ae.append(float("inf")); ase.append(float("inf")); continue
        pp = pts @ p[:3, :3].T + p[:3, 3]
        gg = pts @ g[:3, :3].T + g[:3, 3]
        ae.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
        ase.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
    return np.asarray(ae, dtype=np.float64), np.asarray(ase, dtype=np.float64)


def _run_ho3d(sn: str, cfg, xf, rm, sam, *, paced: bool = False, seed: int = 2026) -> dict:
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, t0)
    H, W = rgbs[0].shape[:2]
    Toff = seq.gt_poses[t0].astype(np.float64)
    preds: dict[int, np.ndarray] = {}
    trace: dict[int, dict] = {}
    ovf, tms = 0, []

    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        assert trk.initialize_object(0, rgbs[t0], deps[t0], None, frame_id=t0, init_sam2=True, bbox_xyxy=bb0)
        preds[t0] = Toff.copy()
        for f in range(t0 + 1, seq.num_frames):
            ts = time.perf_counter()
            poses, info = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1e3
            tms.append(dt)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            p = np.asarray(poses[0], dtype=np.float64) @ Toff
            preds[f] = p
            last_sam = int(trk._last_consumed_sam_frame[0])
            gt = seq.gt_poses[f].astype(np.float64) if seq.valid_gt[f] else None
            gmm, gdeg = _pose_diff(p, gt) if gt is not None else (-1.0, -1.0)
            trace[f] = {
                "pred": p, "gt_mm": round(gmm, 2), "gt_deg": round(gdeg, 2),
                "state": str(trk.state[0]),
                "sam_age": int(f - last_sam) if last_sam >= 0 else -1,
                "mask_fresh": bool(last_sam == f or (f - last_sam) == 0),
                "info_states": info.get("states") if isinstance(info, dict) else None,
            }
            if paced and dt < 33.333:
                time.sleep((33.333 - dt) / 1000.0)
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        audit = list(trk._v5_release.audit_log) if trk._v5_release is not None else []
        led = trk._v4_ledger.stats() if hasattr(trk._v4_ledger, "stats") else {}
        sam_s = trk.sam_mgr.stats() if trk.sam_mgr is not None else {}
        cam_s = dict(trk._v5_lean_stats) if trk._v5_lean_stats else {}
        last_info = info
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    vidx = [f for f in range(t0, seq.num_frames) if seq.valid_gt[f]]
    ae, ase = _add_adds_errs([preds.get(f) for f in vidx], [seq.gt_poses[f].astype(np.float64) for f in vidx], np.asarray(seq.model_pts, dtype=np.float64))
    act_c = Counter(f"{x['kind']}:{x['action']}" for x in audit)
    rsn_c = Counter(x["reason"] for x in audit)
    return {
        "add_auc": round(float(compute_bop_auc(ae)), 2), "adds_auc": round(float(compute_bop_auc(ase)), 2),
        "fg_mean_ms": round(float(np.mean(tms)), 2), "ovf_max": ovf,
        "audit_total": len(audit), "audit_by_kind_action": dict(act_c), "audit_by_reason": dict(rsn_c),
        "audit_sample_first5": audit[:5],
        "ledger_stats": led, "sam_stats": sam_s,
        "cam": {"S": int(cam_s.get("cam_static", 0)), "M": int(cam_s.get("cam_moving", 0)), "U": int(cam_s.get("cam_unknown", 0))},
        "kfs": last_info.get("kfs"), "relocs": last_info.get("relocs"), "anchors": last_info.get("anchors"),
        "roma_anchors": last_info.get("roma_anchors"), "roma_calls": last_info.get("roma_calls"),
        "_trace": trace,
    }


def _run_ymt(sn: str, cfg, xf, rm, sam, *, paced: bool = False, seed: int = 2026) -> dict:
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    objs = list(seq.objects); K_obj = len(objs); H, W = rgbs[0].shape[:2]
    entry_f = {}
    for m, o in enumerate(objs):
        for f in range(seq.num_frames):
            if seq.observable[o][f]:
                mk = seq.get_mask(f, o)
                if mk is not None and int((mk > 0).sum()) >= 120:
                    entry_f[m] = f; break

    Toffs, preds_per_obj, trace, ovf, tms = {}, {m: {} for m in range(K_obj)}, {}, 0, []
    last_info = {}
    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        for f in range(seq.num_frames):
            entrants = [m for m in range(K_obj) if entry_f.get(m) == f]
            if entrants:
                if len(entrants) > 1 and trk.sam_mgr is not None:
                    ent_masks = {m: seq.get_mask(f, objs[m]) for m in entrants}
                    disj = trk.sam_mgr.init_objects_from_masks(ent_masks, rgbs[f], frame_id=f, depth_m=deps[f])
                    for m in entrants:
                        if trk.initialize_object(m, rgbs[f], deps[f], disj[m], frame_id=f, init_sam2=False):
                            Toffs[m] = seq.get_gt_pose(f, objs[m]).astype(np.float64)
                            preds_per_obj[m][f] = Toffs[m].copy()
                else:
                    for m in entrants:
                        mk = seq.get_mask(f, objs[m])
                        if trk.initialize_object(m, rgbs[f], deps[f], mk, frame_id=f, init_sam2=True):
                            Toffs[m] = seq.get_gt_pose(f, objs[m]).astype(np.float64)
                            preds_per_obj[m][f] = Toffs[m].copy()
            active = [m for m in range(K_obj) if trk.initialized[m] and m not in entrants]
            if active:
                ts = time.perf_counter()
                poses, last_info = trk.step(rgbs[f], deps[f], skip_obj_ids=entrants)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - ts) * 1e3
                tms.append(dt)
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                m0 = active[0]
                for m in active:
                    preds_per_obj[m][f] = np.asarray(poses[m], dtype=np.float64) @ Toffs[m]
                gt0 = seq.get_gt_pose(f, objs[m0])
                gmm, gdeg = _pose_diff(preds_per_obj[m0][f], gt0.astype(np.float64)) if gt0 is not None else (-1.0, -1.0)
                last_sam = int(trk._last_consumed_sam_frame[m0])
                trace[f] = {
                    "pred": preds_per_obj[m0][f], "gt_mm": round(gmm, 2), "gt_deg": round(gdeg, 2),
                    "state": str(trk.state[m0]), "m_tracked": m0,
                    "sam_age": int(f - last_sam) if last_sam >= 0 else -1,
                }
                if paced and dt < 33.333:
                    time.sleep((33.333 - dt) / 1000.0)
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        audit = list(trk._v5_release.audit_log) if trk._v5_release is not None else []
        led = trk._v4_ledger.stats() if hasattr(trk._v4_ledger, "stats") else {}
        sam_s = trk.sam_mgr.stats() if trk.sam_mgr is not None else {}
        cam_s = dict(trk._v5_lean_stats) if trk._v5_lean_stats else {}
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    aa, asa = [], []
    for m, o in enumerate(objs):
        pv, gv, nm = [], [], 0
        for f in range(seq.num_frames):
            if not seq.observable[o][f]: continue
            gt = seq.get_gt_pose(f, o)
            if gt is None: continue
            if f in preds_per_obj[m]: pv.append(preds_per_obj[m][f]); gv.append(gt.astype(np.float64))
            else: nm += 1
        ae, ase = _add_adds_errs(pv, gv, np.asarray(seq.model_pts[o], dtype=np.float64))
        if nm: ae = np.concatenate([ae, np.ones(nm)]); ase = np.concatenate([ase, np.ones(nm)])
        aa.append(float(compute_bop_auc(ae))); asa.append(float(compute_bop_auc(ase)))
    act_c = Counter(f"{x['kind']}:{x['action']}" for x in audit)
    rsn_c = Counter(x["reason"] for x in audit)
    return {
        "add_auc": round(float(np.mean(aa)), 2), "adds_auc": round(float(np.mean(asa)), 2),
        "fg_mean_ms": round(float(np.mean(tms)), 2), "ovf_max": ovf,
        "audit_total": len(audit), "audit_by_kind_action": dict(act_c), "audit_by_reason": dict(rsn_c),
        "audit_sample_first5": audit[:5],
        "ledger_stats": led, "sam_stats": sam_s,
        "cam": {"S": int(cam_s.get("cam_static", 0)), "M": int(cam_s.get("cam_moving", 0)), "U": int(cam_s.get("cam_unknown", 0))},
        "kfs": last_info.get("kfs"), "relocs": last_info.get("relocs"), "anchors": last_info.get("anchors"),
        "roma_anchors": last_info.get("roma_anchors"), "roma_calls": last_info.get("roma_calls"),
        "_trace": trace,
    }


def _first_div(ref_tr: dict, cmp_tr: dict) -> dict | None:
    for f in sorted(ref_tr):
        if f not in cmp_tr: continue
        mm, dg = _pose_diff(ref_tr[f]["pred"], cmp_tr[f]["pred"])
        if mm > 10.0 or dg > 15.0:
            return {
                "fid": int(f), "diff_vs_inline_mm": round(mm, 2), "diff_vs_inline_deg": round(dg, 2),
                "inline_gt_mm": ref_tr[f]["gt_mm"], "inline_gt_deg": ref_tr[f]["gt_deg"],
                "cmp_gt_mm": cmp_tr[f]["gt_mm"], "cmp_gt_deg": cmp_tr[f]["gt_deg"],
                "inline_state": ref_tr[f]["state"], "cmp_state": cmp_tr[f]["state"],
                "inline_sam_age": ref_tr[f]["sam_age"], "cmp_sam_age": cmp_tr[f]["sam_age"],
            }
    return None


def main() -> None:
    out_path = Path("results/vnext_v5/v5_d5b_async_diag.json")
    t0 = time.perf_counter()
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    modes = [
        ("A_inline", lambda: tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False, v5_paced_30hz=False), False),
        ("B_async_det_quarON", lambda: tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False, v5_paced_30hz=False, v5_quarantine_delayed=True), False),
        ("B2_async_det_quarOFF", lambda: tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False, v5_paced_30hz=False, v5_quarantine_delayed=False), False),
        ("C_paced30_quarON", lambda: tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False, v5_paced_30hz=True, v5_quarantine_delayed=True), True),
        ("C2_paced30_quarOFF", lambda: tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False, v5_paced_30hz=True, v5_quarantine_delayed=False), True),
        ("D_v15_2_paced30", lambda: tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v5=False, v5_lean=False), True),
    ]
    targets = [
        ("ymt", "008_pudding_box"),
        ("ymt", "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"),
        ("ho3d", "AP13"),
        ("ho3d", "SM1"),
    ]
    out = {}
    for fam, sn in targets:
        print(f"=== {fam.upper()} {sn} ===", flush=True)
        sec = {}
        ref_tr = None
        for name, cfg_fn, paced in modes:
            r = _run_ymt(sn, cfg_fn(), xf, rm, sam, paced=paced) if fam == "ymt" else _run_ho3d(sn, cfg_fn(), xf, rm, sam, paced=paced)
            tr = r.pop("_trace")
            if name == "A_inline":
                ref_tr = tr
                r["first_div_vs_inline"] = None
            else:
                r["first_div_vs_inline"] = _first_div(ref_tr, tr)
            sec[name] = r
            print(
                f"  {name:22s} | {r['add_auc']:5.2f}/{r['adds_auc']:5.2f} | fg={r['fg_mean_ms']:5.2f}ms ovf={r['ovf_max']} "
                f"| audit={r['audit_by_kind_action']} | roma={r['roma_anchors']}/{r['roma_calls']} reloc={r['relocs']} "
                f"| div={r['first_div_vs_inline']}",
                flush=True,
            )
        out[f"{fam}_{sn}"] = sec
        out_path.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 2), "results": out}, indent=2) + "\n")
    print(f"=== SAVED {out_path} ({round(time.perf_counter() - t0, 2)}s) ===", flush=True)


if __name__ == "__main__":
    main()
