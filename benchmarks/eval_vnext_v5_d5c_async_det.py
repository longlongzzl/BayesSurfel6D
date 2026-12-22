"""D5c: Clean Deterministic async_det Full-33 Verification (#193).

After the 3-line V5-Lean async fix (default v5_quarantine_delayed=False when v5_lean=True,
and exempt kind=="reloc" from delayed_ge_80mm_or_90deg ONLY when is_lost=True):
  1. EOAT bleach0_async x3 (v5_lean=True): bit-exact hash + f=160 guard check + ovf_max=0.
  2. Inline zero-diff parity vs D5 (a18b3da): EOAT bleach0, HO3D AP13, YMT pudding, YMT K=3, HOPE 0003.
  3. Full-33 deterministic async_det (ExactReleaseLedger, v5_paced_30hz=False, v5_lean=True, seed=2026)
     across EOAT-9, HO3D-13, YMT-11, compared vs D5 inline & D5 paced_30hz.
  4. Mandate #100 parity (V5_A8 == V5_A0) on eoat_bleach0_async, ho3d_AP13_async_det,
     ymt_pudding_async_det, ymt_k3_async_det (ovf_max_global == 0).
Zero hardcoded machine paths or IP literals.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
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
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_bop_auc
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import load_official_model_points, vocap_official
from benchmarks.eval_v15_all33_frozen import (
    EOAT_SEQS,
    HO3D_SEQS,
    ROOT_EOAT,
    ROOT_HO3D,
    ROOT_MODELS,
    ROOT_YMT,
    YMT_SEQS,
    deterministic_centered_model_pts,
    ho3d_frame0_bbox_from_gt3d,
)
from benchmarks.eval_vnext_v5_d5_full33 import _add_adds_errs, _nvidia_smi, _pose_hash


def _make_cfg(mode: str = "A0", *, sync_events: bool = False):
    return tv15.V15Config(
        ablation_mode=mode,
        sync_events=sync_events,
        use_vnext_v5=True,
        v5_lean=True,
        v5_sam_overlap=False,
        v5_paced_30hz=False,
        # v5_quarantine_delayed left None (auto False for v5_lean=True)
    )


def _eval_eoat(sn: str, cfg, xf, rm, sam, *, seed: int = 2026) -> dict:
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    pts_off, pts_src = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn)
    pts_ctr, _, _ = deterministic_centered_model_pts(seq)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    m0 = (seq.get_mask(0) > 0).astype(np.uint8)
    H, W = rgbs[0].shape[:2]
    Toff = seq.gt_poses[0].astype(np.float64)
    preds = [None] * seq.num_frames
    pl, tms, ovf = [], [], 0

    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        assert trk.initialize_object(0, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True)
        preds[0] = Toff.copy()
        te0 = time.perf_counter()
        for f in range(1, seq.num_frames):
            ts = time.perf_counter()
            poses, info = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            tms.append((time.perf_counter() - ts) * 1e3)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            p0 = np.asarray(poses[0], dtype=np.float32)
            pl.append([p0])
            preds[f] = p0.astype(np.float64) @ Toff
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        torch.cuda.synchronize()
        drained_ms = (time.perf_counter() - te0) * 1e3 / max(1, len(tms))
        st = dict(trk._v5_lean_stats)
        v5_calls = int(trk._v5_xfeat_calls)
        audit = list(trk._v5_release.audit_log) if trk._v5_release is not None else []
        last_info = info
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    eidx = [i for i in range(seq.num_frames) if seq.gt_poses[i] is not None]
    pv = [preds[i] for i in eidx]
    gv = [seq.gt_poses[i].astype(np.float64) for i in eidx]
    add_off, adds_off = _add_adds_errs(pv, gv, np.asarray(pts_off, dtype=np.float64))
    add_ctr, adds_ctr = _add_adds_errs(pv, gv, np.asarray(pts_ctr, dtype=np.float64))
    f160_audit = [x for x in audit if 158 <= int(x.get("fid", -1)) <= 165 or 158 <= int(x.get("submit_fid", -1)) <= 165]
    return {
        "seq": sn, "pts_src": pts_src, "n_frames": seq.num_frames, "n_eval": len(eidx),
        "add_vocap": round(vocap_official(add_off), 2), "adds_vocap": round(vocap_official(adds_off), 2),
        "add_auc_off": round(float(compute_bop_auc(add_off)), 2), "adds_auc_off": round(float(compute_bop_auc(adds_off)), 2),
        "add_auc": round(float(compute_bop_auc(add_ctr)), 2), "adds_auc": round(float(compute_bop_auc(adds_ctr)), 2),
        "fg_mean_ms": round(float(np.mean(tms)), 2), "fg_p95_ms": round(float(np.percentile(tms, 95)), 2),
        "drained_ms": round(drained_ms, 2), "drained_fps": round(1000.0 / max(1e-6, drained_ms), 1),
        "v5_xf_calls": v5_calls, "n_steps": len(tms),
        "cam": {"STATIC": int(st.get("cam_static", 0)), "MOVING": int(st.get("cam_moving", 0)), "UNKNOWN": int(st.get("cam_unknown", 0))},
        "audit_counts": dict(Counter(f"{x['kind']}:{x['action']}" for x in audit)),
        "audit_reasons": dict(Counter(x["reason"] for x in audit)),
        "f160_audit": f160_audit[:8],
        "roma": last_info.get("roma_anchors"), "relocs": last_info.get("relocs"), "kfs": last_info.get("kfs"),
        "hash": _pose_hash(pl), "ovf_max": ovf,
    }


def _eval_ho3d(sn: str, cfg, xf, rm, sam, *, seed: int = 2026) -> dict:
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, t0)
    H, W = rgbs[0].shape[:2]
    Toff = seq.gt_poses[t0].astype(np.float64)
    preds = [None] * seq.num_frames
    pl, tms, ovf = [], [], 0

    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        assert trk.initialize_object(0, rgbs[t0], deps[t0], None, frame_id=t0, init_sam2=True, bbox_xyxy=bb0)
        preds[t0] = Toff.copy()
        te0 = time.perf_counter()
        for f in range(t0 + 1, seq.num_frames):
            ts = time.perf_counter()
            poses, info = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            tms.append((time.perf_counter() - ts) * 1e3)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            p0 = np.asarray(poses[0], dtype=np.float32)
            pl.append([p0])
            preds[f] = p0.astype(np.float64) @ Toff
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        torch.cuda.synchronize()
        drained_ms = (time.perf_counter() - te0) * 1e3 / max(1, len(tms))
        st = dict(trk._v5_lean_stats)
        v5_calls = int(trk._v5_xfeat_calls)
        audit = list(trk._v5_release.audit_log) if trk._v5_release is not None else []
        last_info = info
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    vidx = [f for f in range(t0, seq.num_frames) if seq.valid_gt[f]]
    pv = [preds[f] for f in vidx]
    gv = [seq.gt_poses[f].astype(np.float64) for f in vidx]
    add_e, adds_e = _add_adds_errs(pv, gv, np.asarray(seq.model_pts, dtype=np.float64))
    return {
        "seq": sn, "n_frames": seq.num_frames, "t0": t0, "n_eval": len(vidx),
        "add_auc": round(float(compute_bop_auc(add_e)), 2), "adds_auc": round(float(compute_bop_auc(adds_e)), 2),
        "add_vocap": round(vocap_official(add_e), 2), "adds_vocap": round(vocap_official(adds_e), 2),
        "fg_mean_ms": round(float(np.mean(tms)), 2), "fg_p95_ms": round(float(np.percentile(tms, 95)), 2),
        "drained_ms": round(drained_ms, 2), "drained_fps": round(1000.0 / max(1e-6, drained_ms), 1),
        "v5_xf_calls": v5_calls, "n_steps": len(tms),
        "cam": {"STATIC": int(st.get("cam_static", 0)), "MOVING": int(st.get("cam_moving", 0)), "UNKNOWN": int(st.get("cam_unknown", 0))},
        "audit_counts": dict(Counter(f"{x['kind']}:{x['action']}" for x in audit)),
        "audit_reasons": dict(Counter(x["reason"] for x in audit)),
        "roma": last_info.get("roma_anchors"), "relocs": last_info.get("relocs"), "kfs": last_info.get("kfs"),
        "hash": _pose_hash(pl), "ovf_max": ovf,
    }


def _eval_ymt(sn: str, cfg, xf, rm, sam, *, seed: int = 2026) -> dict:
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    objs = list(seq.objects); K_obj = len(objs); H, W = rgbs[0].shape[:2]

    entry_f: dict[int, int] = {}
    for m, o in enumerate(objs):
        for f in range(seq.num_frames):
            if seq.observable[o][f]:
                mk = seq.get_mask(f, o)
                if mk is not None and int((mk > 0).sum()) >= 120:
                    entry_f[m] = f; break

    Toffs, preds_per_obj, pl, tms, ovf = {}, {m: {} for m in range(K_obj)}, [], [], 0
    last_info = {}
    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        te0 = time.perf_counter()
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
                tms.append((time.perf_counter() - ts) * 1e3)
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                pl.append([np.asarray(poses[m], dtype=np.float32) for m in active])
                for m in active:
                    preds_per_obj[m][f] = np.asarray(poses[m], dtype=np.float64) @ Toffs[m]
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        torch.cuda.synchronize()
        drained_ms = (time.perf_counter() - te0) * 1e3 / max(1, len(tms))
        st = dict(trk._v5_lean_stats)
        v5_calls = int(trk._v5_xfeat_calls)
        audit = list(trk._v5_release.audit_log) if trk._v5_release is not None else []
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    per_obj = []
    for m, o in enumerate(objs):
        pv, gv, nm = [], [], 0
        for f in range(seq.num_frames):
            if not seq.observable[o][f]: continue
            gt = seq.get_gt_pose(f, o)
            if gt is None: continue
            if f in preds_per_obj[m]: pv.append(preds_per_obj[m][f]); gv.append(gt.astype(np.float64))
            else: nm += 1
        ae, ase = _add_adds_errs(pv, gv, np.asarray(seq.model_pts[o], dtype=np.float64))
        if nm:
            ae = np.concatenate([ae, np.ones(nm, dtype=np.float64)])
            ase = np.concatenate([ase, np.ones(nm, dtype=np.float64)])
        per_obj.append({
            "obj": o, "n_eval": len(pv), "n_miss": nm,
            "add_auc": round(float(compute_bop_auc(ae)), 2), "adds_auc": round(float(compute_bop_auc(ase)), 2),
            "add_vocap": round(vocap_official(ae), 2), "adds_vocap": round(vocap_official(ase), 2),
        })
    return {
        "seq": sn, "K": K_obj, "n_frames": seq.num_frames,
        "add_auc": round(float(np.mean([x["add_auc"] for x in per_obj])), 2),
        "adds_auc": round(float(np.mean([x["adds_auc"] for x in per_obj])), 2),
        "add_vocap": round(float(np.mean([x["add_vocap"] for x in per_obj])), 2),
        "adds_vocap": round(float(np.mean([x["adds_vocap"] for x in per_obj])), 2),
        "per_obj": per_obj,
        "fg_mean_ms": round(float(np.mean(tms)), 2), "fg_p95_ms": round(float(np.percentile(tms, 95)), 2),
        "drained_ms": round(drained_ms, 2), "drained_fps": round(1000.0 / max(1e-6, drained_ms), 1),
        "v5_xf_calls": v5_calls, "n_steps": len(tms),
        "cam": {"STATIC": int(st.get("cam_static", 0)), "MOVING": int(st.get("cam_moving", 0)), "UNKNOWN": int(st.get("cam_unknown", 0))},
        "audit_counts": dict(Counter(f"{x['kind']}:{x['action']}" for x in audit)),
        "audit_reasons": dict(Counter(x["reason"] for x in audit)),
        "roma": last_info.get("roma_anchors"), "relocs": last_info.get("relocs"), "kfs": last_info.get("kfs"),
        "hash": _pose_hash(pl), "ovf_max": ovf,
    }


def _eval_hope_scene(scene_name: str, cfg, xf, rm, sam, *, seed: int = 2026) -> dict:
    from benchmarks.eval_vnext_v4 import _run_hope_one
    # Use the exact same HOPE helper signature as eval_vnext_v5_lean
    rec, ph, _, ovf, _ = _run_hope_one(Path(os.environ["BAYESSURFEL_EXT_ROOT"]), scene_name, cfg, xf, rm, sam, seed)
    return {"seq": scene_name, "add_vocap": rec["mean_add_vocap"], "adds_vocap": rec["mean_adds_vocap"], "hash": ph, "ovf_max": ovf}


def _agg(rows: list[dict], *, include_ymt_obj: bool = False) -> dict:
    out = {
        "n_seqs": len(rows),
        "add_auc": round(float(np.mean([r["add_auc"] for r in rows])), 2),
        "adds_auc": round(float(np.mean([r["adds_auc"] for r in rows])), 2),
        "add_vocap": round(float(np.mean([r["add_vocap"] for r in rows])), 2),
        "adds_vocap": round(float(np.mean([r["adds_vocap"] for r in rows])), 2),
        "fg_mean_ms": round(float(np.mean([r["fg_mean_ms"] for r in rows])), 2),
        "fg_p95_ms": round(float(np.mean([r["fg_p95_ms"] for r in rows])), 2),
        "drained_ms": round(float(np.mean([r["drained_ms"] for r in rows])), 2),
        "drained_fps": round(1000.0 / max(1e-6, float(np.mean([r["drained_ms"] for r in rows]))), 1),
        "v5_xf_calls_total": sum(r["v5_xf_calls"] for r in rows),
        "n_steps_total": sum(r["n_steps"] for r in rows),
        "cam_totals": {
            "STATIC": sum(r["cam"]["STATIC"] for r in rows),
            "MOVING": sum(r["cam"]["MOVING"] for r in rows),
            "UNKNOWN": sum(r["cam"]["UNKNOWN"] for r in rows),
        },
        "ovf_max": max(r["ovf_max"] for r in rows),
    }
    if all("add_auc_off" in r for r in rows):
        out["add_auc_off"] = round(float(np.mean([r["add_auc_off"] for r in rows])), 2)
        out["adds_auc_off"] = round(float(np.mean([r["adds_auc_off"] for r in rows])), 2)
    if include_ymt_obj:
        objs = [po for r in rows for po in r["per_obj"]]
        out["n_obj_instances"] = len(objs)
        out["obj_add_auc"] = round(float(np.mean([o["add_auc"] for o in objs])), 2)
        out["obj_adds_auc"] = round(float(np.mean([o["adds_auc"] for o in objs])), 2)
    return out


def main() -> None:
    out_path = Path("results/vnext_v5/v5_d5c_async_det.json")
    t0 = time.perf_counter()
    nv_before = _nvidia_smi()
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    print(f"[D5c] commit={commit} nvidia-smi BEFORE: {nv_before}", flush=True)

    d5_ref = json.loads(Path("results/vnext_v5/v5_d5_full33.json").read_text())
    d4b_ref = json.loads(Path("results/vnext_v5/v5_d4b_clean.json").read_text())
    ref_e_b0 = next(r["hash"] for r in d5_ref["per_seq"]["eoat_inline"] if r["seq"] == "bleach0")
    ref_h_ap13 = next(r["hash"] for r in d5_ref["per_seq"]["ho3d_inline"] if r["seq"] == "AP13")
    ref_y_pud = next(r["hash"] for r in d5_ref["per_seq"]["ymt_inline"] if r["seq"] == "008_pudding_box")
    ref_y_k3 = next(r["hash"] for r in d5_ref["per_seq"]["ymt_inline"] if r["seq"] == "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box")
    ref_hope_0003 = d4b_ref["hope_10_inline"]["scene_0003"]["hash"]

    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    print("=== [1/4] bleach0_async x3 (v5_lean=True, new default rule) ===", flush=True)
    b3 = [_eval_eoat("bleach0", _make_cfg("A0", sync_events=False), xf, rm, sam) for _ in range(3)]
    b3_hashes = [r["hash"] for r in b3]
    b3_ok = (len(set(b3_hashes)) == 1)
    print(f"  bleach0_async x3 bit_exact={b3_ok} hash={b3_hashes[0][:16]}... vocap={b3[0]['add_vocap']}/{b3[0]['adds_vocap']} f160={b3[0]['f160_audit']}", flush=True)

    print("=== [2/4] Inline zero-diff parity vs D5 (a18b3da) ===", flush=True)
    in_b0 = _eval_eoat("bleach0", _make_cfg("A0", sync_events=True), xf, rm, sam)
    in_ap13 = _eval_ho3d("AP13", _make_cfg("A0", sync_events=True), xf, rm, sam)
    in_pud = _eval_ymt("008_pudding_box", _make_cfg("A0", sync_events=True), xf, rm, sam)
    in_k3 = _eval_ymt("021_bleach_cleanser_005_tomato_soup_can_008_pudding_box", _make_cfg("A0", sync_events=True), xf, rm, sam)
    in_hope3 = _eval_hope_scene("scene_0003", _make_cfg("A0", sync_events=True), xf, rm, sam)
    inline_parity = {
        "eoat_bleach0": {"new": in_b0["hash"], "d5_ref": ref_e_b0, "equal": in_b0["hash"] == ref_e_b0},
        "ho3d_AP13": {"new": in_ap13["hash"], "d5_ref": ref_h_ap13, "equal": in_ap13["hash"] == ref_h_ap13},
        "ymt_pudding": {"new": in_pud["hash"], "d5_ref": ref_y_pud, "equal": in_pud["hash"] == ref_y_pud},
        "ymt_k3": {"new": in_k3["hash"], "d5_ref": ref_y_k3, "equal": in_k3["hash"] == ref_y_k3},
        "hope_0003": {"new": in_hope3["hash"], "d4b_ref": ref_hope_0003, "equal": (ref_hope_0003 == in_hope3["hash"]) if ref_hope_0003 else None, "add_vocap": in_hope3["add_vocap"], "adds_vocap": in_hope3["adds_vocap"]},
    }
    print("  inline_parity:", {k: v["equal"] for k, v in inline_parity.items()}, flush=True)
    out_path.write_text(json.dumps({"commit": commit, "status": "partial_parity", "bleach0_async_x3": {"bit_exact": b3_ok, "hashes": b3_hashes, "add_vocap": b3[0]["add_vocap"], "adds_vocap": b3[0]["adds_vocap"], "f160_audit": b3[0]["f160_audit"]}, "inline_parity_vs_d5": inline_parity}, indent=2) + "\n")

    print("=== [3/4] Full-33 deterministic async_det (ExactReleaseLedger, v5_paced_30hz=False) ===", flush=True)
    res = {"eoat_async_det": [], "ho3d_async_det": [], "ymt_async_det": []}
    for sn in EOAT_SEQS:
        r = _eval_eoat(sn, _make_cfg("A0", sync_events=False), xf, rm, sam)
        res["eoat_async_det"].append(r)
        print(f"  [EOAT {sn:30s}] vocap={r['add_vocap']:5.2f}/{r['adds_vocap']:5.2f} auc={r['add_auc']:5.2f}/{r['adds_auc']:5.2f} dr={r['drained_ms']:5.2f}ms M={r['cam']['MOVING']} ovf={r['ovf_max']} audit={r['audit_counts']}", flush=True)
    out_path.write_text(json.dumps({"commit": commit, "status": "partial_eoat", "per_seq": res}, indent=2) + "\n")

    for sn in HO3D_SEQS:
        r = _eval_ho3d(sn, _make_cfg("A0", sync_events=False), xf, rm, sam)
        res["ho3d_async_det"].append(r)
        print(f"  [HO3D {sn:6s}] auc={r['add_auc']:5.2f}/{r['adds_auc']:5.2f} dr={r['drained_ms']:5.2f}ms M={r['cam']['MOVING']} ovf={r['ovf_max']} audit={r['audit_counts']}", flush=True)
    out_path.write_text(json.dumps({"commit": commit, "status": "partial_ho3d", "per_seq": res}, indent=2) + "\n")

    for sn in YMT_SEQS:
        r = _eval_ymt(sn, _make_cfg("A0", sync_events=False), xf, rm, sam)
        res["ymt_async_det"].append(r)
        print(f"  [YMT  {sn[:32]:32s} K={r['K']}] auc={r['add_auc']:5.2f}/{r['adds_auc']:5.2f} dr={r['drained_ms']:5.2f}ms M={r['cam']['MOVING']} ovf={r['ovf_max']} audit={r['audit_counts']}", flush=True)
    out_path.write_text(json.dumps({"commit": commit, "status": "partial_ymt", "per_seq": res}, indent=2) + "\n")

    print("=== [4/4] Mandate #100 parity (V5_A8 == V5_A0, async_det across all 3 families) ===", flush=True)
    ea8 = _eval_eoat("bleach0", _make_cfg("A8", sync_events=False), xf, rm, sam)
    ha0 = next(r for r in res["ho3d_async_det"] if r["seq"] == "AP13")
    ha8 = _eval_ho3d("AP13", _make_cfg("A8", sync_events=False), xf, rm, sam)
    ya0 = next(r for r in res["ymt_async_det"] if r["seq"] == "008_pudding_box")
    ya8 = _eval_ymt("008_pudding_box", _make_cfg("A8", sync_events=False), xf, rm, sam)
    y3a0 = next(r for r in res["ymt_async_det"] if r["seq"] == "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box")
    y3a8 = _eval_ymt("021_bleach_cleanser_005_tomato_soup_can_008_pudding_box", _make_cfg("A8", sync_events=False), xf, rm, sam)
    parity = {
        "eoat_bleach0_async_det": {"A0": b3[0]["hash"], "A8": ea8["hash"], "equal": b3[0]["hash"] == ea8["hash"], "add_vocap": b3[0]["add_vocap"], "adds_vocap": b3[0]["adds_vocap"]},
        "ho3d_AP13_async_det": {"A0": ha0["hash"], "A8": ha8["hash"], "equal": ha0["hash"] == ha8["hash"], "add_auc": ha0["add_auc"], "adds_auc": ha0["adds_auc"]},
        "ymt_pudding_async_det": {"A0": ya0["hash"], "A8": ya8["hash"], "equal": ya0["hash"] == ya8["hash"], "add_auc": ya0["add_auc"], "adds_auc": ya0["adds_auc"]},
        "ymt_k3_async_det": {"A0": y3a0["hash"], "A8": y3a8["hash"], "equal": y3a0["hash"] == y3a8["hash"], "add_auc": y3a0["add_auc"], "adds_auc": y3a0["adds_auc"]},
    }

    agg = {
        "eoat_async_det": _agg(res["eoat_async_det"]),
        "ho3d_async_det": _agg(res["ho3d_async_det"]),
        "ymt_async_det": _agg(res["ymt_async_det"], include_ymt_obj=True),
        "pooled_33_async_det": _agg(res["eoat_async_det"] + res["ho3d_async_det"] + res["ymt_async_det"]),
    }
    ovf_global = max(
        max(r["ovf_max"] for v in res.values() for r in v),
        max(r["ovf_max"] for r in b3),
        in_b0["ovf_max"], in_ap13["ovf_max"], in_pud["ovf_max"], in_k3["ovf_max"], in_hope3["ovf_max"],
        ea8["ovf_max"], ha8["ovf_max"], ya8["ovf_max"], y3a8["ovf_max"],
    )
    nv_after = _nvidia_smi()
    print(f"[D5c] nvidia-smi AFTER: {nv_after}", flush=True)
    print("=== D5c SUMMARY ===", json.dumps({
        "bleach0_async_x3_bit_exact": b3_ok,
        "inline_parity_all_equal": all(v["equal"] is not False for v in inline_parity.values()),
        "mandate_100_all_equal": all(v["equal"] for v in parity.values()),
        "ovf_max_global": ovf_global,
        "summary": agg,
    }, indent=2), flush=True)

    out_path.write_text(json.dumps({
        "protocol": "V5-Lean D5c Deterministic async_det Full-33 Verification (#193)",
        "commit": commit,
        "seed": 2026,
        "status": "complete",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "nvidia_smi_before": nv_before,
        "nvidia_smi_after": nv_after,
        "bleach0_async_x3": {"bit_exact": b3_ok, "hashes": b3_hashes, "add_vocap": b3[0]["add_vocap"], "adds_vocap": b3[0]["adds_vocap"], "add_auc": b3[0]["add_auc"], "adds_auc": b3[0]["adds_auc"], "f160_audit": b3[0]["f160_audit"], "audit_counts": b3[0]["audit_counts"], "ovf_max": max(r["ovf_max"] for r in b3)},
        "inline_parity_vs_d5": inline_parity,
        "inline_parity_all_equal": all(v["equal"] is not False for v in inline_parity.values()),
        "mandate_100_all_equal": all(v["equal"] for v in parity.values()),
        "parity_a8_vs_a0": parity,
        "ovf_max_global": ovf_global,
        "summary": agg,
        "vs_d5_inline_and_paced30": {
            fam: {
                "d5_inline": d5_ref["summary"][f"{fam}_inline"]["add_auc"],
                "d5_paced30": d5_ref["summary"][f"{fam}_async30"]["add_auc"],
                "d5c_async_det": agg[f"{fam}_async_det"]["add_auc"],
                "gain_vs_d5_paced30": round(agg[f"{fam}_async_det"]["add_auc"] - d5_ref["summary"][f"{fam}_async30"]["add_auc"], 2),
                "gap_vs_d5_inline": round(agg[f"{fam}_async_det"]["add_auc"] - d5_ref["summary"][f"{fam}_inline"]["add_auc"], 2),
            }
            for fam in ("eoat", "ho3d", "ymt", "pooled_33")
        },
        "per_seq": res,
    }, indent=2) + "\n")
    print(f"=== SAVED {out_path} ({round(time.perf_counter() - t0, 2)}s) ===", flush=True)


if __name__ == "__main__":
    main()
