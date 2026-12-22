"""D5: Paired Full-33 Evaluation on Frozen vnext/v5 @ a18b3da (#178).

Runs V5-Lean (use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False, seed=2026, warn_only=False)
across ALL 33 classic real sequences in BOTH inline and async30 modes:
  - YCBInEOAT All-9 (9/9, official GT->pred VOCap < 0.1 m on uncentered points.xyz + BOP AUC)
  - HO3D-v3 (13/13, BOP AUC + official GT->pred VOCap < 0.1 m)
  - YCBMultiTrack-Real (11/11, exact entry_f joint disjoint init, missed-obs penalty, BOP AUC + VOCap)
Also checks Mandate #100 parity (V5_A8 == V5_A0, 0 differing live bytes) across ALL 3 families
(EOAT bleach0_async, HO3D AP13, YMT 008_pudding_box, YMT K=3), records drained ms/FPS,
v5_xf / STATIC / MOVING / UNKNOWN counts, ovf_max_global == 0, and nvidia-smi before/after.
Zero core edits; zero post-t0 GT fed to trk.step(...).
"""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import sys
import time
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


def _nvidia_smi() -> str:
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,clocks.sm,memory.used,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()


def _pose_hash(pl: list[list[np.ndarray]]) -> str:
    h = hashlib.sha256()
    for fp in pl:
        for p in fp:
            h.update(np.ascontiguousarray(p, dtype=np.float32).tobytes())
    return h.hexdigest()


def _make_cfg(mode: str = "A0", *, sync_events: bool = True, paced_30hz: bool = False):
    return tv15.V15Config(
        ablation_mode=mode,
        sync_events=sync_events,
        use_vnext_v5=True,
        v5_lean=True,
        v5_sam_overlap=False,
        v5_paced_30hz=paced_30hz,
    )


def _add_adds_errs(preds: list[np.ndarray | None], gts: list[np.ndarray | None], pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    add_e, adds_e = [], []
    for p, g in zip(preds, gts):
        if p is None or g is None or not np.isfinite(p).all() or not np.isfinite(g).all() or np.linalg.det(p[:3, :3]) < 0.99:
            add_e.append(float("inf"))
            adds_e.append(float("inf"))
            continue
        pp = pts @ p[:3, :3].T + p[:3, 3]
        gg = pts @ g[:3, :3].T + g[:3, 3]
        add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
        adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
    return np.asarray(add_e, dtype=np.float64), np.asarray(adds_e, dtype=np.float64)


def _eval_ho3d_seq(sn: str, cfg, xf, rm, sam, *, seed: int = 2026, paced: bool = False) -> dict:
    seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
    t0 = int(np.argmax(seq.valid_gt))
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, t0)
    H, W = rgbs[0].shape[:2]
    Toff = seq.gt_poses[t0].astype(np.float64)
    preds: list[np.ndarray | None] = [None] * seq.num_frames
    pl, tms, ovf = [], [], 0

    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        assert trk.initialize_object(0, rgbs[t0], deps[t0], None, frame_id=t0, init_sam2=True, bbox_xyxy=bb0), f"HO3D {sn} init failed"
        preds[t0] = Toff.copy()
        te0 = time.perf_counter()
        for f in range(t0 + 1, seq.num_frames):
            ts = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1e3
            tms.append(dt)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            p0 = np.asarray(poses[0], dtype=np.float32)
            pl.append([p0])
            preds[f] = p0.astype(np.float64) @ Toff
            if paced and dt < 33.333:
                time.sleep((33.333 - dt) / 1000.0)
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        torch.cuda.synchronize()
        drained_ms = (time.perf_counter() - te0) * 1e3 / max(1, len(tms))
        st = dict(trk._v5_lean_stats)
        v5_calls = int(trk._v5_xfeat_calls)
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    vidx = [f for f in range(t0, seq.num_frames) if seq.valid_gt[f]]
    pv = [preds[f] for f in vidx]
    gv = [seq.gt_poses[f].astype(np.float64) for f in vidx]
    pts = np.asarray(seq.model_pts, dtype=np.float64)
    add_e, adds_e = _add_adds_errs(pv, gv, pts)
    return {
        "seq": sn, "n_frames": seq.num_frames, "t0": t0, "n_eval": len(vidx),
        "add_auc": round(float(compute_bop_auc(add_e)), 2), "adds_auc": round(float(compute_bop_auc(adds_e)), 2),
        "add_vocap": round(vocap_official(add_e), 2), "adds_vocap": round(vocap_official(adds_e), 2),
        "fg_mean_ms": round(float(np.mean(tms)), 2), "fg_p95_ms": round(float(np.percentile(tms, 95)), 2),
        "drained_ms": round(drained_ms, 2), "drained_fps": round(1000.0 / max(1e-6, drained_ms), 1),
        "v5_xf_calls": v5_calls, "n_steps": len(tms),
        "cam": {"STATIC": int(st.get("cam_static", 0)), "MOVING": int(st.get("cam_moving", 0)), "UNKNOWN": int(st.get("cam_unknown", 0))},
        "hash": _pose_hash(pl), "ovf_max": ovf,
    }


def _eval_eoat_seq(sn: str, cfg, xf, rm, sam, *, seed: int = 2026, paced: bool = False) -> dict:
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
    pts_off, pts_src = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn)
    pts_ctr, _, _ = deterministic_centered_model_pts(seq)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    m0 = (seq.get_mask(0) > 0).astype(np.uint8)
    H, W = rgbs[0].shape[:2]
    Toff = seq.gt_poses[0].astype(np.float64)
    preds: list[np.ndarray | None] = [None] * seq.num_frames
    pl, tms, ovf = [], [], 0

    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        assert trk.initialize_object(0, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True), f"EOAT {sn} init failed"
        preds[0] = Toff.copy()
        te0 = time.perf_counter()
        for f in range(1, seq.num_frames):
            ts = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1e3
            tms.append(dt)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            p0 = np.asarray(poses[0], dtype=np.float32)
            pl.append([p0])
            preds[f] = p0.astype(np.float64) @ Toff
            if paced and dt < 33.333:
                time.sleep((33.333 - dt) / 1000.0)
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        torch.cuda.synchronize()
        drained_ms = (time.perf_counter() - te0) * 1e3 / max(1, len(tms))
        st = dict(trk._v5_lean_stats)
        v5_calls = int(trk._v5_xfeat_calls)
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    eidx = [i for i in range(seq.num_frames) if seq.gt_poses[i] is not None]
    pv = [preds[i] for i in eidx]
    gv = [seq.gt_poses[i].astype(np.float64) for i in eidx]
    add_off, adds_off = _add_adds_errs(pv, gv, np.asarray(pts_off, dtype=np.float64))
    add_ctr, adds_ctr = _add_adds_errs(pv, gv, np.asarray(pts_ctr, dtype=np.float64))
    return {
        "seq": sn, "pts_src": pts_src, "n_frames": seq.num_frames, "n_eval": len(eidx),
        "add_vocap": round(vocap_official(add_off), 2), "adds_vocap": round(vocap_official(adds_off), 2),
        "add_auc_off": round(float(compute_bop_auc(add_off)), 2), "adds_auc_off": round(float(compute_bop_auc(adds_off)), 2),
        "add_auc": round(float(compute_bop_auc(add_ctr)), 2), "adds_auc": round(float(compute_bop_auc(adds_ctr)), 2),
        "fg_mean_ms": round(float(np.mean(tms)), 2), "fg_p95_ms": round(float(np.percentile(tms, 95)), 2),
        "drained_ms": round(drained_ms, 2), "drained_fps": round(1000.0 / max(1e-6, drained_ms), 1),
        "v5_xf_calls": v5_calls, "n_steps": len(tms),
        "cam": {"STATIC": int(st.get("cam_static", 0)), "MOVING": int(st.get("cam_moving", 0)), "UNKNOWN": int(st.get("cam_unknown", 0))},
        "hash": _pose_hash(pl), "ovf_max": ovf,
    }


def _eval_ymt_seq(sn: str, cfg, xf, rm, sam, *, seed: int = 2026, paced: bool = False) -> dict:
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
    deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    objs = list(seq.objects)
    K_obj = len(objs)
    H, W = rgbs[0].shape[:2]

    # Exact frozen entry_f protocol from eval_v15_all33_frozen.py
    entry_f: dict[int, int] = {}
    for m, o in enumerate(objs):
        for f in range(seq.num_frames):
            if seq.observable[o][f]:
                mk = seq.get_mask(f, o)
                if mk is not None and int((mk > 0).sum()) >= 120:
                    entry_f[m] = f
                    break

    Toffs: dict[int, np.ndarray] = {}
    preds_per_obj: dict[int, dict[int, np.ndarray]] = {m: {} for m in range(K_obj)}
    pl, tms, ovf = [], [], 0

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

            active_non_ent = [m for m in range(K_obj) if trk.initialized[m] and m not in entrants]
            if active_non_ent:
                ts = time.perf_counter()
                poses, _ = trk.step(rgbs[f], deps[f], skip_obj_ids=entrants)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - ts) * 1e3
                tms.append(dt)
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                pl.append([np.asarray(poses[m], dtype=np.float32) for m in active_non_ent])
                for m in active_non_ent:
                    preds_per_obj[m][f] = np.asarray(poses[m], dtype=np.float64) @ Toffs[m]
                if paced and dt < 33.333:
                    time.sleep((33.333 - dt) / 1000.0)
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        torch.cuda.synchronize()
        drained_ms = (time.perf_counter() - te0) * 1e3 / max(1, len(tms))
        st = dict(trk._v5_lean_stats)
        v5_calls = int(trk._v5_xfeat_calls)
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    per_obj = []
    for m, o in enumerate(objs):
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
                gv.append(gt.astype(np.float64))
            else:
                n_miss += 1
        pts = np.asarray(seq.model_pts[o], dtype=np.float64)
        ae, ase = _add_adds_errs(pv, gv, pts)
        if n_miss > 0:
            ae = np.concatenate([ae, np.ones(n_miss, dtype=np.float64)])
            ase = np.concatenate([ase, np.ones(n_miss, dtype=np.float64)])
        per_obj.append({
            "obj": o, "n_eval": len(pv), "n_miss": n_miss,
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
        "hash": _pose_hash(pl), "ovf_max": ovf,
    }


def _agg_family(rows: list[dict], *, include_ymt_obj: bool = False) -> dict:
    if not rows:
        return {}
    cam_s = sum(r["cam"]["STATIC"] for r in rows)
    cam_m = sum(r["cam"]["MOVING"] for r in rows)
    cam_u = sum(r["cam"]["UNKNOWN"] for r in rows)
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
        "cam_totals": {"STATIC": cam_s, "MOVING": cam_m, "UNKNOWN": cam_u},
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
        out["obj_add_vocap"] = round(float(np.mean([o["add_vocap"] for o in objs])), 2)
        out["obj_adds_vocap"] = round(float(np.mean([o["adds_vocap"] for o in objs])), 2)
    return out


def _save_partial(out_path: Path, payload: dict) -> None:
    out_path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    out_path = Path("results/vnext_v5/v5_d5_full33.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seed = 2026
    t0 = time.perf_counter()
    nv_before = _nvidia_smi()
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    print(f"[D5] commit={commit} nvidia-smi BEFORE: {nv_before}", flush=True)

    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    if "--parity-only-resume" in sys.argv and out_path.exists():
        print(f"[D5] Resuming from checkpoint {out_path} for Mandate #100 parity + finalize", flush=True)
        results = json.loads(out_path.read_text())["per_seq"]
    else:
        results = {
            "eoat_inline": [], "eoat_async30": [],
            "ho3d_inline": [], "ho3d_async30": [],
            "ymt_inline": [], "ymt_async30": [],
        }
        print("=== [1/3] YCBInEOAT All-9 (inline + async30, official VOCap + BOP AUC) ===", flush=True)

        for sn in EOAT_SEQS:
            ri = _eval_eoat_seq(sn, _make_cfg("A0", sync_events=True), xf, rm, sam, seed=seed)
            ra = _eval_eoat_seq(sn, _make_cfg("A0", sync_events=False, paced_30hz=True), xf, rm, sam, seed=seed, paced=True)
            results["eoat_inline"].append(ri)
            results["eoat_async30"].append(ra)
            print(
                f"  [EOAT {sn:30s}] vocap in={ri['add_vocap']:5.2f}/{ri['adds_vocap']:5.2f} a30={ra['add_vocap']:5.2f}/{ra['adds_vocap']:5.2f} "
                f"| auc(ctr) in={ri['add_auc']:5.2f}/{ri['adds_auc']:5.2f} a30={ra['add_auc']:5.2f}/{ra['adds_auc']:5.2f} "
                f"| dr={ri['drained_ms']:5.2f}ms fg={ra['fg_mean_ms']:5.2f}ms M={ri['cam']['MOVING']}/{ra['cam']['MOVING']} ovf={ri['ovf_max']}/{ra['ovf_max']}",
                flush=True,
            )
        _save_partial(out_path, {"commit": commit, "status": "partial_eoat_done", "per_seq": results})

        print("=== [2/3] HO3D-v3 13/13 (inline + async30) ===", flush=True)
        for sn in HO3D_SEQS:
            ri = _eval_ho3d_seq(sn, _make_cfg("A0", sync_events=True), xf, rm, sam, seed=seed)
            ra = _eval_ho3d_seq(sn, _make_cfg("A0", sync_events=False, paced_30hz=True), xf, rm, sam, seed=seed, paced=True)
            results["ho3d_inline"].append(ri)
            results["ho3d_async30"].append(ra)
            print(
                f"  [HO3D {sn:6s}] auc in={ri['add_auc']:5.2f}/{ri['adds_auc']:5.2f} a30={ra['add_auc']:5.2f}/{ra['adds_auc']:5.2f} "
                f"| dr={ri['drained_ms']:5.2f}ms fg={ra['fg_mean_ms']:5.2f}ms M={ri['cam']['MOVING']}/{ra['cam']['MOVING']} ovf={ri['ovf_max']}/{ra['ovf_max']}",
                flush=True,
            )
        _save_partial(out_path, {"commit": commit, "status": "partial_ho3d_done", "per_seq": results})

        print("=== [3/3] YCBMultiTrack-Real 11/11 (inline + async30, exact entry_f) ===", flush=True)
        for sn in YMT_SEQS:
            ri = _eval_ymt_seq(sn, _make_cfg("A0", sync_events=True), xf, rm, sam, seed=seed)
            ra = _eval_ymt_seq(sn, _make_cfg("A0", sync_events=False, paced_30hz=True), xf, rm, sam, seed=seed, paced=True)
            results["ymt_inline"].append(ri)
            results["ymt_async30"].append(ra)
            print(
                f"  [YMT  {sn[:32]:32s} K={ri['K']}] auc in={ri['add_auc']:5.2f}/{ri['adds_auc']:5.2f} a30={ra['add_auc']:5.2f}/{ra['adds_auc']:5.2f} "
                f"| dr={ri['drained_ms']:5.2f}ms fg={ra['fg_mean_ms']:5.2f}ms M={ri['cam']['MOVING']}/{ra['cam']['MOVING']} ovf={ri['ovf_max']}/{ra['ovf_max']}",
                flush=True,
            )
        _save_partial(out_path, {"commit": commit, "status": "partial_ymt_done", "per_seq": results})


    print("=== [PARITY] Mandate #100 V5_A8 == V5_A0 (all 3 families) ===", flush=True)
    e_a0 = _eval_eoat_seq("bleach0", _make_cfg("A0", sync_events=False, paced_30hz=False), xf, rm, sam, seed=seed)
    e_a8 = _eval_eoat_seq("bleach0", _make_cfg("A8", sync_events=False, paced_30hz=False), xf, rm, sam, seed=seed)
    h_a0 = _eval_ho3d_seq("AP13", _make_cfg("A0", sync_events=True), xf, rm, sam, seed=seed)
    h_a8 = _eval_ho3d_seq("AP13", _make_cfg("A8", sync_events=True), xf, rm, sam, seed=seed)
    y_a0 = _eval_ymt_seq("008_pudding_box", _make_cfg("A0", sync_events=True), xf, rm, sam, seed=seed)
    y_a8 = _eval_ymt_seq("008_pudding_box", _make_cfg("A8", sync_events=True), xf, rm, sam, seed=seed)
    y3_a0 = _eval_ymt_seq("021_bleach_cleanser_005_tomato_soup_can_008_pudding_box", _make_cfg("A0", sync_events=True), xf, rm, sam, seed=seed)
    y3_a8 = _eval_ymt_seq("021_bleach_cleanser_005_tomato_soup_can_008_pudding_box", _make_cfg("A8", sync_events=True), xf, rm, sam, seed=seed)
    parity = {
        "eoat_bleach0_async": {"A0": e_a0["hash"], "A8": e_a8["hash"], "equal": e_a0["hash"] == e_a8["hash"], "add_vocap": e_a0["add_vocap"], "adds_vocap": e_a0["adds_vocap"], "add_auc": e_a0["add_auc"], "adds_auc": e_a0["adds_auc"]},
        "ho3d_AP13_inline": {"A0": h_a0["hash"], "A8": h_a8["hash"], "equal": h_a0["hash"] == h_a8["hash"], "add_auc": h_a0["add_auc"], "adds_auc": h_a0["adds_auc"]},
        "ymt_pudding_inline": {"A0": y_a0["hash"], "A8": y_a8["hash"], "equal": y_a0["hash"] == y_a8["hash"], "add_auc": y_a0["add_auc"], "adds_auc": y_a0["adds_auc"]},
        "ymt_k3_inline": {"A0": y3_a0["hash"], "A8": y3_a8["hash"], "equal": y3_a0["hash"] == y3_a8["hash"], "add_auc": y3_a0["add_auc"], "adds_auc": y3_a0["adds_auc"]},
    }
    ovf_global = max(
        max(r["ovf_max"] for v in results.values() for r in v),
        e_a0["ovf_max"], e_a8["ovf_max"], h_a0["ovf_max"], h_a8["ovf_max"],
        y_a0["ovf_max"], y_a8["ovf_max"], y3_a0["ovf_max"], y3_a8["ovf_max"],
    )

    agg = {
        "eoat_inline": _agg_family(results["eoat_inline"]),
        "eoat_async30": _agg_family(results["eoat_async30"]),
        "ho3d_inline": _agg_family(results["ho3d_inline"]),
        "ho3d_async30": _agg_family(results["ho3d_async30"]),
        "ymt_inline": _agg_family(results["ymt_inline"], include_ymt_obj=True),
        "ymt_async30": _agg_family(results["ymt_async30"], include_ymt_obj=True),
    }
    all_in = results["eoat_inline"] + results["ho3d_inline"] + results["ymt_inline"]
    all_a30 = results["eoat_async30"] + results["ho3d_async30"] + results["ymt_async30"]
    agg["pooled_33_inline"] = _agg_family(all_in)
    agg["pooled_33_async30"] = _agg_family(all_a30)
    gaps = {
        fam: {
            "add_auc_diff": round(agg[f"{fam}_async30"]["add_auc"] - agg[f"{fam}_inline"]["add_auc"], 2),
            "adds_auc_diff": round(agg[f"{fam}_async30"]["adds_auc"] - agg[f"{fam}_inline"]["adds_auc"], 2),
            "add_vocap_diff": round(agg[f"{fam}_async30"]["add_vocap"] - agg[f"{fam}_inline"]["add_vocap"], 2),
            "adds_vocap_diff": round(agg[f"{fam}_async30"]["adds_vocap"] - agg[f"{fam}_inline"]["adds_vocap"], 2),
        }
        for fam in ("eoat", "ho3d", "ymt", "pooled_33")
    }
    nv_after = _nvidia_smi()
    print(f"[D5] nvidia-smi AFTER: {nv_after}", flush=True)
    print("=== D5 SUMMARY ===", json.dumps({
        "summary": agg, "async30_minus_inline": gaps,
        "mandate_100_all_equal": all(v["equal"] for v in parity.values()),
        "ovf_max_global": ovf_global,
    }, indent=2), flush=True)

    _save_partial(out_path, {
        "protocol": "V5-Lean D5 Paired Full-33 Benchmark (frozen vnext/v5 @ a18b3da, #178)",
        "commit": commit,
        "seed": seed,
        "status": "complete",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "nvidia_smi_before": nv_before,
        "nvidia_smi_after": nv_after,
        "summary": agg,
        "async30_minus_inline": gaps,
        "mandate_100_all_equal": all(v["equal"] for v in parity.values()),
        "ovf_max_global": ovf_global,
        "parity_a8_vs_a0": parity,
        "per_seq": results,
    })
    print(f"=== SAVED {out_path} ({round(time.perf_counter() - t0, 2)}s) ===", flush=True)


if __name__ == "__main__":
    main()
