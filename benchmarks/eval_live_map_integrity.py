"""Task 1 & Task 2 Pre-Real Dry-Run on Frozen vnext/v5 @ fa89da6 (#206).

Task 1 -> results/vnext_v5/isaac_map_integrity_dryrun.json
  Replays Isaac Sim S1, S2 (isaac_sim_v1) + B2_static_cam_spin_occ (isaac_sim_v2) through
  V5-Lean A0, A1, and A8 (seed=2026, warn_only=False, zero post-t0 GT, ovf_max=0).
  Measures ACTUAL committed durable writes from V5OrderedDurableWriter.ordered_log &
  MapTransactionManager.read_committed():
    - total commits, vetoes, veto rate, veto reasons, longest abstention (frames)
    - count/fraction of committed writes with >5 mm ADD error (also >10 mm / >5 deg)
    - wrong-object assignment count (closer to another object GT centroid than own GT)
    - retained unique 2 mm voxel surface coverage ratio vs A0 (>=80% check)
    - live pose equality A8 == A0

Task 2 -> results/vnext_v5/isaac_b1b2_forensics.json
  Read-only observer wrapper around estimate_camera_egomotion_v5 (zero core edits):
    - B1_moving_cam_k4: cam_counts (S/M/U), id_med_px quantiles, reproj_drop quantiles, n_prior_applied
    - B2_static_cam_spin_occ: first divergence frame (>5mm / >5deg) v15.2 vs V5-Lean,
      cam_counts (false MOVING check), per-stage ms (xf / dt_cam / sam / em / wr / lc / oth).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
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
import bayessurfel_v15.v5_camera as v5cam
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2


def _load_isaac(seq_dir: Path) -> dict:
    meta = json.loads((seq_dir / "intrinsics.json").read_text())
    gt = np.load(seq_dir / "gt_poses.npz")
    K = gt["K"].astype(np.float64)
    gt_poses = gt["gt_poses_cam"].astype(np.float64)
    n_f, K_obj = gt_poses.shape[:2]
    rgbs = [cv2.cvtColor(cv2.imread(str(seq_dir / "rgb" / f"{f:06d}.jpg")), cv2.COLOR_BGR2RGB) for f in range(n_f)]
    deps = [cv2.imread(str(seq_dir / "depth_mm" / f"{f:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001 for f in range(n_f)]
    t0_masks = [(cv2.imread(str(seq_dir / "t0_masks" / f"obj_{oi}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) for oi in range(K_obj)]
    eval_pts = [np.load(seq_dir / f"eval_pts_{oi}.npy").astype(np.float64) for oi in range(K_obj)]
    return {"meta": meta, "K": K, "gt_poses": gt_poses, "n_f": n_f, "K_obj": K_obj, "rgbs": rgbs, "deps": deps, "t0_masks": t0_masks, "eval_pts": eval_pts}


def _pose_hash(poses_seq: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(poses_seq[1:], dtype=np.float32).tobytes())
    return h.hexdigest()


def _rot_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.clip((np.trace(R1.T @ R2) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(tr)))


def _add_mm(pts: np.ndarray, P: np.ndarray, G: np.ndarray) -> float:
    if not (np.isfinite(P).all() and np.isfinite(G).all()):
        return float("inf")
    pp = pts @ P[:3, :3].T + P[:3, 3]
    gg = pts @ G[:3, :3].T + G[:3, 3]
    return float(np.linalg.norm(gg - pp, axis=1).mean() * 1000.0)


def _unique_2mm_voxels(store) -> int:
    if store is None:
        return 0
    st = store.read_committed()
    mu = st["mu"]
    act = st["active"]
    if isinstance(mu, torch.Tensor):
        mu = mu.detach().cpu().numpy()
    if isinstance(act, torch.Tensor):
        act = act.detach().cpu().numpy()
    pts = mu[act > 0]
    if pts.size == 0:
        return 0
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.size == 0:
        return 0
    vox = np.floor(pts / 0.002).astype(np.int64)
    return int(np.unique(vox, axis=0).shape[0])


def _quantiles(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "p10": None, "p50": None, "p90": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "p10": None, "p50": None, "p90": None, "max": None}
    return {
        "n": int(arr.size),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(arr.max()), 3),
    }


def _run_scene_mode(sd: dict, cfg, xf, rm, sam, *, seed: int = 2026, observe_cam: bool = False) -> dict:
    H, W = sd["rgbs"][0].shape[:2]
    n_f, K_obj = sd["n_f"], sd["K_obj"]
    preds = np.full((n_f, K_obj, 4, 4), np.nan, dtype=np.float64)
    tms, ovf = [], 0
    cam_records: list[dict] = []

    orig_cam_fn = v5cam.estimate_camera_egomotion_v5
    if observe_cam:
        def _wrapped_cam(*args, **kwargs):
            res = orig_cam_fn(*args, **kwargs)
            cam_records.append({
                "status": str(res.status),
                "id_med_px": float(res.id_med_px),
                "cand_med_px": float(res.cand_med_px),
                "reproj_drop": float(res.id_med_px - res.cand_med_px),
                "inlier_frac": float(res.inlier_frac),
                "n_inliers": int(res.n_inliers),
                "d_trans_mm": float(res.d_trans_mm),
                "d_rot_deg": float(res.d_rot_deg),
                "reason": str(res.reason),
            })
            return res
        v5cam.estimate_camera_egomotion_v5 = _wrapped_cam

    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(sd["K"], H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    try:
        disj = trk.sam_mgr.init_objects_from_masks({i: sd["t0_masks"][i] for i in range(K_obj)}, sd["rgbs"][0], frame_id=0, depth_m=sd["deps"][0])
        toffs = [sd["gt_poses"][0, oi].astype(np.float64) for oi in range(K_obj)]
        for oi in range(K_obj):
            assert trk.initialize_object(oi, sd["rgbs"][0], sd["deps"][0], disj[oi], frame_id=0, init_sam2=False)
            preds[0, oi] = toffs[oi]
        for f in range(1, n_f):
            t0 = time.perf_counter()
            pl, _ = trk.step(sd["rgbs"][f], sd["deps"][f])
            torch.cuda.synchronize()
            tms.append((time.perf_counter() - t0) * 1000.0)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            for oi in range(K_obj):
                preds[f, oi] = np.asarray(pl[oi], dtype=np.float64) @ toffs[oi]
        outcomes = trk._v5_writer.drain() if trk._v5_writer is not None else []
        vox_per_obj = [_unique_2mm_voxels(trk._v5_writer.stores[m]) for m in range(K_obj)] if trk._v5_writer is not None else [0] * K_obj
        lean_stats = dict(trk._v5_lean_stats) if trk._v5_lean_stats else {}
        xf_calls = int(trk._v5_xfeat_calls)
    finally:
        if observe_cam:
            v5cam.estimate_camera_egomotion_v5 = orig_cam_fn
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    # Compute committed durable write accuracy against exact simulator GT!
    commits = [oc for oc in outcomes if oc.status == "commit"]
    vetoes = [oc for oc in outcomes if oc.status == "veto"]
    faults = [oc for oc in outcomes if oc.status == "fault"]
    veto_reasons = dict(Counter(oc.reason for oc in vetoes))

    gt5_cnt = 0
    gt10_cnt = 0
    rot5_cnt = 0
    wrong_obj_cnt = 0
    commit_add_mms = []
    commit_fids_by_obj: dict[int, list[int]] = {m: [] for m in range(K_obj)}

    for oc in commits:
        f = int(oc.frame_id)
        m = int(oc.slot)
        commit_fids_by_obj[m].append(f)
        if not (0 <= f < n_f and 0 <= m < K_obj):
            continue
        P = preds[f, m]
        G = sd["gt_poses"][f, m]
        err = _add_mm(sd["eval_pts"][m], P, G)
        rerr = _rot_deg(P[:3, :3], G[:3, :3]) if np.isfinite(P).all() else float("inf")
        commit_add_mms.append(err)
        if err > 5.0:
            gt5_cnt += 1
        if err > 10.0:
            gt10_cnt += 1
        if rerr > 5.0:
            rot5_cnt += 1
        # Wrong-object assignment: predicted center closer to another object's GT center by >10mm
        if K_obj > 1 and np.isfinite(P).all():
            d_own = float(np.linalg.norm(P[:3, 3] - G[:3, 3]) * 1000.0)
            for m2 in range(K_obj):
                if m2 == m:
                    continue
                d_oth = float(np.linalg.norm(P[:3, 3] - sd["gt_poses"][f, m2, :3, 3]) * 1000.0)
                if d_oth + 10.0 < d_own:
                    wrong_obj_cnt += 1
                    break

    # Longest abstention duration (max consecutive frames without a commit per object)
    max_abst_per_obj = []
    for m in range(K_obj):
        cf = sorted(set(commit_fids_by_obj[m]))
        if not cf:
            max_abst_per_obj.append(n_f - 1)
        else:
            gaps = [cf[0]] + [cf[i] - cf[i - 1] - 1 for i in range(1, len(cf))] + [(n_f - 1) - cf[-1]]
            max_abst_per_obj.append(int(max(gaps)))

    tot_att = len(commits) + len(vetoes)
    mean_ms = float(np.mean(tms))
    ns = max(1, int(lean_stats.get("n_steps", len(tms))))
    stage_ms = None
    if lean_stats:
        sum_known = sum(lean_stats.get(k, 0.0) for k in ("xfeat_ms", "dt_cam_ms", "sam_ms", "em_ms", "writer_ms", "lifecycle_ms")) / ns
        stage_ms = {
            "xfeat_ms": round(lean_stats.get("xfeat_ms", 0.0) / ns, 3),
            "dt_cam_ms": round(lean_stats.get("dt_cam_ms", 0.0) / ns, 3),
            "sam_ms": round(lean_stats.get("sam_ms", 0.0) / ns, 3),
            "em_ms": round(lean_stats.get("em_ms", 0.0) / ns, 3),
            "writer_ms": round(lean_stats.get("writer_ms", 0.0) / ns, 3),
            "lifecycle_ms": round(lean_stats.get("lifecycle_ms", 0.0) / ns, 3),
            "other_ms": round(max(0.0, mean_ms - sum_known), 3),
            "total_ms": round(mean_ms, 3),
        }

    return {
        "pose_hash": _pose_hash(preds),
        "preds": preds,
        "ovf_max": ovf,
        "step_mean_ms": round(mean_ms, 2),
        "step_fps": round(1000.0 / max(1e-6, mean_ms), 1),
        "v5_xf_per_f": round(xf_calls / max(1, len(tms)), 3),
        "commits": len(commits),
        "vetoes": len(vetoes),
        "faults": len(faults),
        "veto_rate": round(len(vetoes) / max(1, tot_att), 4),
        "veto_reasons": veto_reasons,
        "commit_gt5mm_cnt": gt5_cnt,
        "commit_gt5mm_frac": round(gt5_cnt / max(1, len(commits)), 4),
        "commit_gt10mm_cnt": gt10_cnt,
        "commit_gt10mm_frac": round(gt10_cnt / max(1, len(commits)), 4),
        "commit_rot5deg_cnt": rot5_cnt,
        "wrong_obj_cnt": wrong_obj_cnt,
        "commit_add_med_mm": round(float(np.median(commit_add_mms)), 2) if commit_add_mms else None,
        "commit_add_p95_mm": round(float(np.percentile(commit_add_mms, 95)), 2) if commit_add_mms else None,
        "max_abstention_frames_per_obj": max_abst_per_obj,
        "max_abstention_frames": int(max(max_abst_per_obj)) if max_abst_per_obj else 0,
        "unique_2mm_voxels_per_obj": vox_per_obj,
        "unique_2mm_voxels_total": int(sum(vox_per_obj)),
        "stage_ms": stage_ms,
        "cam_stats": {
            "STATIC": int(lean_stats.get("cam_static", 0)),
            "MOVING": int(lean_stats.get("cam_moving", 0)),
            "UNKNOWN": int(lean_stats.get("cam_unknown", 0)),
        } if lean_stats else None,
        "cam_records": cam_records,
    }


def _first_div(p_ref: np.ndarray, p_cmp: np.ndarray, gt: np.ndarray, eval_pts: list[np.ndarray]) -> dict | None:
    n_f, K_obj = p_ref.shape[:2]
    for f in range(1, n_f):
        for m in range(K_obj):
            mm = _add_mm(eval_pts[m], p_ref[f, m], p_cmp[f, m])
            dg = _rot_deg(p_ref[f, m, :3, :3], p_cmp[f, m, :3, :3]) if (np.isfinite(p_ref[f, m]).all() and np.isfinite(p_cmp[f, m]).all()) else float("inf")
            if mm > 5.0 or dg > 5.0:
                return {
                    "fid": int(f), "obj_idx": int(m),
                    "diff_mm": round(mm, 2), "diff_deg": round(dg, 2),
                    "ref_gt_mm": round(_add_mm(eval_pts[m], p_ref[f, m], gt[f, m]), 2),
                    "cmp_gt_mm": round(_add_mm(eval_pts[m], p_cmp[f, m], gt[f, m]), 2),
                }
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1-root", type=Path, required=True)
    ap.add_argument("--v2-root", type=Path, required=True)
    ap.add_argument("--out-t1", type=Path, default=Path("results/vnext_v5/isaac_map_integrity_dryrun.json"))
    ap.add_argument("--out-t2", type=Path, default=Path("results/vnext_v5/isaac_b1b2_forensics.json"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    # --- TASK 1: Live Committed-Write Map-Integrity Dry-Run ---
    print("=== [TASK 1] Live Committed-Write Map-Integrity Dry-Run (S1, S2, B2) ===", flush=True)
    t1_seqs = [
        ("S1", args.v1_root / "S1"),
        ("S2", args.v1_root / "S2"),
        ("B2_static_cam_spin_occ", args.v2_root / "B2_static_cam_spin_occ"),
    ]
    t1_out = {"protocol": "Isaac Sim Live Committed-Write Map-Integrity Dry-Run (#206)", "commit": commit, "seed": args.seed, "scenes": {}}
    b2_v5_cached = None

    for sname, sdir in t1_seqs:
        sd = _load_isaac(sdir)
        sec = {}
        a0_vox = None
        a0_hash = None
        for mode in ("A0", "A1", "A8"):
            cfg = tv15.V15Config(ablation_mode=mode, sync_events=True, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False)
            r = _run_scene_mode(sd, cfg, xf, rm, sam, seed=args.seed, observe_cam=(sname == "B2_static_cam_spin_occ" and mode == "A8"))
            if sname == "B2_static_cam_spin_occ" and mode == "A8":
                b2_v5_cached = dict(r)
            r.pop("preds"); r.pop("cam_records")
            if mode == "A0":
                a0_vox = max(1, r["unique_2mm_voxels_total"])
                a0_hash = r["pose_hash"]
                r["cov_ratio_vs_A0"] = 1.0
                r["cov_ge_80pct"] = True
            else:
                ratio = r["unique_2mm_voxels_total"] / a0_vox
                r["cov_ratio_vs_A0"] = round(ratio, 4)
                r["cov_ge_80pct"] = bool(ratio >= 0.80)
            r["pose_eq_A0"] = (r["pose_hash"] == a0_hash)
            sec[mode] = r
            print(
                f"  [{sname:22s} {mode}] commits={r['commits']:3d} vetoes={r['vetoes']:3d} (rate={r['veto_rate']:.3f}) "
                f"| >5mm={r['commit_gt5mm_cnt']}/{r['commits']} ({r['commit_gt5mm_frac']:.3f}) wrong={r['wrong_obj_cnt']} "
                f"| abst={r['max_abstention_frames']}f | cov2mm={r['cov_ratio_vs_A0']:.3f} | eqA0={r['pose_eq_A0']} ovf={r['ovf_max']}",
                flush=True,
            )
        t1_out["scenes"][sname] = sec
    args.out_t1.parent.mkdir(parents=True, exist_ok=True)
    args.out_t1.write_text(json.dumps(t1_out, indent=2) + "\n")
    print(f"SAVED {args.out_t1}", flush=True)

    # --- TASK 2: Read-Only B1/B2 Forensics ---
    print("=== [TASK 2] Read-Only B1/B2 Forensics ===", flush=True)
    sd_b1 = _load_isaac(args.v2_root / "B1_moving_cam_k4")
    r_b1 = _run_scene_mode(sd_b1, tv15.V15Config(ablation_mode="A8", sync_events=True, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=False), xf, rm, sam, seed=args.seed, observe_cam=True)
    b1_recs = r_b1["cam_records"]
    b1_forensics = {
        "cam_counts": r_b1["cam_stats"],
        "n_prior_applied": int(r_b1["cam_stats"]["MOVING"]),
        "id_med_px_quantiles": _quantiles([x["id_med_px"] for x in b1_recs]),
        "cand_med_px_quantiles": _quantiles([x["cand_med_px"] for x in b1_recs]),
        "reproj_drop_quantiles": _quantiles([x["reproj_drop"] for x in b1_recs]),
        "reason_counts": dict(Counter(x["reason"] for x in b1_recs)),
        "stage_ms": r_b1["stage_ms"],
        "v5_xf_per_f": r_b1["v5_xf_per_f"],
        "ovf_max": r_b1["ovf_max"],
    }
    print("  [B1]", json.dumps(b1_forensics), flush=True)

    sd_b2 = _load_isaac(args.v2_root / "B2_static_cam_spin_occ")
    r_b2_v15 = _run_scene_mode(sd_b2, tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v5=False, v5_lean=False), xf, rm, sam, seed=args.seed, observe_cam=False)
    b2_recs = b2_v5_cached["cam_records"]
    div_b2 = _first_div(r_b2_v15["preds"], b2_v5_cached["preds"], sd_b2["gt_poses"], sd_b2["eval_pts"])
    b2_forensics = {
        "first_div_v15_vs_v5": div_b2,
        "v15_step_mean_ms": r_b2_v15["step_mean_ms"],
        "v5_step_mean_ms": b2_v5_cached["step_mean_ms"],
        "v5_cam_counts": b2_v5_cached["cam_stats"],
        "v5_false_moving": int(b2_v5_cached["cam_stats"]["MOVING"]),
        "id_med_px_quantiles": _quantiles([x["id_med_px"] for x in b2_recs]),
        "reproj_drop_quantiles": _quantiles([x["reproj_drop"] for x in b2_recs]),
        "reason_counts": dict(Counter(x["reason"] for x in b2_recs)),
        "v5_stage_ms": b2_v5_cached["stage_ms"],
        "v5_xf_per_f": b2_v5_cached["v5_xf_per_f"],
        "ovf_max": max(r_b2_v15["ovf_max"], b2_v5_cached["ovf_max"]),
    }
    print("  [B2]", json.dumps(b2_forensics), flush=True)

    t2_out = {"protocol": "B1/B2 Read-Only Forensics (#206)", "commit": commit, "seed": args.seed, "B1_moving_cam_k4": b1_forensics, "B2_static_cam_spin_occ": b2_forensics}
    args.out_t2.write_text(json.dumps(t2_out, indent=2) + "\n")
    print(f"SAVED {args.out_t2}", flush=True)


if __name__ == "__main__":
    main()
