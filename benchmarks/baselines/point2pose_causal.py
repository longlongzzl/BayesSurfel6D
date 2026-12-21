"""Causal Point2Pose wrapper & runner (P1 shared causal SAM2, P2 native online, P3 official driver)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[2])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def validate_causal_mode(mode: str, *, passed_gt_mask_after_t0: bool, injected_gt_pose_after_t0: bool) -> None:
    """Hard zero-GT-leakage guard: P1 and P2 strictly forbid post-t0 GT masks/poses."""
    if mode in ("P1", "P2"):
        if passed_gt_mask_after_t0:
            raise ValueError(f"Mode {mode} forbids per-frame GT mask after t=0!")
        if injected_gt_pose_after_t0:
            raise ValueError(f"Mode {mode} forbids GT pose injection after t=0!")
    elif mode != "P3":
        raise ValueError(f"Unknown mode {mode}; expected P1, P2, or P3")


def check_p2p_deps_readonly(deps_root: Path) -> dict:
    """Verify existing read-only Point2Pose installation without touching it."""
    p2p_dir = deps_root / "point-to-pose"
    env_dir = deps_root / "p2p-env"
    tap_ckpt = deps_root / "weights" / "causal_bootstapir_checkpoint.pt"
    sam2_large = deps_root / "weights" / "sam2.1_hiera_large.pt"
    out = {
        "deps_root_exists": deps_root.is_dir(),
        "point_to_pose_exists": p2p_dir.is_dir(),
        "p2p_env_exists": env_dir.is_dir(),
        "tap_ckpt_exists": tap_ckpt.is_file(),
        "sam2_large_ckpt_exists": sam2_large.is_file(),
    }
    if p2p_dir.is_dir():
        try:
            out["point_to_pose_sha"] = subprocess.check_output(
                ["git", "-C", str(p2p_dir), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception as exc:
            out["point_to_pose_sha"] = f"ERROR: {exc}"
    return out


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unavailable"


def _add_sys_paths(deps_root: Path) -> None:
    """Attach read-only Point2Pose dependencies (sam2real BEFORE third_party/sam2_pkg)."""
    os.environ.setdefault("TORCH_HOME", str(deps_root / "torch"))
    ordered = [
        deps_root / "sam2real",
        deps_root / "point-to-pose",
        deps_root / "tapnet",
        deps_root / "LightGlue",
        deps_root / "p2p-env",
        deps_root / "p2p-extras",
        _REPO_ROOT / "third_party" / "sam2_pkg",
    ]
    for p in reversed(ordered):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _load_eoat_sequence(seq_name: str, datasets_root: Path):
    from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
    seq = YCBInEOATSequence(
        str(datasets_root / "YCBInEOAT" / seq_name),
        str(datasets_root / "YCBMultiTrack" / "YCBMultiTrack-Models"),
    )
    return seq, [YCBINEOAT_OBJ_MAP[seq_name]]


def _load_ymt_sequence(seq_name: str, datasets_root: Path):
    from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
    seq = YCBMultiTrackSequence(
        str(datasets_root / "YCBMultiTrack" / "YCBMultiTrack-Real" / seq_name),
        str(datasets_root / "YCBMultiTrack" / "YCBMultiTrack-Models"),
    )
    return seq, list(seq.objects)


def _score_eoat(seq_name: str, poses_pred: np.ndarray, datasets_root: Path) -> dict:
    from benchmarks.eval_eoat_official_parity import load_official_model_points, vocap_official
    from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
    from scipy.spatial import cKDTree

    obj_name = YCBINEOAT_OBJ_MAP[seq_name]
    models_root = datasets_root / "YCBMultiTrack" / "YCBMultiTrack-Models"
    seq = YCBInEOATSequence(str(datasets_root / "YCBInEOAT" / seq_name), str(models_root))
    pts, pts_src = load_official_model_points(obj_name, models_root, datasets_root / "YCBInEOAT" / seq_name)

    n = min(len(poses_pred), seq.num_frames)
    # First-frame pose alignment: pred_aligned = pred @ (inv(pred[0]) @ gt[0])
    gt_poses = seq.gt_poses[:n]
    T_align = np.linalg.inv(poses_pred[0]) @ gt_poses[0]
    add_errs, adds_gt2pred = [], []
    eval_fids = []
    for i in range(n):
        g = gt_poses[i]
        if not np.isfinite(g).all():
            continue
        p = poses_pred[i] @ T_align
        eval_fids.append(i)
        if not np.isfinite(p).all() or np.linalg.det(p[:3, :3]) < 0.99:
            add_errs.append(np.inf)
            adds_gt2pred.append(np.inf)
            continue
        pp = pts @ p[:3, :3].T + p[:3, 3]
        gg = pts @ g[:3, :3].T + g[:3, 3]
        add_errs.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
        adds_gt2pred.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
    add_arr = np.asarray(add_errs, dtype=np.float64)
    adds_arr = np.asarray(adds_gt2pred, dtype=np.float64)
    return {
        "seq": seq_name,
        "obj": obj_name,
        "n_eval": int(len(eval_fids)),
        "pts_source": pts_src,
        "official_add_vocap": round(vocap_official(add_arr), 2),
        "official_adds_vocap_gt2pred": round(vocap_official(adds_arr), 2),
        "adds_lt_20mm_pct": round(float((adds_arr < 0.02).mean() * 100.0), 2),
        "missed": int(np.sum(~np.isfinite(add_arr))),
        "raw_add_errs_m_count": int(len(add_arr)),
        "_add_errs": add_arr,
        "_adds_errs": adds_arr,
    }


def _score_ymt(seq_name: str, poses_pred: np.ndarray, datasets_root: Path) -> dict:
    from benchmarks.matched_score import auc, errors_for
    from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
    import trimesh

    models_root = datasets_root / "YCBMultiTrack" / "YCBMultiTrack-Models"
    seq = YCBMultiTrackSequence(
        str(datasets_root / "YCBMultiTrack" / "YCBMultiTrack-Real" / seq_name), str(models_root)
    )
    n = min(len(poses_pred), seq.num_frames)
    per_obj = []
    for k_idx, obj in enumerate(seq.objects):
        mesh = trimesh.load(str(models_root / obj / "textured_simple.obj"), process=False, force="mesh")
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        ids = []
        gts = []
        for i in range(n):
            g = seq.get_gt_pose(i, obj)
            vis = True
            if hasattr(seq, "is_visible"):
                vis = bool(seq.is_visible(i, obj))
            if g is not None and np.isfinite(g).all() and (i == 0 or vis):
                ids.append(i)
                gts.append(g)
        if not ids or ids[0] != 0:
            continue
        errs = errors_for(verts, np.asarray(ids, dtype=np.int64), np.stack(gts), poses_pred[:n, k_idx])
        add_ex, add_ref = auc(errs[:, 0])
        adds_ex, adds_ref = auc(errs[:, 1])
        per_obj.append({
            "obj": obj,
            "n_eval": int(len(ids)),
            "add_exact_auc": round(add_ex, 2),
            "adds_exact_auc": round(adds_ex, 2),
            "add_vocap_ref": round(add_ref, 2),
            "adds_vocap_ref": round(adds_ref, 2),
            "adds_lt_20mm_pct": round(float((errs[:, 1] < 0.02).mean() * 100.0), 2),
            "missed": int(np.sum(~np.isfinite(errs[:, 0]))),
        })
    return {
        "seq": seq_name,
        "n_frames": int(n),
        "per_obj": per_obj,
        "mean_add_exact_auc": round(float(np.mean([o["add_exact_auc"] for o in per_obj])), 2) if per_obj else None,
        "mean_adds_exact_auc": round(float(np.mean([o["adds_exact_auc"] for o in per_obj])), 2) if per_obj else None,
        "mean_add_vocap_ref": round(float(np.mean([o["add_vocap_ref"] for o in per_obj])), 2) if per_obj else None,
        "mean_adds_vocap_ref": round(float(np.mean([o["adds_vocap_ref"] for o in per_obj])), 2) if per_obj else None,
    }


def run_sequence(
    *,
    dataset: str,
    seq_name: str,
    mode: str,
    deps_root: Path,
    datasets_root: Path,
    max_frames: int | None,
    tapir_batch: int,
    seed: int,
    sam_model=None,
    save_poses_dir: Path | None = None,
) -> dict:
    import torch
    from bayessurfel_v15.fast_sam2 import FastBatchedSAM2V15

    # Strict zero-GT-leakage enforcement
    validate_causal_mode(
        mode,
        passed_gt_mask_after_t0=(mode == "P3"),
        injected_gt_pose_after_t0=False,
    )

    os.environ["P2P_TAPIR_BATCH"] = str(tapir_batch)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if dataset == "eoat":
        seq, objects = _load_eoat_sequence(seq_name, datasets_root)
    else:
        seq, objects = _load_ymt_sequence(seq_name, datasets_root)

    n_frames = seq.num_frames if max_frames is None else min(seq.num_frames, max_frames)
    k_obj = len(objects)
    rgb0 = seq.get_rgb(0)
    H, W = rgb0.shape[:2]

    # Collect t=0 prompt mask ONLY for P1/P2
    def _mask_at(idx: int) -> np.ndarray:
        if dataset == "eoat":
            m = seq.get_mask(idx)
            if m is None:
                return np.zeros((1, H, W), dtype=np.uint8)
            return (m > 0).astype(np.uint8)[None, :, :]
        return np.stack([
            (seq.get_mask(idx, o) > 0).astype(np.uint8) if seq.get_mask(idx, o) is not None else np.zeros((H, W), dtype=np.uint8)
            for o in objects
        ])

    prompt0 = _mask_at(0)
    assert prompt0.shape == (k_obj, H, W), prompt0.shape

    sam_tracker = None
    if mode == "P1":
        sam_tracker = FastBatchedSAM2V15(k_obj, H, W, 512, model=sam_model, device="cuda")
        dep0 = seq.get_depth(0).astype(np.float32)
        dep0[(dep0 < 0.05) | (dep0 > 5.0)] = 0.0
        sam_tracker.init_objects_from_masks({m: prompt0[m].copy() for m in range(k_obj)}, rgb0, 0, dep0)

    from benchmarks.point2pose_runtime import PointToPose
    poses = np.full((n_frames, k_obj, 4, 4), np.nan, dtype=np.float64)
    p2p_times_ms = []
    sam_times_ms = []
    mask_empty_frames = 0
    error_msg = None

    with tempfile.TemporaryDirectory(prefix="wp6_p2p_") as work_dir:
        engine = PointToPose(k_obj, seq.K.astype(np.float32).copy(), deps_root, Path(work_dir))
        try:
            for i in range(n_frames):
                rgb = seq.get_rgb(i)
                dep = seq.get_depth(i).astype(np.float32)
                dep[(dep < 0.05) | (dep > 5.0) | (~np.isfinite(dep))] = 0.0

                t_sam0 = time.perf_counter()
                if i == 0:
                    masks = prompt0.copy()
                elif mode == "P1":
                    d_t = torch.as_tensor(dep, device="cuda", dtype=torch.float32)
                    a, active, _ = sam_tracker.track_batch_gpu(rgb, depth_t=d_t, frame_id=i, obj_ids=list(range(k_obj)))
                    masks = np.zeros((k_obj, H, W), dtype=np.uint8)
                    a_np = a.cpu().numpy()
                    for idx_a, oid in enumerate(active):
                        if 0 <= oid < k_obj:
                            masks[oid] = (a_np[idx_a] > 0).astype(np.uint8)
                elif mode == "P3":
                    masks = _mask_at(i)
                else:
                    raise RuntimeError("P2 native segmenter requires separate Sam2RealTimeSegmenter path")
                torch.cuda.synchronize()
                sam_times_ms.append((time.perf_counter() - t_sam0) * 1e3)
                if (masks.sum(axis=(1, 2)) == 0).any():
                    mask_empty_frames += 1

                t0 = time.perf_counter()
                res = engine.step(i, rgb, dep, masks)
                torch.cuda.synchronize()
                p2p_times_ms.append((time.perf_counter() - t0) * 1e3)
                poses[i] = np.asarray(res, dtype=np.float64).reshape(k_obj, 4, 4)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
        finally:
            engine.close()

    if save_poses_dir is not None:
        save_poses_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_poses_dir / f"{dataset}_{seq_name}_{mode}_b{tapir_batch}.npy", poses)

    rec: dict = {
        "dataset": dataset,
        "seq": seq_name,
        "mode": mode,
        "objects": objects,
        "n_frames": int(n_frames),
        "full_seq_frames": int(seq.num_frames),
        "truncated_smoke": bool(n_frames < seq.num_frames),
        "tapir_batch": int(tapir_batch),
        "mask_empty_frames": int(mask_empty_frames),
        "bad_pose_frames": int((~np.isfinite(poses).all(axis=(-2, -1))).any(axis=1).sum()),
        "sam_mean_ms": round(float(np.mean(sam_times_ms[1:])), 3) if len(sam_times_ms) > 1 else None,
        "p2p_mean_ms": round(float(np.mean(p2p_times_ms[1:])), 3) if len(p2p_times_ms) > 1 else None,
        "p2p_p95_ms": round(float(np.percentile(p2p_times_ms[1:], 95)), 3) if len(p2p_times_ms) > 1 else None,
        "error": error_msg,
    }
    if error_msg is None:
        if dataset == "eoat":
            sc = _score_eoat(seq_name, poses[:, 0], datasets_root)
            add_e = sc.pop("_add_errs")
            adds_e = sc.pop("_adds_errs")
            rec["score"] = sc
            rec["_add_errs"] = add_e
            rec["_adds_errs"] = adds_e
        else:
            rec["score"] = _score_ymt(seq_name, poses, datasets_root)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["P1", "P2", "P3"], default="P1")
    ap.add_argument("--deps-root", type=Path, required=True)
    ap.add_argument("--datasets-root", type=Path, default=_REPO_ROOT / "datasets")
    ap.add_argument("--dataset", choices=["eoat", "ymt"], default="eoat")
    ap.add_argument("--sequences", nargs="+", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--tapir-batch", type=int, choices=[64, 1024], default=1024)
    ap.add_argument("--seed", type=int, default=7119)
    ap.add_argument("--save-poses-dir", type=Path, default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    deps = check_p2p_deps_readonly(args.deps_root)
    report: dict = {
        "mode": args.mode,
        "dataset": args.dataset,
        "tapir_batch": args.tapir_batch,
        "seed": args.seed,
        "zero_gt_leakage_enforced": args.mode in ("P1", "P2"),
        "deps_check": deps,
        "gpu_before": _nvidia_smi(),
    }

    if args.check_only:
        report["status"] = "ready" if all(v for k, v in deps.items() if k in ("deps_root_exists", "point_to_pose_exists", "p2p_env_exists", "tap_ckpt_exists")) else "missing_deps"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    if args.mode == "P2" and not deps["sam2_large_ckpt_exists"]:
        report["status"] = "blocked_missing_sam2_large_ckpt"
        report["note"] = (
            "Upstream Point2Pose eccv_final.yaml Sam2RealTimeSegmenter defaults to "
            "sam2.1_hiera_large.pt, which is absent on disk (only sam2.1_hiera_tiny.pt is present). "
            "P2 native segmenter is not silently downgraded to tiny; P1 uses shared causal SAM2.1-tiny."
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    _add_sys_paths(args.deps_root)
    from benchmarks.point2pose_runtime import fingerprints
    report["fingerprints"] = fingerprints(args.deps_root)

    if args.sequences:
        seqs = args.sequences
    elif args.dataset == "eoat":
        from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP
        seqs = sorted(YCBINEOAT_OBJ_MAP.keys())
    else:
        ymt_real = args.datasets_root / "YCBMultiTrack" / "YCBMultiTrack-Real"
        seqs = sorted(p.name for p in ymt_real.iterdir() if p.is_dir())

    sam_model = None
    if args.mode == "P1":
        from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
        sam_model = get_shared_fast_sam2(image_size=512, device="cuda")

    results = []
    all_add, all_adds = [], []
    for s in seqs:
        print(f"[P2P {args.mode} {args.dataset}] {s} (max_frames={args.max_frames}, b={args.tapir_batch})", flush=True)
        r = run_sequence(
            dataset=args.dataset,
            seq_name=s,
            mode=args.mode,
            deps_root=args.deps_root,
            datasets_root=args.datasets_root,
            max_frames=args.max_frames,
            tapir_batch=args.tapir_batch,
            seed=args.seed,
            sam_model=sam_model,
            save_poses_dir=args.save_poses_dir,
        )
        if "_add_errs" in r:
            all_add.append(r.pop("_add_errs"))
            all_adds.append(r.pop("_adds_errs"))
        results.append(r)
        print(f"  -> done err={r['error']} p2p_mean={r['p2p_mean_ms']}ms score={r.get('score')}", flush=True)

    if args.dataset == "eoat" and all_add:
        from benchmarks.eval_eoat_official_parity import vocap_official
        pooled_add = np.concatenate(all_add)
        pooled_adds = np.concatenate(all_adds)
        report["pooled_official_add_vocap"] = round(vocap_official(pooled_add), 2)
        report["pooled_official_adds_vocap_gt2pred"] = round(vocap_official(pooled_adds), 2)
        report["total_eval_frames"] = int(len(pooled_add))
        report["unweighted_seq_mean_add"] = round(float(np.mean([r["score"]["official_add_vocap"] for r in results if "score" in r])), 2)
        report["unweighted_seq_mean_adds"] = round(float(np.mean([r["score"]["official_adds_vocap_gt2pred"] for r in results if "score" in r])), 2)
    elif args.dataset == "ymt":
        valid = [r["score"] for r in results if "score" in r and r["score"]["mean_adds_exact_auc"] is not None]
        if valid:
            report["unweighted_seq_mean_add_exact"] = round(float(np.mean([v["mean_add_exact_auc"] for v in valid])), 2)
            report["unweighted_seq_mean_adds_exact"] = round(float(np.mean([v["mean_adds_exact_auc"] for v in valid])), 2)
            report["unweighted_seq_mean_add_vocap_ref"] = round(float(np.mean([v["mean_add_vocap_ref"] for v in valid])), 2)
            report["unweighted_seq_mean_adds_vocap_ref"] = round(float(np.mean([v["mean_adds_vocap_ref"] for v in valid])), 2)

    report["gpu_after"] = _nvidia_smi()
    report["sequences"] = results
    report["status"] = "ok" if all(r["error"] is None for r in results) else "partial_error"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out} status={report['status']}", flush=True)


if __name__ == "__main__":
    main()
