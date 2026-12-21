"""Official wenbowen123/iros20-6d-pose-tracking YCBInEOAT evaluator parity harness (WP-6).

Implements exact official formulas:
  1. Uncentered raw points.xyz (no >30 mm bbox centering; no 2048-pt subsampling).
  2. Official ADD-S nearest-neighbor direction: GT -> pred (cKDTree(pred).query(gt)).
  3. Official VOCap AUC: strict < 0.1 m filter, right-endpoint step sum, empty guard -> 0.0.
  4. Pooled per-class & overall AUC (plus unweighted per-sequence mean reported alongside).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch, compute_bop_auc


def vocap_official(errs_m: np.ndarray, max_val: float = 0.1) -> float:
    """Exact iros20-6d-pose-tracking eval_ycb.py VOCap() scaled to [0, 100] (guards empty -> 0.0)."""
    rec = np.sort(np.asarray(errs_m, dtype=np.float64))
    n = len(rec)
    if n == 0:
        return 0.0
    idx = np.where(rec < max_val)[0]
    if idx.size == 0:
        return 0.0
    rec = rec[idx]
    prec = np.arange(1, len(rec) + 1, dtype=np.float64) / float(n)
    mrec = np.concatenate(([0.0], rec, [max_val]))
    mpre = np.concatenate(([0.0], prec, [prec[-1]]))
    for i in range(1, mpre.size):
        mpre[i] = max(mpre[i], mpre[i - 1])
    i = np.where(mrec[1:] != mrec[:-1])[0] + 1
    ap = np.sum((mrec[i] - mrec[i - 1]) * mpre[i]) / max_val
    return float(ap * 100.0)


def add_official(pred_T: np.ndarray, gt_T: np.ndarray, model_pts: np.ndarray) -> float:
    pp = model_pts @ pred_T[:3, :3].T + pred_T[:3, 3]
    pg = model_pts @ gt_T[:3, :3].T + gt_T[:3, 3]
    return float(np.linalg.norm(pp - pg, axis=1).mean())


def adds_official_gt_to_pred(pred_T: np.ndarray, gt_T: np.ndarray, model_pts: np.ndarray) -> float:
    """Official Utils.py:95-96 adi() direction: GT -> predicted."""
    pp = model_pts @ pred_T[:3, :3].T + pred_T[:3, 3]
    pg = model_pts @ gt_T[:3, :3].T + gt_T[:3, 3]
    dists, _ = cKDTree(pp).query(pg, k=1)
    return float(dists.mean())


def load_official_model_points(obj_name: str, models_dir: Path, eoat_seq_dir: Path | None = None, extra_models_dir: Path | None = None) -> tuple[np.ndarray, str]:
    """Load FULL uncentered points.xyz if present; explicitly record mesh-sample fallback if absent."""
    pts_path = models_dir / obj_name / "points.xyz"
    if not pts_path.is_file() and extra_models_dir is not None:
        alt = extra_models_dir / obj_name / "points.xyz"
        if alt.is_file():
            pts_path = alt
    if pts_path.is_file():
        pts = np.loadtxt(str(pts_path), dtype=np.float64).reshape(-1, 3)
        return pts, f"points.xyz ({len(pts)} pts, sha256={hashlib.sha256(pts_path.read_bytes()).hexdigest()[:12]})"
    # Fallback strictly documented (e.g. missing 003_cracker_box/points.xyz)
    cands = []
    if eoat_seq_dir is not None:
        cands.append(eoat_seq_dir / "mesh" / "textured_simple.obj")
    cands.extend([models_dir / obj_name / "textured_simple.obj", models_dir / obj_name / "textured.obj"])
    mp = next(p for p in cands if p.is_file())
    mesh = trimesh.load(str(mp), force="mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, 2621, seed=42)
    return np.asarray(pts, dtype=np.float64), f"FALLBACK_MESH_SAMPLE:{mp.name} ({len(pts)} pts; points.xyz missing)"


def run_fixtures() -> dict:
    # 1. VOCap [0.01, 0.03] -> 95.0% official vs 80.0% CDF
    e = np.array([0.01, 0.03])
    v_off = vocap_official(e, 0.1)
    v_cdf = float(compute_bop_auc(e))
    # 2. Empty strict <0.1 -> 0.0 (no IndexError)
    v_empty = vocap_official(np.array([0.2, 0.3]), 0.1)
    # 3. GT->pred vs pred->GT asymmetry
    p_gt = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    p_pr = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]])
    d_g2p = float(cKDTree(p_pr).query(p_gt, k=1)[0].mean())
    d_p2g = float(cKDTree(p_gt).query(p_pr, k=1)[0].mean())
    ok = (
        abs(v_off - 95.0) < 1e-9
        and abs(v_cdf - 80.0) < 1e-9
        and v_empty == 0.0
        and abs(d_g2p - 0.0495) < 1e-9
        and abs(d_p2g - 0.0005) < 1e-9
    )
    return {
        "vocap_10_30mm_official_pct": v_off,
        "vocap_10_30mm_cdf_pct": v_cdf,
        "vocap_all_ge_100mm_pct": v_empty,
        "adds_gt_to_pred_m": d_g2p,
        "adds_pred_to_gt_m": d_p2g,
        "all_fixtures_passed": ok,
    }


def evaluate_pose_dir(pose_dir: Path, eoat_root: Path, models_dir: Path, extra_models_dir: Path | None = None) -> dict:
    seqs = sorted(p.name for p in eoat_root.iterdir() if p.is_dir())
    all_add_off, all_adds_off = [], []
    all_add_cdf, all_adds_cdf = [], []
    per_class_add: dict[str, list[float]] = {}
    per_class_adds: dict[str, list[float]] = {}
    per_seq = []
    missing_pts_xyz = []

    for sn in seqs:
        np_path = pose_dir / f"eoat_{sn}.npy"
        if not np_path.is_file():
            continue
        seq = YCBInEOATSequence(str(eoat_root / sn), str(models_dir))
        preds = np.load(str(np_path))
        obj_name = YCBINEOAT_OBJ_MAP.get(sn, seq.obj_name)
        pts_full, src_note = load_official_model_points(obj_name, models_dir, eoat_root / sn, extra_models_dir=extra_models_dir)
        if src_note.startswith("FALLBACK") and obj_name not in missing_pts_xyz:
            missing_pts_xyz.append(obj_name)

        e_add_off, e_adds_off = [], []
        pv, gv = [], []
        for i in range(seq.num_frames):
            gt = seq.gt_poses[i]
            if gt is None or i >= len(preds) or not np.all(np.isfinite(preds[i])):
                continue
            pv.append(preds[i])
            gv.append(gt)
            e_add_off.append(add_official(preds[i], gt, pts_full))
            e_adds_off.append(adds_official_gt_to_pred(preds[i], gt, pts_full))

        e_add_off_a = np.asarray(e_add_off, dtype=np.float64)
        e_adds_off_a = np.asarray(e_adds_off, dtype=np.float64)
        all_add_off.extend(e_add_off)
        all_adds_off.extend(e_adds_off)
        per_class_add.setdefault(obj_name, []).extend(e_add_off)
        per_class_adds.setdefault(obj_name, []).extend(e_adds_off)

        # Side-by-side legacy CDF / 2048-pt / raw uncentered
        add_leg, adds_leg, _, _ = compute_add_adds_batch(pv, gv, seq.model_pts, device="cpu")
        all_add_cdf.extend(np.asarray(add_leg, dtype=np.float64).tolist())
        all_adds_cdf.extend(np.asarray(adds_leg, dtype=np.float64).tolist())

        per_seq.append({
            "seq": sn,
            "obj": obj_name,
            "n_eval": len(pv),
            "pts_source": src_note,
            "official_add_vocap": round(vocap_official(e_add_off_a), 2),
            "official_adds_vocap_gt2pred": round(vocap_official(e_adds_off_a), 2),
            "legacy_cdf_raw_add": round(float(compute_bop_auc(add_leg)), 2),
            "legacy_cdf_raw_adds_pred2gt": round(float(compute_bop_auc(adds_leg)), 2),
        })

    if not per_seq:
        return {"evaluated_seqs": 0}
    return {
        "evaluated_seqs": len(per_seq),
        "total_eval_frames": len(all_add_off),
        "missing_points_xyz_objects": missing_pts_xyz,
        "pooled_official_add_vocap": round(vocap_official(np.asarray(all_add_off)), 2),
        "pooled_official_adds_vocap_gt2pred": round(vocap_official(np.asarray(all_adds_off)), 2),
        "unweighted_seq_mean_official_add": round(float(np.mean([r["official_add_vocap"] for r in per_seq])), 2),
        "unweighted_seq_mean_official_adds": round(float(np.mean([r["official_adds_vocap_gt2pred"] for r in per_seq])), 2),
        "pooled_legacy_cdf_raw_add": round(float(compute_bop_auc(np.asarray(all_add_cdf))), 2),
        "pooled_legacy_cdf_raw_adds_pred2gt": round(float(compute_bop_auc(np.asarray(all_adds_cdf))), 2),
        "per_class_official": {
            k: {
                "add_vocap": round(vocap_official(np.asarray(per_class_add[k])), 2),
                "adds_vocap_gt2pred": round(vocap_official(np.asarray(per_class_adds[k])), 2),
            }
            for k in sorted(per_class_add)
        },
        "per_seq": per_seq,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose-dir", type=Path, default=None, help="Optional dir of eoat_*.npy trajectories")
    ap.add_argument("--extra-models-dir", type=Path, default=None)
    ap.add_argument("--result-key", type=str, default="eval_summary")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    fx = run_fixtures()
    assert fx["all_fixtures_passed"], f"Fixture failed: {fx}"
    report = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip(),
        "fixtures": fx,
        "protocol_notes": {
            "centering": "uncentered raw points.xyz (0 >30 mm bbox centering)",
            "adds_nn_direction": "GT -> pred (matches iros20 Utils.py:95-96)",
            "auc": "VOCap strict < 0.1 m right-endpoint step sum",
            "subsampling": "none (full points.xyz)",
        },
    }
    if args.pose_dir is not None and args.pose_dir.is_dir():
        report[args.result_key] = evaluate_pose_dir(
            args.pose_dir,
            _REPO_ROOT / "datasets" / "YCBInEOAT",
            _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Models",
            extra_models_dir=args.extra_models_dir,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
