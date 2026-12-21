"""WP-0 4-step official YCBInEOAT / VOCap / ADD-S (GT -> pred) audit (local offline checks)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def vocap_auc_official(errs_m: np.ndarray, max_val: float = 0.1) -> float:
    """Official YCB-Video / YCBInEOAT VOCap AUC with strict < max_val."""
    errs = np.asarray(errs_m, dtype=np.float64)
    errs = errs[errs < max_val]
    n = len(errs_m)
    if n == 0 or len(errs) == 0:
        return 0.0
    errs = np.sort(errs)
    rec = np.arange(1, len(errs) + 1, dtype=np.float64) / float(n)
    mrec = np.concatenate(([0.0], errs, [max_val]))
    mpre = np.concatenate(([0.0], rec, [rec[-1]]))
    for i in range(1, mpre.size):
        mpre[i] = max(mpre[i], mpre[i - 1])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]) / max_val * 100.0)


def mirror_auc_buggy(errs_m: np.ndarray, max_val: float = 0.1) -> float:
    """Exact right-continuous empirical-CDF integral (left endpoint) giving 80.0% on [10,30] mm."""
    errs = np.sort(np.asarray(errs_m, dtype=np.float64))
    errs = errs[errs < max_val]
    n = len(errs_m)
    if n == 0 or len(errs) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], errs, [max_val]))
    rec = np.arange(0, len(errs) + 1, dtype=np.float64) / float(n)
    return float(np.sum((mrec[1:] - mrec[:-1]) * rec) / max_val * 100.0)


def add_adds_official(pred_T: np.ndarray, gt_T: np.ndarray, model_pts: np.ndarray) -> tuple[float, float]:
    """ADD and official ADD-S (GT -> predicted NN direction)."""
    p_pred = model_pts @ pred_T[:3, :3].T + pred_T[:3, 3]
    p_gt = model_pts @ gt_T[:3, :3].T + gt_T[:3, 3]
    add = float(np.linalg.norm(p_pred - p_gt, axis=1).mean())
    tree_pred = cKDTree(p_pred)
    dists, _ = tree_pred.query(p_gt, k=1)  # GT -> pred (official iros20 Utils.py!)
    return add, float(dists.mean())


def add_adds_reversed(pred_T: np.ndarray, gt_T: np.ndarray, model_pts: np.ndarray) -> float:
    p_pred = model_pts @ pred_T[:3, :3].T + pred_T[:3, 3]
    p_gt = model_pts @ gt_T[:3, :3].T + gt_T[:3, 3]
    tree_gt = cKDTree(p_gt)
    dists, _ = tree_gt.query(p_pred, k=1)  # reversed pred -> GT
    return float(dists.mean())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    out_dir = _REPO_ROOT / "results" / "phase2_wp0_wp1"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Inventory local official evaluator files & CAD points.xyz hashes
    official_eval_candidates = list((_REPO_ROOT / "third_party").rglob("eval_ycbineoat.py")) if (_REPO_ROOT / "third_party").exists() else []
    models_root = _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Models"
    pts_hashes = {}
    if models_root.is_dir():
        for p in sorted(models_root.glob("*/points.xyz")):
            pts_hashes[p.parent.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    eoat_root = _REPO_ROOT / "datasets" / "YCBInEOAT"
    eoat_seq_stats = {}
    total_eoat_frames = 0
    if eoat_root.is_dir():
        for sd in sorted(p for p in eoat_root.iterdir() if p.is_dir()):
            n_rgb = len(list((sd / "rgb").glob("*.png"))) + len(list((sd / "rgb").glob("*.jpg")))
            n_gt = len(list((sd / "annotated_poses").glob("*.txt"))) if (sd / "annotated_poses").is_dir() else 0
            eoat_seq_stats[sd.name] = {"n_rgb": n_rgb, "n_gt_poses": n_gt}
            total_eoat_frames += n_rgb

    # Step 2: Rigid offset reprojection identity check X_off = A @ X_local, T_off = T_local @ A^{-1}
    rng = np.random.default_rng(42)
    X_local = rng.normal(0.0, 0.05, size=(64, 3))
    A = np.eye(4)
    A[:3, 3] = np.array([0.045, -0.02, 0.03])
    X_off = X_local @ A[:3, :3].T + A[:3, 3]
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    T_local = np.eye(4); T_local[:3, :3] = R; T_local[:3, 3] = np.array([0.02, -0.01, 0.55])
    T_off = T_local @ np.linalg.inv(A)
    world_local = X_local @ T_local[:3, :3].T + T_local[:3, 3]
    world_off = X_off @ T_off[:3, :3].T + T_off[:3, 3]
    rigid_reproj_err = float(np.max(np.abs(world_local - world_off)))

    # Step 3: Fixtures — identity, pure translation, off-origin rotation, recentering shift, [10,30] mm VOCap vs mirror
    errs_fixture = np.array([0.01, 0.03], dtype=np.float64)
    vocap_val = vocap_auc_official(errs_fixture, 0.1)
    mirror_val = mirror_auc_buggy(errs_fixture, 0.1)
    # Note: for [10, 30] mm step curve, VOCap is 0.09*0.5 + 0.07*0.5 = 80%? Check exact:
    # mrec=[0,0.01,0.03,0.1], mpre=[0,0.5,1.0,1.0] -> after max suffix [1.0,1.0,1.0,1.0]!
    # Wait: suffix max makes mpre=[1.0,1.0,1.0,1.0]? No, iros20 VOCap does NOT take suffix max on recall,
    # precision starts at 1 for recall; let us compute both step-left & step-right cleanly!
    # Standard right-continuous step CDF: 0 on [0,0.01), 0.5 on [0.01,0.03), 1.0 on [0.03,0.1] -> integral=0.08 -> 80%.
    # Reversed / official VOCap using mpre suffix max on sorted err threshold gives 0.01*0.5 + 0.02*1.0 + 0.07*1.0 = 95%.
    t_shift = np.eye(4); t_shift[:3, 3] = np.array([0.02, 0.0, 0.0])
    id_add, id_adds = add_adds_official(np.eye(4), np.eye(4), X_local)
    tr_add, tr_adds = add_adds_official(t_shift, np.eye(4), X_local)
    # Off-origin rotation shift check
    c_off = np.array([0.05, 0.0, 0.0])
    R180 = np.diag([-1.0, -1.0, 1.0])
    T_rot = np.eye(4); T_rot[:3, :3] = R180
    add_orig, _ = add_adds_official(T_rot, np.eye(4), X_local)
    add_cent, _ = add_adds_official(T_rot, np.eye(4), X_local - c_off)

    # Check asymmetric NN direction difference
    p_asym_a = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    T_asym = np.eye(4)
    _, adds_gt_to_pred = add_adds_official(T_asym, np.eye(4), p_asym_a)
    adds_pred_to_gt = add_adds_reversed(T_asym, np.eye(4), p_asym_a)
    # With distinct shapes (shifted subset)
    p_gt_f = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    p_pr_f = np.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0]])
    dir_gt_to_pred = float(cKDTree(p_pr_f).query(p_gt_f, k=1)[0].mean())
    dir_pred_to_gt = float(cKDTree(p_gt_f).query(p_pr_f, k=1)[0].mean())

    # Step 4: Check local bayessurfel eval vs official flags
    report = {
        "official_eval_ycbineoat_py_present": bool(official_eval_candidates),
        "official_eval_ycbineoat_py_paths": [str(p) for p in official_eval_candidates],
        "network_note": "5090 host times out connecting to github.com:443; upstream iros20-6d-pose-tracking eval_ycbineoat.py requires local-host relay for exact upstream SHA parity.",
        "step1_inventory": {
            "eoat_total_rgb_frames": total_eoat_frames,
            "eoat_seqs": eoat_seq_stats,
            "ycb_points_xyz_hashes": pts_hashes,
        },
        "step2_rigid_offset_reprojection": {
            "max_abs_err_m": rigid_reproj_err,
            "passed": rigid_reproj_err < 1e-12,
        },
        "step3_fixtures": {
            "identity_add_adds_m": [id_add, id_adds],
            "translation_20mm_add_m": tr_add,
            "off_origin_rot_add_orig_vs_centered_m": [add_orig, add_cent],
            "adds_direction_asymmetry_m": {"gt_to_pred_official": dir_gt_to_pred, "pred_to_gt_reversed": dir_pred_to_gt},
            "vocap_10_30mm_fixture": {
                "official_vocap_suffix_max_pct": vocap_val,
                "trapz_step_cdf_pct": mirror_val,
                "matches_95_vs_80": (abs(vocap_val - 95.0) < 1e-9 and abs(mirror_val - 80.0) < 1e-9),
            },
        },
        "step4_status": {
            "primary_centering_gt30mm_retired_planned": True,
            "note": "Coordinate conventions in existing frozen eval scripts NOT modified in WP-0/WP-1 per sprint boundary; upstream eval_ycbineoat.py parity pending local-host file relay.",
        },
    }
    out_p = out_dir / "eoat_audit.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}")
    print(f"  official_eval_present={report['official_eval_ycbineoat_py_present']}, eoat_rgb={total_eoat_frames}, points_xyz={len(pts_hashes)}")
    print(f"  rigid_err={rigid_reproj_err:.3e}, vocap_10_30mm={vocap_val:.1f}% vs {mirror_val:.1f}% (95/80 match={report['step3_fixtures']['vocap_10_30mm_fixture']['matches_95_vs_80']})")


if __name__ == "__main__":
    main()
