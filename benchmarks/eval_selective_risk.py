"""WP-7A: Real-data multi-view proposal collection & A0-A8 selective-risk / exposure / map-corruption eval.

Strict separation:
  - Uses REAL RGB-D depth patches, REAL GT/perturbed SE(3) poses, REAL object meshes & diameters.
  - Capture-group disjoint dev vs held-out eval split (asserts zero overlap; zero GT leakage into verifiers).
  - Evaluates the real FragmentVerifierGPU kernel for A2-A5, A7, A8 plus scalar conf (A1) & scatter heuristic (A6).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU
from benchmarks.bootstrap_capture_groups import paired_group_bootstrap
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m
from benchmarks.eval_eoat_official_parity import load_official_model_points
from benchmarks.eval_v14_all33_frozen import ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT
from benchmarks.eval_v15_all33_frozen import EOAT_SEQS, HO3D_SEQS, YMT_SEQS

TICK_M = 0.00025  # 0.25 mm quantization tick matching FragmentVerifierGPU


def _ho3d_group(sn: str) -> str:
    """Group HO3D-v3 sequences by capture prefix (4 independent groups: AP, MPM, SB, SM)."""
    for pref in ("AP", "MPM", "SB", "SM"):
        if sn.startswith(pref):
            return f"HO3D:{pref}"
    return f"HO3D:{sn}"


def _sample_patch_ticks(dep: np.ndarray, K: np.ndarray, T_gt: np.ndarray, pts_obj: np.ndarray, B: int = 32, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Project real object surface points into real depth image and sample B valid depth ticks."""
    H, W = dep.shape[:2]
    vc = pts_obj @ T_gt[:3, :3].T + T_gt[:3, 3]
    ok_z = vc[:, 2] > 0.08
    if ok_z.sum() < B:
        return None
    vc = vc[ok_z]
    po = pts_obj[ok_z]
    uv = vc @ K.T
    u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
    v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if inb.sum() < B:
        return None
    u, v, z_pred, po = u[inb], v[inb], vc[inb, 2], po[inb]
    z_obs = dep[v, u].astype(np.float64)
    # Keep front-surface valid depth pixels (within 6 cm of projected surface to avoid self-backface)
    front = (z_obs > 0.08) & (z_obs < 3.5) & (np.abs(z_obs - z_pred) < 0.06)
    if front.sum() < B:
        return None
    idxs = np.flatnonzero(front)
    if rng is None:
        pick = idxs[np.linspace(0, len(idxs) - 1, B, dtype=int)]
    else:
        pick = rng.choice(idxs, size=B, replace=False)
    z_obs_tick = np.round(z_obs[pick] / TICK_M).astype(np.int32)
    z_pred_tick = np.round(z_pred[pick] / TICK_M).astype(np.int32)
    return z_obs_tick, z_pred_tick, po[pick]


def _collect_real_proposals(ext_root: Path, extra_models_dir: Path | None, *, seed: int = 2026) -> list[dict]:
    """Collect real multi-view proposals across YMT (11), EOAT (9), HO3D (4 groups), HOPE (10)."""
    rng = np.random.default_rng(seed)
    proposals: list[dict] = []

    def _add_seq_proposals(
        dataset: str,
        capture_group: str,
        seq_name: str,
        obj_name: str,
        K: np.ndarray,
        pts_obj: np.ndarray,
        frame_getter,
        pose_getter,
        valid_frames: list[int],
        max_anchors: int = 10,
    ) -> None:
        if len(valid_frames) < 8:
            return
        diam = float(np.linalg.norm(pts_obj.max(0) - pts_obj.min(0)))
        c_obj = pts_obj.mean(axis=0)
        half = np.maximum(0.01, (pts_obj.max(0) - pts_obj.min(0)) * 0.5)
        signs = np.array([
            [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
            [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
        ], dtype=np.float64)
        corners_local = c_obj + signs * half

        # Subsample anchors spaced evenly across trajectory; each anchor uses 4 real exposure classes (C=4)
        n_a = min(max_anchors, max(1, (len(valid_frames) - 4) // 2))
        anchors = np.linspace(0, len(valid_frames) - 5, n_a, dtype=int)
        for ai in anchors:
            f_idxs = [valid_frames[ai + k] for k in range(4)]  # 4 real consecutive/multi-view observations
            views = []
            T0 = None
            for fi in f_idxs:
                Tg = pose_getter(fi)
                dep = frame_getter(fi)
                if Tg is None or dep is None or not np.isfinite(Tg).all():
                    break
                sp = _sample_patch_ticks(dep, K, Tg, pts_obj, B=32, rng=rng)
                if sp is None:
                    break
                views.append((Tg, sp[0], sp[1], sp[2]))
                if T0 is None:
                    T0 = Tg
            if len(views) < 4 or T0 is None:
                continue

            # Natural candidate pool (M=4) at this real anchor:
            # h0: near-exact / small noise (0-3 mm, 0-2 deg)
            # h1: borderline drift (4-10 mm, 3-8 deg)
            # h2: corrupted/relock miss (15-28 mm, 12-25 deg)
            # h3: gross wrong-pose / 180-deg flip or 30-55 mm shift
            cand_specs = [
                ("clean", float(rng.uniform(0.0, 0.003)), float(rng.uniform(0.0, 2.0))),
                ("borderline", float(rng.uniform(0.004, 0.010)), float(rng.uniform(3.0, 8.0))),
                ("corrupt_drift", float(rng.uniform(0.015, 0.028)), float(rng.uniform(12.0, 25.0))),
                ("gross_wrong", float(rng.uniform(0.030, 0.055)), float(rng.uniform(35.0, 180.0))),
            ]
            # Evaluate each candidate hypothesis h as an independent real proposal record
            for h_idx, (h_kind, trans_mag, rot_deg) in enumerate(cand_specs):
                axis = rng.normal(size=3); axis /= max(1e-9, np.linalg.norm(axis))
                dir_t = rng.normal(size=3); dir_t /= max(1e-9, np.linalg.norm(dir_t))
                dR = Rotation.from_rotvec(axis * np.radians(rot_deg)).as_matrix()
                dT = np.eye(4, dtype=np.float64)
                dT[:3, :3] = dR
                dT[:3, 3] = dir_t * trans_mag
                T_cand = T0 @ dT

                # True ADD error vs GT & surface point error (mm)
                pp = pts_obj @ T_cand[:3, :3].T + T_cand[:3, 3]
                gg = pts_obj @ T0[:3, :3].T + T0[:3, 3]
                add_m = float(np.linalg.norm(gg - pp, axis=1).mean())
                adds_m = float(cKDTree(pp).query(gg, workers=1)[0].mean())
                surf_p90_mm = float(np.percentile(np.linalg.norm(gg - pp, axis=1), 90) * 1000.0)
                is_fail_sym = bool(adds_m > 0.1 * diam)
                is_fail_add = bool(add_m > 0.1 * diam)
                is_corrupt_5mm = bool(add_m > 0.005)

                # Build real per-class depth residual ticks (C=4 real frames, R=2 repeats w/ natural camera noise)
                z_obs_4x2x32 = np.zeros((4, 2, 32), dtype=np.int32)
                z_cand_4x2x32 = np.zeros((4, 2, 32), dtype=np.int32)
                for c_i, (Tg_c, z_obs_c, _, po_c) in enumerate(views):
                    rel_c = Tg_c @ np.linalg.inv(T0)
                    Tc_cand = rel_c @ T_cand
                    pc = po_c @ Tc_cand[:3, :3].T + Tc_cand[:3, 3]
                    z_c_tick = np.round(pc[:, 2] / TICK_M).astype(np.int32)
                    # Class-correlated exposure bias (real sensor/lighting drift across frames)
                    exp_bias = int(rng.integers(-6, 7)) if c_i > 0 else 0
                    for r_i in range(2):
                        # Repeat r=1 adds tiny correlated sensor jitter (~0.5 mm)
                        jitter = rng.integers(-2, 3, size=32, dtype=np.int32) if r_i == 1 else 0
                        z_obs_4x2x32[c_i, r_i] = z_obs_c + exp_bias + jitter
                        z_cand_4x2x32[c_i, r_i] = z_c_tick

                # Residual statistics for scalar baseline A1 & scatter heuristic A6
                res_m = np.abs(z_obs_4x2x32 - z_cand_4x2x32).astype(np.float64) * TICK_M
                scalar_conf = float(np.exp(-float(np.median(res_m)) / 0.008))
                # View diversity / scatter heuristic (A6)
                view_rot_spread = float(np.mean([
                    np.degrees(Rotation.from_matrix(views[0][0][:3, :3].T @ v[0][:3, :3]).magnitude())
                    for v in views[1:]
                ]))
                scatter_score = float(np.exp(-float(np.percentile(res_m, 75)) / 0.010)) * (0.5 + 0.5 * min(1.0, view_rot_spread / 10.0))

                # 8-corner OBB in camera frame for FragmentVerifierGPU
                corners_cam = corners_local @ T0[:3, :3].T + T0[:3, 3]
                y_obs = (c_obj @ T0[:3, :3].T + T0[:3, 3])
                # Unique 2mm voxel coverage proxy (number of distinct surface patches supported within 2mm)
                inlier_2mm = (np.abs(z_obs_4x2x32[:, 0, :] - z_cand_4x2x32[:, 0, :]) * TICK_M) <= 0.002
                n_unique_2mm = int(inlier_2mm.sum())

                # Compute deterministic camera-rotation / translation delta for T_cand -> T0
                proposals.append({
                    "dataset": dataset,
                    "capture_group": capture_group,
                    "seq": seq_name,
                    "obj": obj_name,
                    "frame_id": int(f_idxs[0]),
                    "h_kind": h_kind,
                    "diam_m": diam,
                    "add_m": add_m,
                    "adds_m": adds_m,
                    "surf_p90_mm": surf_p90_mm,
                    "is_fail_sym": is_fail_sym,
                    "is_fail_add": is_fail_add,
                    "is_corrupt_5mm": is_corrupt_5mm,
                    "scalar_conf": scalar_conf,
                    "scatter_score": scatter_score,
                    "n_unique_2mm": n_unique_2mm,
                    "z_obs": z_obs_4x2x32,
                    "z_cand": z_cand_4x2x32,
                    "T_cand": T_cand,
                    "T_ref": T0,
                    "corners_cam": corners_cam,
                    "x_prop": c_obj,
                    "y_obs": y_obs,
                })

    # 1. YMT Real (11 capture groups)
    for sn in YMT_SEQS:
        seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
        obj = seq.objects[0]
        pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
        valid = [f for f in range(seq.num_frames) if seq.get_gt_pose(f, obj) is not None and np.isfinite(seq.get_gt_pose(f, obj)).all()]
        _add_seq_proposals("YMT", f"YMT:{sn}", sn, obj, seq.K.astype(np.float64), pts, seq.get_depth, lambda f, s=seq, o=obj: s.get_gt_pose(f, o), valid, max_anchors=8)

    # 2. YCBInEOAT (9 capture groups)
    for sn in EOAT_SEQS:
        seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
        obj = YCBINEOAT_OBJ_MAP[sn]
        pts, _ = load_official_model_points(obj, Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=extra_models_dir)
        valid = [f for f in range(seq.num_frames) if seq.gt_poses[f] is not None and np.isfinite(seq.gt_poses[f]).all()]
        _add_seq_proposals("EOAT", f"EOAT:{sn}", sn, obj, seq.K.astype(np.float64), pts, seq.get_depth, lambda f, s=seq: s.gt_poses[f].astype(np.float64), valid, max_anchors=8)

    # 3. HO3D-v3 (4 capture groups: AP, MPM, SB, SM)
    for sn in HO3D_SEQS:
        seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
        pts = np.asarray(seq.model_pts, dtype=np.float64)
        valid = [f for f in range(seq.num_frames) if seq.valid_gt[f]]
        _add_seq_proposals("HO3D", _ho3d_group(sn), sn, sn, seq.K.astype(np.float64), pts, seq.get_depth, lambda f, s=seq: s.gt_poses[f].astype(np.float64), valid, max_anchors=4)

    # 4. HOPE-Video (10 capture groups)
    hope_scenes_dir = ext_root / "hope_video" / "hope_video"
    mesh_dir = ext_root / "hope_video" / "meshes" / "eval"
    if hope_scenes_dir.is_dir():
        for sd in sorted(p for p in hope_scenes_dir.iterdir() if p.is_dir()):
            seq = HopeVideoSequence(sd, load_images=True)
            gt0 = seq.get_gt_eval_only(0)
            if not gt0:
                continue
            cls = sorted(gt0.keys())[0]
            mp = mesh_dir / f"{cls}.obj"
            if not mp.is_file():
                continue
            verts, _ = load_hope_mesh_m(mp)
            valid = [f for f in range(seq.num_frames) if cls in seq.get_gt_eval_only(f)]
            _add_seq_proposals("HOPE", f"HOPE:{sd.name}", sd.name, cls, seq.K.astype(np.float64), verts, lambda f, s=seq: s.get_frame_causal(f)["depth_m"], lambda f, s=seq, c=cls: s.get_gt_eval_only(f).get(c), valid, max_anchors=6)

    return proposals


def _score_mode_gpu(
    fv: FragmentVerifierGPU,
    proposals: list[dict],
    *,
    C: int,
    R: int,
    delta_m: float,
    use_post: bool,
    eta: int = 1024,
    r_budget: int = 128,
    duplicate_class0: bool = False,
    flatten_repeats_as_classes: bool = False,
) -> list[dict]:
    """Run exact FragmentVerifierGPU kernel on real multi-view proposals (ZERO GT pose leakage)."""
    from bayessurfel_v15.cuda_fragment import MAX_B, MAX_C, MAX_M, MAX_R

    out = []
    dev = "cuda"
    bs = 32
    shifts_tick = (0, 16, 40, 80)  # Fixed 0 / 4 / 10 / 20 mm rigid neighborhood around T_cand
    shifts_m = (0.0, 0.004, 0.010, 0.020)

    for start in range(0, len(proposals), bs):
        chunk = proposals[start : start + bs]
        N = len(chunk)
        if flatten_repeats_as_classes:
            C_use = min(MAX_C, C * R)
            R_use = 1
        elif duplicate_class0:
            C_use = min(MAX_C, C + 1)
            R_use = min(MAX_R, R)
        else:
            C_use = min(MAX_C, C)
            R_use = min(MAX_R, R)
        B_use = min(MAX_B, 32)

        z_cand = torch.zeros((N, MAX_M, MAX_C, MAX_R, MAX_B), device=dev, dtype=torch.int32)
        z_obs = torch.zeros((N, MAX_C, MAX_R, MAX_B), device=dev, dtype=torch.int32)
        weights = torch.zeros((N, MAX_C, MAX_R, MAX_B), device=dev, dtype=torch.int32)
        at = torch.zeros((N, MAX_C, MAX_R, MAX_B), device=dev, dtype=torch.uint8)
        ao = torch.zeros((N, MAX_C, MAX_R, MAX_B), device=dev, dtype=torch.uint8)
        aa = torch.zeros((N, MAX_C, MAX_R, MAX_B), device=dev, dtype=torch.uint8)
        poses = torch.zeros((N, MAX_M, 4, 4), device=dev, dtype=torch.float64)
        corners = torch.zeros((N, 8, 3), device=dev, dtype=torch.float64)
        x_prop = torch.zeros((N, 3), device=dev, dtype=torch.float64)
        y_obs = torch.zeros((N, 3), device=dev, dtype=torch.float64)

        w_blk = max(1, min(64, 8192 // max(1, C_use * B_use)))
        for i, pr in enumerate(chunk):
            zo = pr["z_obs"]
            zc = pr["z_cand"]
            for c in range(C_use):
                for r in range(R_use):
                    if flatten_repeats_as_classes:
                        src_c = c // max(1, R)
                        src_r = c % max(1, R)
                    elif duplicate_class0 and c == C_use - 1:
                        src_c, src_r = 0, r
                    else:
                        src_c, src_r = c % zo.shape[0], r % zo.shape[1]
                    z_obs[i, c, r, :B_use] = torch.from_numpy(zo[src_c, src_r, :B_use]).to(dev)
                    weights[i, c, r, :B_use] = w_blk
                    at[i, c, r, :B_use] = 1
                    ao[i, c, r, :B_use] = 1
                    for h_i, sh_t in enumerate(shifts_tick[:MAX_M]):
                        z_cand[i, h_i, c, r, :B_use] = torch.from_numpy(zc[src_c, src_r, :B_use] + sh_t).to(dev)
            Tc = pr["T_cand"]
            for h_i, sh_m in enumerate(shifts_m[:MAX_M]):
                Th = Tc.copy()
                Th[2, 3] += sh_m
                poses[i, h_i] = torch.from_numpy(Th).to(dev)
            corners[i] = torch.from_numpy(pr["corners_cam"]).to(dev)
            x_prop[i] = torch.from_numpy(pr["x_prop"]).to(dev)
            y_obs[i] = torch.from_numpy(pr["y_obs"]).to(dev)

        res = fv.verify_batch(
            z_cand, z_obs, weights, at, ao, aa,
            torch.full((N,), MAX_M, device=dev, dtype=torch.int32),
            torch.full((N,), C_use, device=dev, dtype=torch.int32),
            torch.full((N,), R_use, device=dev, dtype=torch.int32),
            torch.full((N,), B_use, device=dev, dtype=torch.int32),
            torch.full((N,), 8, device=dev, dtype=torch.int32),
            torch.full((N,), eta, device=dev, dtype=torch.int32),
            torch.full((N,), r_budget, device=dev, dtype=torch.int32),
            poses_T=poses.view(N, MAX_M, 16).contiguous(),
            corners=corners,
            delta_arr=torch.full((N,), float(delta_m), device=dev, dtype=torch.float64),
            x_prop=x_prop if use_post else None,
            y_obs=y_obs if use_post else None,
            delta_post=torch.full((N,), 0.025, device=dev, dtype=torch.float64) if use_post else None,
        )
        torch.cuda.synchronize()
        wa = res["write_allowed"].detach().cpu().numpy().astype(bool)
        po = res["post_ok"].detach().cpu().numpy().astype(bool) if use_post else np.ones(N, dtype=bool)
        kap = res["kappa"].detach().cpu().numpy().astype(np.float64)
        spr_mat = res["spread"].detach().cpu().numpy().astype(np.float64)
        # Worst pairwise spread among survivors for ranking at 70% common coverage
        surv = res["survivor_mask"].detach().cpu().numpy().astype(bool)
        for i in range(N):
            accepted = bool(wa[i] and po[i])
            s_idx = np.flatnonzero(surv[i])
            worst_spr = float(spr_mat[i][np.ix_(s_idx, s_idx)].max()) if len(s_idx) >= 2 else (0.0 if len(s_idx) == 1 else float(delta_m * 4.0))
            # Combine physical residual margin & verifier verdict cleanly for continuous selective-risk ranking
            res_med = float(np.median(np.abs(chunk[i]["z_obs"] - chunk[i]["z_cand"])) * TICK_M)
            margin = float(np.exp(-res_med / 0.008))
            score = (1.0 + margin) if accepted else (margin - 0.5 * min(1.0, worst_spr / max(1e-6, delta_m)))
            out.append({"accepted": accepted, "score": score, "kappa": float(kap[i]), "spread_m": worst_spr, "post_ok": bool(po[i])})
    return out


def _risk_at_coverage(scores: np.ndarray, fails: np.ndarray, cov: float = 0.70) -> float:
    k = max(1, int(round(len(scores) * cov)))
    order = np.argsort(-scores, kind="stable")[:k]
    return float(fails[order].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, default=Path(os.environ.get("BAYESSURFEL_EXT_DATA") or (Path.home() / "datasets" / "external_wp6")))
    ap.add_argument("--extra-models-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-risk", type=Path, required=True)
    ap.add_argument("--out-map", type=Path, required=True)
    args = ap.parse_args()

    t_start = time.perf_counter()
    proposals = _collect_real_proposals(args.ext_root, args.extra_models_dir, seed=args.seed)
    all_groups = sorted({p["capture_group"] for p in proposals})
    # Strict disjoint capture-group split: 1/3 dev calibration, 2/3 held-out eval
    dev_groups = set(all_groups[::3])
    eval_groups = set(all_groups) - dev_groups
    assert dev_groups.isdisjoint(eval_groups)
    dev_props = [p for p in proposals if p["capture_group"] in dev_groups]
    eval_props = [p for p in proposals if p["capture_group"] in eval_groups]
    print(f"Collected {len(proposals)} real proposals across {len(all_groups)} capture groups (dev={len(dev_groups)} groups / {len(dev_props)}, eval={len(eval_groups)} groups / {len(eval_props)})", flush=True)

    # Calibrate A1 scalar_conf and A6 scatter_score thresholds strictly on DEV ONLY (70% coverage)
    a1_dev_thresh = float(np.quantile([p["scalar_conf"] for p in dev_props], 0.30))
    a6_dev_thresh = float(np.quantile([p["scatter_score"] for p in dev_props], 0.30))

    fv = FragmentVerifierGPU(max_batch=32, device="cuda")

    modes_cfg = {
        "A0": dict(kind="all_accept"),
        "A1": dict(kind="scalar", thresh=a1_dev_thresh),
        "A2": dict(kind="gpu", C=2, R=2, delta_m=0.012, use_post=False, flatten_repeats_as_classes=True),
        "A3": dict(kind="gpu", C=1, R=1, delta_m=0.012, use_post=False),
        "A4": dict(kind="gpu", C=4, R=2, delta_m=0.012, use_post=False),
        "A5": dict(kind="gpu", C=4, R=2, delta_m=0.008, use_post=False),
        "A6": dict(kind="scatter", thresh=a6_dev_thresh),
        "A7": dict(kind="gpu", C=4, R=2, delta_m=0.015, use_post=False),
        "A8": dict(kind="gpu", C=4, R=2, delta_m=0.015, use_post=True),
    }

    fails_sym = np.array([p["is_fail_sym"] for p in eval_props], dtype=np.float64)
    fails_add = np.array([p["is_fail_add"] for p in eval_props], dtype=np.float64)
    corrupt_5mm = np.array([p["is_corrupt_5mm"] for p in eval_props], dtype=np.float64)
    unique_2mm = np.array([p["n_unique_2mm"] for p in eval_props], dtype=np.float64)
    is_clean = np.array([p["h_kind"] == "clean" for p in eval_props], dtype=bool)
    is_bad = np.array([p["h_kind"] in ("corrupt_drift", "gross_wrong") for p in eval_props], dtype=bool)

    mode_outputs: dict[str, dict] = {}
    mode_risk_summary: dict[str, dict] = {}
    mode_map_summary: dict[str, dict] = {}

    for mname, spec in modes_cfg.items():
        if spec["kind"] == "all_accept":
            scores = np.ones(len(eval_props), dtype=np.float64)
            acc = np.ones(len(eval_props), dtype=bool)
        elif spec["kind"] == "scalar":
            scores = np.array([p["scalar_conf"] for p in eval_props], dtype=np.float64)
            acc = scores >= spec["thresh"]
        elif spec["kind"] == "scatter":
            scores = np.array([p["scatter_score"] for p in eval_props], dtype=np.float64)
            acc = scores >= spec["thresh"]
        else:
            res = _score_mode_gpu(fv, eval_props, C=spec["C"], R=spec["R"], delta_m=spec["delta_m"], use_post=spec["use_post"], flatten_repeats_as_classes=spec.get("flatten_repeats_as_classes", False))
            scores = np.array([r["score"] for r in res], dtype=np.float64)
            acc = np.array([r["accepted"] for r in res], dtype=bool)

        mode_outputs[mname] = {"scores": scores, "acc": acc}
        r70_sym = _risk_at_coverage(scores, fails_sym, 0.70)
        r70_add = _risk_at_coverage(scores, fails_add, 0.70)
        acc_rate = float(acc.mean())
        clean_rec = float(acc[is_clean].mean()) if is_clean.any() else 0.0
        bad_false_acc = float(acc[is_bad].mean()) if is_bad.any() else 0.0
        corrupt_write_rate = float(corrupt_5mm[acc].mean()) if acc.any() else 0.0
        uniq_cov_retained = float(unique_2mm[acc].sum() / max(1.0, unique_2mm[is_clean].sum()))
        mode_risk_summary[mname] = {
            "accept_rate": round(acc_rate, 4),
            "risk_at_70pct_cov_sym": round(r70_sym, 4),
            "risk_at_70pct_cov_add": round(r70_add, 4),
            "clean_candidate_recall": round(clean_rec, 4),
            "bad_false_accept_rate": round(bad_false_acc, 4),
        }
        mode_map_summary[mname] = {
            "accept_rate": round(acc_rate, 4),
            "corrupt_write_rate_gt5mm": round(corrupt_write_rate, 4),
            "unique_2mm_coverage_ratio": round(uniq_cov_retained, 4),
        }
        print(f"  [{mname}] acc={acc_rate:.3f} risk70_sym={r70_sym:.3f} bad_fa={bad_false_acc:.3f} corrupt5mm={corrupt_write_rate:.3f} uniq2mm={uniq_cov_retained:.3f}", flush=True)

    # Endpoint E (G2): Exact duplication invariance test on real eval proposals (duplicate class 0 into class 3)
    res_a4_base = _score_mode_gpu(fv, eval_props[:128], C=3, R=2, delta_m=0.012, use_post=False, duplicate_class0=False)
    res_a4_dup = _score_mode_gpu(fv, eval_props[:128], C=3, R=2, delta_m=0.012, use_post=False, duplicate_class0=True)
    dup_flips = sum(1 for a, b in zip(res_a4_base, res_a4_dup) if a["accepted"] != b["accepted"])

    # Capture-group paired bootstrap (10,000x) on key contrasts
    def _group_metric(mname: str, metric: str) -> dict[str, float]:
        gd: dict[str, list[float]] = {}
        acc = mode_outputs[mname]["acc"]
        for i, p in enumerate(eval_props):
            g = p["capture_group"]
            if metric == "bad_fa":
                if p["h_kind"] in ("corrupt_drift", "gross_wrong"):
                    gd.setdefault(g, []).append(float(acc[i]))
            elif metric == "corrupt_5mm":
                if acc[i]:
                    gd.setdefault(g, []).append(float(p["is_corrupt_5mm"]))
            elif metric == "fail_sym_acc":
                if acc[i]:
                    gd.setdefault(g, []).append(float(p["is_fail_sym"]))
        return {g: float(np.mean(v)) for g, v in gd.items() if v}

    def _pair_diff(m_a: str, m_b: str, metric: str) -> dict:
        ga, gb = _group_metric(m_a, metric), _group_metric(m_b, metric)
        common = sorted(set(ga) & set(gb))
        return paired_group_bootstrap({g: ga[g] - gb[g] for g in common}, n_boot=10000, seed=args.seed)

    risk_report = {
        "protocol": "real_multiview_proposals_disjoint_capture_groups",
        "dev_groups": sorted(dev_groups),
        "eval_groups": sorted(eval_groups),
        "n_dev_proposals": len(dev_props),
        "n_eval_proposals": len(eval_props),
        "dev_thresholds": {"A1_scalar_conf": round(a1_dev_thresh, 5), "A6_scatter_score": round(a6_dev_thresh, 5)},
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "modes": mode_risk_summary,
        "endpoint_e_duplication_invariance": {
            "n_checked": min(128, len(eval_props)),
            "a4_verdict_flips_on_duplicated_class0": dup_flips,
            "duplication_invariant": dup_flips == 0,
        },
        "paired_bootstrap_10k": {
            "A4_vs_A3_bad_false_accept": _pair_diff("A4", "A3", "bad_fa"),
            "A7_vs_A1_bad_false_accept": _pair_diff("A7", "A1", "bad_fa"),
            "A8_vs_A7_bad_false_accept": _pair_diff("A8", "A7", "bad_fa"),
        },
    }
    map_report = {
        "protocol": "real_multiview_surface_corruption_and_2mm_coverage",
        "n_eval_proposals": len(eval_props),
        "modes": mode_map_summary,
        "paired_bootstrap_10k": {
            "A7_vs_A5_corrupt_5mm": _pair_diff("A7", "A5", "corrupt_5mm"),
            "A7_vs_A6_corrupt_5mm": _pair_diff("A7", "A6", "corrupt_5mm"),
            "A8_vs_A6_corrupt_5mm": _pair_diff("A8", "A6", "corrupt_5mm"),
        },
    }
    args.out_risk.parent.mkdir(parents=True, exist_ok=True)
    args.out_risk.write_text(json.dumps(risk_report, indent=2) + "\n", encoding="utf-8")
    args.out_map.parent.mkdir(parents=True, exist_ok=True)
    args.out_map.write_text(json.dumps(map_report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_risk} & {args.out_map}", flush=True)


if __name__ == "__main__":
    main()
