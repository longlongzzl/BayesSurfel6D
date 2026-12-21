"""Sprint 8.1: Cross-tracker plug-in verification of Point2Pose P1 trajectories.

Plugs the exact WP-4 FragmentVerifierGPU (C=4, R=2, B=32, delta=0.015, delta_post=0.018)
and WP-3 dominance/patch-spread/delta_post logic directly onto REAL causal Point2Pose P1
predicted trajectories across:
  - EOAT All-9 (reusing saved WP-6 P2P P1 .npy poses)
  - YMT 3-seq  (reusing saved WP-6 P2P P1 .npy poses)
  - HOPE-Video 10/10 (running causal P2P P1 via shared SAM2.1-tiny)
  - DexYCB 20-seq    (running causal P2P P1 on exact WP-7A stratified 20 seqs)

Strictly ZERO post-t0 GT into verifier inputs, competing hypotheses, or dev-fitted rankers.
Strictly disjoint capture-group dev/eval split; finite-resampling (k+1)/(B+1) p-bounds.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import contextlib
import io
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.optimize import minimize
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from bayessurfel_v15.cuda_fragment import MAX_B, MAX_C, MAX_M, MAX_R
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU
from benchmarks.baselines.point2pose_causal import _add_sys_paths, validate_causal_mode
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import load_official_model_points
from benchmarks.eval_v15_all33_frozen import EOAT_SEQS, ROOT_EOAT, ROOT_MODELS, ROOT_YMT

TICK_M = 0.00025
YMT_3SEQS = [
    "008_pudding_box",
    "005_tomato_soup_can_008_pudding_box_hard",
    "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box",
]


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _load_dexycb_K(calib_dir: Path, serial: str = "836212060125") -> np.ndarray:
    yml = calib_dir / "calibration" / "intrinsics" / f"{serial}_640x480.yml"
    if not yml.is_file():
        yml = calib_dir / "intrinsics" / f"{serial}_640x480.yml"
    if not yml.is_file():
        cands = list(calib_dir.rglob(f"{serial}_640x480.yml"))
        assert cands, f"DexYCB intrinsics not found under {calib_dir}"
        yml = cands[0]
    raw_head = yml.read_text(encoding="utf-8").split("extrinsics:")[0]
    c = yaml.safe_load(raw_head)["color"]
    return np.array([[float(c["fx"]), 0.0, float(c["ppx"])], [0.0, float(c["fy"]), float(c["ppy"])], [0.0, 0.0, 1.0]], dtype=np.float64)


def _sample_causal_window(
    deps: list[np.ndarray],
    preds_cam: np.ndarray,
    f_cur: int,
    K: np.ndarray,
    pts_obj: np.ndarray,
    corners_local: np.ndarray,
    c_obj: np.ndarray,
    *,
    C: int = 4,
    R: int = 2,
    B: int = 32,
) -> dict | None:
    """Extract C=4 causal exposure-class patches strictly from P2P predicted poses & depth."""
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if f_cur < C - 1:
        return None
    T_cur = preds_cam[f_cur]
    if not np.isfinite(T_cur).all() or np.linalg.det(T_cur[:3, :3]) < 0.99:
        return None

    # Causal object-space point cloud subsample used purely to locate predicted bbox / surface
    if len(pts_obj) > 256:
        idx_sub = np.linspace(0, len(pts_obj) - 1, 256, dtype=int)
        p_ref = pts_obj[idx_sub]
    else:
        p_ref = pts_obj

    z_obs_all = np.zeros((C, R, B), dtype=np.int32)
    z_cand_all = np.zeros((C, R, B), dtype=np.int32)
    H, W = deps[f_cur].shape[:2]

    for ci, ft in enumerate(range(f_cur - C + 1, f_cur + 1)):
        Tt = preds_cam[ft]
        dt = deps[ft]
        if not np.isfinite(Tt).all() or np.linalg.det(Tt[:3, :3]) < 0.99:
            return None
        # Project model points via CAUSAL P2P pose Tt (ZERO GT!)
        pc = p_ref @ Tt[:3, :3].T + Tt[:3, 3]
        zs = pc[:, 2]
        ok = zs > 0.08
        if ok.sum() < 16:
            return None
        pc = pc[ok]
        zs = pc[:, 2]
        us = np.round(fx * pc[:, 0] / zs + cx).astype(np.int32)
        vs = np.round(fy * pc[:, 1] / zs + cy).astype(np.int32)
        inb = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
        if inb.sum() < 16:
            return None
        us, vs, z_pred = us[inb], vs[inb], zs[inb]
        z_meas = dt[vs, us].astype(np.float64)
        valid_d = (z_meas > 0.08) & (z_meas < 3.5) & np.isfinite(z_meas)
        if valid_d.sum() < 16:
            return None
        us, vs, z_pred, z_meas = us[valid_d], vs[valid_d], z_pred[valid_d], z_meas[valid_d]
        # Split into R=2 disjoint spatial halves along image u-coordinate
        u_med = float(np.median(us))
        halves = [np.flatnonzero(us <= u_med), np.flatnonzero(us > u_med)]
        if len(halves[0]) < 8 or len(halves[1]) < 8:
            ord_u = np.argsort(us)
            mid = len(ord_u) // 2
            halves = [ord_u[:mid], ord_u[mid:]]
        for r in range(R):
            h_idx = halves[r]
            if len(h_idx) < 4:
                return None
            pick = h_idx[np.linspace(0, len(h_idx) - 1, B).round().astype(int)]
            z_obs_all[ci, r] = np.round(z_meas[pick] / TICK_M).astype(np.int32)
            z_cand_all[ci, r] = np.round(z_pred[pick] / TICK_M).astype(np.int32)

    corners_cam = corners_local @ T_cur[:3, :3].T + T_cur[:3, 3]
    y_obs = (c_obj @ T_cur[:3, :3].T + T_cur[:3, 3]).astype(np.float64)
    return {
        "z_obs": z_obs_all,
        "z_cand": z_cand_all,
        "T_cand": T_cur.astype(np.float64),
        "corners_cam": corners_cam.astype(np.float64),
        "x_prop": c_obj.astype(np.float64),
        "y_obs": y_obs,
    }


def _extract_p2p_proposals(
    dataset: str,
    capture_group: str,
    seq_name: str,
    obj_name: str,
    K: np.ndarray,
    pts_obj: np.ndarray,
    deps: list[np.ndarray],
    preds_cam: np.ndarray,
    gts_cam: list[np.ndarray | None],
    *,
    max_anchors: int = 16,
) -> list[dict]:
    diam = float(np.linalg.norm(pts_obj.max(0) - pts_obj.min(0)))
    c_obj = pts_obj.mean(axis=0)
    half = np.maximum(0.01, (pts_obj.max(0) - pts_obj.min(0)) * 0.5)
    signs = np.array([
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
    ], dtype=np.float64)
    corners_local = c_obj + signs * half

    n_f = len(deps)
    if n_f < 6:
        return []
    cand_fs = np.linspace(4, n_f - 1, min(max_anchors, n_f - 4), dtype=int)
    out = []
    for f in cand_fs:
        g = gts_cam[int(f)]
        if g is None or not np.isfinite(g).all():
            continue
        win = _sample_causal_window(deps, preds_cam, int(f), K, pts_obj, corners_local, c_obj)
        if win is None:
            continue
        # GT labels computed STRICTLY AFTER causal feature window extraction!
        p = preds_cam[int(f)]
        pp = pts_obj @ p[:3, :3].T + p[:3, 3]
        gg = pts_obj @ g[:3, :3].T + g[:3, 3]
        adds_m = float(cKDTree(pp).query(gg, workers=1)[0].mean())
        add_m = float(np.linalg.norm(gg - pp, axis=1).mean())
        fail_thr = min(0.020, 0.10 * diam)
        out.append({
            "dataset": dataset,
            "capture_group": capture_group,
            "seq": seq_name,
            "obj": obj_name,
            "frame": int(f),
            "diam": diam,
            "adds_m": adds_m,
            "add_m": add_m,
            "is_fail_sym": float(adds_m >= fail_thr),
            "is_corrupt_5mm": float(adds_m >= 0.005),
            "is_bad_20mm": float(adds_m >= 0.020),
            **win,
        })
    return out


def _run_p2p_stream(frames_iter, n_frames: int, K: np.ndarray, prompt0: np.ndarray, deps_root: Path, tapir_batch: int, seed: int, sam_model) -> tuple[np.ndarray, str | None]:
    from bayessurfel_v15.fast_sam2 import FastBatchedSAM2V15
    from benchmarks.point2pose_runtime import PointToPose

    validate_causal_mode("P1", passed_gt_mask_after_t0=False, injected_gt_pose_after_t0=False)
    os.environ["P2P_TAPIR_BATCH"] = str(tapir_batch)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    k_obj, H, W = prompt0.shape
    sam_tracker = FastBatchedSAM2V15(k_obj, H, W, 512, model=sam_model, device="cuda")
    poses = np.full((n_frames, k_obj, 4, 4), np.nan, dtype=np.float64)
    err = None
    with tempfile.TemporaryDirectory(prefix="s8_p2p_") as wd:
        with contextlib.redirect_stdout(io.StringIO()):
            engine = PointToPose(k_obj, K.astype(np.float32).copy(), deps_root, Path(wd))
        try:
            for i, (rgb, dep) in enumerate(frames_iter):
                dep_c = dep.astype(np.float32).copy()
                dep_c[(dep_c < 0.05) | (dep_c > 5.0) | (~np.isfinite(dep_c))] = 0.0
                if i == 0:
                    sam_tracker.init_objects_from_masks({m: prompt0[m].copy() for m in range(k_obj)}, rgb, 0, dep_c)
                    masks = prompt0.copy()
                else:
                    d_t = torch.as_tensor(dep_c, device="cuda", dtype=torch.float32)
                    a, active, _ = sam_tracker.track_batch_gpu(rgb, depth_t=d_t, frame_id=i, obj_ids=list(range(k_obj)))
                    a_np = a.cpu().numpy()
                    masks = np.zeros((k_obj, H, W), dtype=np.uint8)
                    for idx_a, oid in enumerate(active):
                        if 0 <= oid < k_obj:
                            masks[oid] = (a_np[idx_a] > 0).astype(np.uint8)
                with contextlib.redirect_stdout(io.StringIO()):
                    res = engine.step(i, rgb, dep_c, masks)
                poses[i] = np.asarray(res, dtype=np.float64).reshape(k_obj, 4, 4)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                engine.close()
            except Exception:
                pass
            del sam_tracker, engine
            gc.collect()
            torch.cuda.empty_cache()
    return poses, err


def _run_verifier(fv: FragmentVerifierGPU, plist: list[dict], *, delta_m: float = 0.015, delta_post_m: float = 0.018) -> dict:
    dev = torch.device("cuda")
    n_tot = len(plist)
    C_use, R_use, B_use = 4, 2, 32
    eta, r_budget = 1024, 128
    shifts_m = (0.0, 0.008, 0.020, 0.036)
    shifts_tick = tuple(int(round(s / TICK_M)) for s in shifts_m)
    w_blk = max(1, min(64, 8192 // max(1, C_use * B_use)))

    write_ok = np.zeros(n_tot, dtype=bool)
    post_ok = np.ones(n_tot, dtype=bool)
    post_worst = np.zeros(n_tot, dtype=np.float64)
    kap_fin = np.zeros(n_tot, dtype=bool)
    pose_m = np.zeros(n_tot, dtype=np.float64)
    patch_m = np.zeros(n_tot, dtype=np.float64)
    post_m = np.zeros(n_tot, dtype=np.float64)
    worst_sp = np.zeros(n_tot, dtype=np.float64)
    res_med = np.zeros(n_tot, dtype=np.float64)
    res_p75 = np.zeros(n_tot, dtype=np.float64)
    res_p90 = np.zeros(n_tot, dtype=np.float64)
    inl_5 = np.zeros(n_tot, dtype=np.float64)

    for start in range(0, n_tot, 32):
        chunk = plist[start:start + 32]
        N = len(chunk)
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

        for i, pr in enumerate(chunk):
            zo, zc = pr["z_obs"], pr["z_cand"]
            for c in range(C_use):
                for r in range(R_use):
                    z_obs[i, c, r, :B_use] = torch.from_numpy(zo[c, r, :B_use]).to(dev)
                    weights[i, c, r, :B_use] = w_blk
                    at[i, c, r, :B_use] = 1
                    ao[i, c, r, :B_use] = 1
                    for h_i, sh_t in enumerate(shifts_tick):
                        z_cand[i, h_i, c, r, :B_use] = torch.from_numpy(zc[c, r, :B_use] + sh_t).to(dev)
            Tc = pr["T_cand"]
            for h_i, sh_m in enumerate(shifts_m):
                Th = Tc.copy(); Th[2, 3] += sh_m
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
            x_prop=x_prop, y_obs=y_obs,
            delta_post=torch.full((N,), float(delta_post_m), device=dev, dtype=torch.float64),
        )
        wa_b = res["write_allowed"].detach().cpu().numpy().copy().astype(bool)
        po_b = res["post_ok"].detach().cpu().numpy().copy().astype(bool)
        pw_b = res["post_worst"].detach().cpu().numpy().copy().astype(np.float64)
        m_b = res["m"].detach().cpu().numpy().copy().astype(np.float64)
        kap_b = res["kappa"].detach().cpu().numpy().copy().astype(np.float64)
        surv_b = res["survivor_mask"].detach().cpu().numpy().copy().astype(bool)
        spr_b = res["spread"].detach().cpu().numpy().copy().astype(np.float64)
        for i in range(N):
            idx = start + i
            write_ok[idx] = wa_b[i]
            post_ok[idx] = po_b[i]
            post_worst[idx] = pw_b[i]
            kf = bool(np.isfinite(kap_b[i]) and kap_b[i] < 2147483647)
            kap_fin[idx] = kf
            kc = float(kap_b[i]) if kf else -1e4
            pose_m[idx] = float(np.clip((eta - np.min(m_b[i])) / max(1.0, eta), -10.0, 2.0))
            patch_m[idx] = float(np.clip((kc - (eta + 2.0 * r_budget)) / max(1.0, eta), -10.0, 2.0))
            post_m[idx] = float(np.clip((delta_post_m - pw_b[i]) / delta_post_m, -10.0, 2.0))
            s_idx = np.flatnonzero(surv_b[i])
            worst_sp[idx] = float(spr_b[i][np.ix_(s_idx, s_idx)].max()) if len(s_idx) >= 2 else (0.0 if len(s_idx) == 1 else float(delta_m * 4.0))
            rm = np.abs(chunk[i]["z_obs"] - chunk[i]["z_cand"]).astype(np.float64) * TICK_M
            res_med[idx] = float(np.median(rm))
            res_p75[idx] = float(np.percentile(rm, 75))
            res_p90[idx] = float(np.percentile(rm, 90))
            inl_5[idx] = float((rm <= 0.005).mean())

    return {
        "write_ok": write_ok, "post_ok": post_ok, "post_worst": post_worst,
        "kappa_finite": kap_fin, "pose_m": pose_m, "patch_m": patch_m, "post_m": post_m,
        "worst_sp": worst_sp, "res_med": res_med, "res_p75": res_p75, "res_p90": res_p90, "inl_5": inl_5,
    }


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 2.0):
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xn = (X - mu) / sd
    def _loss(p):
        w, b = p[:-1], p[-1]
        z = np.clip(Xn @ w + b, -30.0, 30.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        nll = -np.mean(y * np.log(np.maximum(pr, 1e-12)) + (1.0 - y) * np.log(np.maximum(1.0 - pr, 1e-12)))
        return float(nll + 0.5 * l2 * np.sum(w * w) / max(1, len(y)))
    res = minimize(_loss, np.zeros(Xn.shape[1] + 1), method="BFGS")
    return res.x[:-1], float(res.x[-1]), mu, sd


def _predict_good_prob(X: np.ndarray, model) -> np.ndarray:
    w, b, mu, sd = model
    Xn = (X - mu) / sd
    z = np.clip(Xn @ w + b, -30.0, 30.0)
    return 1.0 - (1.0 / (1.0 + np.exp(-z)))


def _paired_boot(group_diffs: dict[str, float], *, n_boot: int = 10000, seed: int = 2026) -> dict:
    keys = sorted(group_diffs.keys())
    x = np.asarray([float(group_diffs[k]) for k in keys], dtype=np.float64)
    n = len(x)
    if n == 0:
        return {"n_groups": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = x[idx].mean(axis=1)
    mean_d = float(x.mean())
    n_flips = 1 << n if n <= 14 else 20000
    if n <= 14:
        signs = ((np.arange(n_flips)[:, None] >> np.arange(n)) & 1) * 2 - 1
        flips = (signs * x[None, :]).mean(axis=1)
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_flips, n))
        flips = (signs * x[None, :]).mean(axis=1)
    k_gt = int(np.sum(np.abs(flips) > abs(mean_d) + 1e-12))
    k_ge = int(np.sum(np.abs(flips) >= abs(mean_d) - 1e-12))
    return {
        "n_groups": n,
        "mean_diff": round(mean_d, 6),
        "ci_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci_high": round(float(np.percentile(boots, 97.5)), 6),
        "p_strict_gt": {"k_of_B": f"{k_gt + 1}/{n_flips + 1}", "p_bound": round(float((k_gt + 1) / (n_flips + 1)), 6)},
        "p_inclusive_ge": {"k_of_B": f"{k_ge + 1}/{n_flips + 1}", "p_bound": round(float((k_ge + 1) / (n_flips + 1)), 6)},
    }


def _risk_at_cov(scores: np.ndarray, fails: np.ndarray, cov: float = 0.70) -> tuple[float, np.ndarray, int]:
    k = max(1, int(round(len(scores) * cov)))
    order = np.argsort(-scores, kind="mergesort")
    acc = np.zeros(len(scores), dtype=bool)
    acc[order[:k]] = True
    thr = float(scores[order[k - 1]])
    ties = int(np.sum(np.abs(scores - thr) <= 1e-12))
    return float(fails[acc].mean()), acc, ties


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, required=True)
    ap.add_argument("--deps-root", type=Path, required=True)
    ap.add_argument("--extra-models-dir", type=Path, required=True)
    ap.add_argument("--dexycb-ref-json", type=Path, default=Path("results/phase2_wp7a/p2p_p1_dexycb_20.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()
    proposals: list[dict] = []
    errors: list[dict] = []

    # 1. EOAT All-9 (reuse saved WP-6 P2P P1 .npy poses)
    print("=== [1/4] EOAT All-9 (saved P2P P1 poses) ===", flush=True)
    for sn in EOAT_SEQS:
        npy = Path("results/phase2_wp6/p2p_eoat_poses") / f"eoat_{sn}_P1_b1024.npy"
        if not npy.is_file():
            errors.append({"dataset": "EOAT", "seq": sn, "error": "missing_npy"}); continue
        raw_p = np.load(npy)  # (N, 1, 4, 4)
        seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        obj_name = YCBINEOAT_OBJ_MAP[sn]
        pts, _ = load_official_model_points(obj_name, Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=args.extra_models_dir)
        gt0 = seq.gt_poses[0].astype(np.float64)
        T_align = np.linalg.inv(raw_p[0, 0]) @ gt0
        preds_cam = np.stack([raw_p[f, 0] @ T_align for f in range(seq.num_frames)])
        gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
        ps = _extract_p2p_proposals("EOAT", f"EOAT_{sn}", sn, obj_name, seq.K, pts, deps, preds_cam, gts, max_anchors=20)
        proposals.extend(ps)
    print(f"  EOAT proposals: {sum(1 for p in proposals if p['dataset']=='EOAT')}", flush=True)

    # 2. YMT 3-seq (reuse saved WP-6 P2P P1 .npy poses)
    print("=== [2/4] YMT 3-seq (saved P2P P1 poses) ===", flush=True)
    for sn in YMT_3SEQS:
        npy = Path("results/phase2_wp6/p2p_ymt_poses") / f"ymt_{sn}_P1_b1024.npy"
        if not npy.is_file():
            errors.append({"dataset": "YMT", "seq": sn, "error": "missing_npy"}); continue
        raw_p = np.load(npy)  # (N, K, 4, 4)
        seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        for oid, obj in enumerate(seq.objects):
            g0 = seq.get_gt_pose(0, obj)
            if g0 is None or not np.isfinite(raw_p[0, oid]).all():
                continue
            T_align = np.linalg.inv(raw_p[0, oid]) @ g0.astype(np.float64)
            preds_cam = np.stack([raw_p[f, oid] @ T_align for f in range(seq.num_frames)])
            gts = [seq.get_gt_pose(f, obj) for f in range(seq.num_frames)]
            pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
            ps = _extract_p2p_proposals("YMT", f"YMT_{sn}", sn, obj, seq.K, pts, deps, preds_cam, gts, max_anchors=20)
            proposals.extend(ps)
    print(f"  YMT proposals: {sum(1 for p in proposals if p['dataset']=='YMT')}", flush=True)

    # Attach P2P dependencies BEFORE importing fast_sam2 (sam2real priority!)
    _add_sys_paths(args.deps_root)
    import sys as _sys
    for _k in [k for k in _sys.modules if k == "sam2" or k.startswith("sam2.")]:
        del _sys.modules[_k]
    _sys.path[:] = [str(args.deps_root / "sam2real")] + [p for p in _sys.path if "sam2_pkg" not in p]
    _sys.path.append(str(_REPO_ROOT / "third_party" / "sam2_pkg"))
    import benchmarks.point2pose_runtime  # noqa: F401
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
    sam_model = get_shared_fast_sam2(image_size=512, device="cuda")

    # 3. HOPE-Video 10/10 (causal P2P P1 stream)
    print("=== [3/4] HOPE-Video 10/10 (causal P2P P1) ===", flush=True)
    hope_scenes_dir = args.ext_root / "hope_video" / "hope_video"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    for sd in sorted(p for p in hope_scenes_dir.iterdir() if p.is_dir()):
        seq = HopeVideoSequence(sd, load_images=True)
        obs0 = seq.get_frame_causal(0)
        rgb0, dep0, K = obs0["rgb"], obs0["depth_m"], obs0["K"]
        H, W = rgb0.shape[:2]
        gt0 = seq.get_gt_eval_only(0)
        meshes_m = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
        masks0 = render_zbuffer_masks_t0(gt0, meshes_m, K, H, W, obs_depth_m=dep0, depth_tol_m=0.05, min_pixels=200)
        chosen = sorted(masks0.keys(), key=lambda k: int(masks0[k].sum()), reverse=True)[:3]
        prompt0 = np.stack([(masks0[c] > 0).astype(np.uint8) for c in chosen])
        frames = [seq.get_frame_causal(i) for i in range(seq.num_frames)]
        deps = [o["depth_m"] for o in frames]
        raw_p, err = _run_p2p_stream(((o["rgb"], o["depth_m"]) for o in frames), seq.num_frames, K, prompt0, args.deps_root, 1024, 7119, sam_model)
        if err is not None:
            errors.append({"dataset": "HOPE", "seq": sd.name, "error": err}); continue
        for oid, cls in enumerate(chosen):
            if not np.isfinite(raw_p[0, oid]).all():
                continue
            T_align = np.linalg.inv(raw_p[0, oid]) @ gt0[cls]
            preds_cam = np.stack([raw_p[f, oid] @ T_align for f in range(seq.num_frames)])
            gts = [seq.get_gt_eval_only(f).get(cls) for f in range(seq.num_frames)]
            pts = np.asarray(meshes_m[cls][0], dtype=np.float64)
            ps = _extract_p2p_proposals("HOPE", f"HOPE_{sd.name}", sd.name, cls, K, pts, deps, preds_cam, gts, max_anchors=16)
            proposals.extend(ps)
        print(f"  HOPE {sd.name}: total={len(proposals)}", flush=True)

    # 4. DexYCB 20-seq (exact WP-7A stratified 20 sequences)
    print("=== [4/4] DexYCB 20-seq (causal P2P P1) ===", flush=True)
    dex_root = args.ext_root / "dexycb_s1_836212060125"
    models_dir = dex_root / "models"
    K_dex = _load_dexycb_K(dex_root / "calibration", "836212060125")
    id_to_name = {
        int(d.name.split("_")[0]): d.name
        for d in sorted(models_dir.iterdir())
        if d.is_dir() and "_" in d.name and d.name.split("_")[0].isdigit() and (d / "points.xyz").is_file()
    }
    dex_sel = json.loads(args.dexycb_ref_json.read_text())["selected_sequences"]
    for rel in dex_sel:
        sd = dex_root / rel
        meta = yaml.safe_load((sd / "meta.yml").read_text(encoding="utf-8"))
        ycb_ids = [int(x) for x in meta["ycb_ids"]]
        cam_dir = sd / "836212060125"
        seq = DexYCBOneViewSequence(cam_dir, K_dex, load_images=True)
        lbl0 = np.load(cam_dir / "labels_000000.npz")
        seg0, pose0_all = lbl0["seg"], lbl0["pose_y"]
        cands = []
        for idx_m, yid in enumerate(ycb_ids):
            if yid not in id_to_name:
                continue
            p0 = pose0_all[idx_m]
            if not np.isfinite(p0).all() or np.linalg.norm(p0[:, 3]) < 1e-4:
                continue
            m0 = (seg0 == yid).astype(np.uint8)
            if int(m0.sum()) >= 150:
                cands.append((int(m0.sum()), idx_m, yid, id_to_name[yid], m0))
        cands.sort(reverse=True)
        chosen = cands[:3]
        if not chosen:
            continue
        prompt0 = np.stack([c[4] for c in chosen])
        frames = [seq.get_frame_causal(i) for i in range(seq.num_frames)]
        deps = [o["depth_m"] for o in frames]
        raw_p, err = _run_p2p_stream(((o["rgb"], o["depth_m"]) for o in frames), seq.num_frames, K_dex, prompt0, args.deps_root, 1024, 7119, sam_model)
        if err is not None:
            errors.append({"dataset": "DexYCB", "seq": rel, "error": err}); continue
        for oid, (_, idx_m, yid, name, _) in enumerate(chosen):
            if not np.isfinite(raw_p[0, oid]).all():
                continue
            gt0 = np.eye(4, dtype=np.float64); gt0[:3, :4] = pose0_all[idx_m]
            T_align = np.linalg.inv(raw_p[0, oid]) @ gt0
            preds_cam = np.stack([raw_p[f, oid] @ T_align for f in range(seq.num_frames)])
            gts = []
            for f in range(seq.num_frames):
                p34 = np.load(cam_dir / f"labels_{f:06d}.npz")["pose_y"][idx_m]
                if np.isfinite(p34).all() and np.linalg.norm(p34[:, 3]) >= 1e-4:
                    gm = np.eye(4, dtype=np.float64); gm[:3, :4] = p34
                    gts.append(gm)
                else:
                    gts.append(None)
            pts = np.loadtxt(str(models_dir / name / "points.xyz"), dtype=np.float64).reshape(-1, 3)
            ps = _extract_p2p_proposals("DexYCB", f"DexYCB_{rel}", rel, name, K_dex, pts, deps, preds_cam, gts, max_anchors=12)
            proposals.extend(ps)
    print(f"TOTAL REAL P2P P1 PROPOSALS: {len(proposals)} (errors={len(errors)})", flush=True)

    # Strictly disjoint capture-group split (1/3 dev, 2/3 eval)
    all_groups = sorted({p["capture_group"] for p in proposals})
    dev_groups = set(all_groups[::3])
    eval_groups = set(all_groups) - dev_groups
    assert dev_groups.isdisjoint(eval_groups)
    dev_p = [p for p in proposals if p["capture_group"] in dev_groups]
    eval_p = [p for p in proposals if p["capture_group"] in eval_groups]

    fv = FragmentVerifierGPU(max_batch=32, device="cuda")
    fd = _run_verifier(fv, dev_p, delta_m=0.015, delta_post_m=0.018)
    fe = _run_verifier(fv, eval_p, delta_m=0.015, delta_post_m=0.018)

    y_dev = np.array([p["is_fail_sym"] for p in dev_p], dtype=np.float64)
    y_ev = np.array([p["is_fail_sym"] for p in eval_p], dtype=np.float64)
    corr_ev = np.array([p["is_corrupt_5mm"] for p in eval_p], dtype=np.float64)
    bad_ev = np.array([p["is_bad_20mm"] > 0.5 for p in eval_p], dtype=bool)
    ds_ev = np.array([p["dataset"] for p in eval_p])
    grp_ev = [p["capture_group"] for p in eval_p]

    Xd_a1 = np.column_stack([fd["res_med"], fd["res_p75"], fd["res_p90"], fd["inl_5"]])
    Xe_a1 = np.column_stack([fe["res_med"], fe["res_p75"], fe["res_p90"], fe["inl_5"]])
    Xd_a8 = np.column_stack([Xd_a1, fd["pose_m"], fd["patch_m"], fd["worst_sp"], fd["post_m"]])
    Xe_a8 = np.column_stack([Xe_a1, fe["pose_m"], fe["patch_m"], fe["worst_sp"], fe["post_m"]])

    m_a1 = _fit_logistic_l2(Xd_a1, y_dev, l2=2.0)
    m_a8 = _fit_logistic_l2(Xd_a8, y_dev, l2=2.0)
    sc_a1 = _predict_good_prob(Xe_a1, m_a1)
    sc_a8 = _predict_good_prob(Xe_a8, m_a8)

    def _summ(mask: np.ndarray) -> dict:
        ye, ce, be = y_ev[mask], corr_ev[mask], bad_ev[mask]
        s1, s8 = sc_a1[mask], sc_a8[mask]
        r1, a1_m, t1 = _risk_at_cov(s1, ye, 0.70)
        r8, a8_m, t8 = _risk_at_cov(s8, ye, 0.70)
        raw_acc = fe["write_ok"][mask] & fe["post_ok"][mask]
        return {
            "n_eval": int(mask.sum()),
            "P2P_raw_A0": {
                "risk_all_accepted_sym": round(float(ye.mean()), 4),
                "corrupt_5mm_rate": round(float(ce.mean()), 4),
                "bad_fa_rate": round(float(be.mean()), 4),
            },
            "P2P_scalar_A1": {
                "risk70_sym": round(r1, 4), "ties_at_70": t1,
                "corrupt_5mm_matched": round(float(ce[a1_m].mean()), 4),
                "bad_fa_matched": round(float(a1_m[be].mean()), 4) if be.any() else None,
            },
            "P2P_verifier_A8": {
                "risk70_sym": round(r8, 4), "ties_at_70": t8,
                "corrupt_5mm_matched": round(float(ce[a8_m].mean()), 4),
                "bad_fa_matched": round(float(a8_m[be].mean()), 4) if be.any() else None,
                "raw_accept_rate": round(float(raw_acc.mean()), 4),
                "kappa_finite_rate": round(float(fe["kappa_finite"][mask].mean()), 4),
                "post_only_veto_count": int(np.sum(fe["write_ok"][mask] & (~fe["post_ok"][mask]))),
            },
            "rel_risk70_cut_A8_vs_A0_pct": round((1.0 - r8 / max(1e-9, float(ye.mean()))) * 100.0, 2),
            "rel_risk70_cut_A8_vs_A1_pct": round((1.0 - r8 / max(1e-9, r1)) * 100.0, 2),
        }

    all_mask = np.ones(len(eval_p), dtype=bool)
    pooled_s = _summ(all_mask)
    per_ds = {ds: _summ(ds_ev == ds) for ds in ("EOAT", "YMT", "HOPE", "DexYCB") if (ds_ev == ds).any()}

    # Paired capture-group bootstrap (A8 vs A1, A8 vs A0) on pooled eval
    _, a1_acc_all, _ = _risk_at_cov(sc_a1, y_ev, 0.70)
    _, a8_acc_all, _ = _risk_at_cov(sc_a8, y_ev, 0.70)
    g_a8_vs_a1, g_a8_vs_a0, g_a8_vs_a1_c5 = {}, {}, {}
    for g in sorted(eval_groups):
        idx = np.array([i for i, gg in enumerate(grp_ev) if gg == g])
        e8 = float(y_ev[idx][a8_acc_all[idx]].mean()) if a8_acc_all[idx].any() else 0.0
        e1 = float(y_ev[idx][a1_acc_all[idx]].mean()) if a1_acc_all[idx].any() else 0.0
        e0 = float(y_ev[idx].mean())
        c8 = float(corr_ev[idx][a8_acc_all[idx]].mean()) if a8_acc_all[idx].any() else 0.0
        c1 = float(corr_ev[idx][a1_acc_all[idx]].mean()) if a1_acc_all[idx].any() else 0.0
        g_a8_vs_a1[g] = e8 - e1
        g_a8_vs_a0[g] = e8 - e0
        g_a8_vs_a1_c5[g] = c8 - c1

    out = {
        "protocol": "Sprint 8.1 cross-tracker plug-in verification of REAL Point2Pose P1 trajectories (zero post-t0 GT, disjoint capture-group dev/eval, delta_m=0.015, delta_post_m=0.018)",
        "n_total_proposals": len(proposals),
        "n_dev_groups": len(dev_groups), "n_dev_proposals": len(dev_p),
        "n_eval_groups": len(eval_groups), "n_eval_proposals": len(eval_p),
        "errors": errors,
        "pooled": pooled_s,
        "per_dataset": per_ds,
        "paired_bootstrap_10k_finite_p": {
            "A8_vs_A1_fail_sym_matched": _paired_boot(g_a8_vs_a1),
            "A8_vs_A0_fail_sym": _paired_boot(g_a8_vs_a0),
            "A8_vs_A1_corrupt_5mm_matched": _paired_boot(g_a8_vs_a1_c5),
        },
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("POOLED:", json.dumps(pooled_s, indent=2), flush=True)
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
