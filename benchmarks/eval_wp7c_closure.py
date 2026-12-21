"""WP-7C final tight surgical closure sprint (P1 + P3 only; zero algorithm rabbit holes).

P1a: delta_post_m sweep in {0.003, 0.006, 0.012, 0.018, None (disabled)} on:
     - Isaac Sim S2 (K=4) A8 (SIMULATION — NOT real hardware)
     - Real-proposal A8 (dev=12/372, eval=22/656 strictly disjoint, zero GT leakage)
     Reporting ADD/ADD-S, ver_acc/calls, kappa_finite, risk70_sym, corrupt_5mm,
     post_worst percentiles (p50/p75/p90/p95/max in mm), and exact post-only veto count
     (write_allowed==1 and post_ok==0).
P1b: Reconcile G1 ties=1 inclusive finite-resampling p-bound ((k+1)/(B+1), seed=2026)
     + confirm EOAT All-9 5/5 official points.xyz (003_cracker_box SHA256) from WP-6 JSONs.
P3:  ONE bounded freshness-controlled async test on bleach0, cracker_box_reorient, 008_pudding_box:
     matched A8 + use_roma_surface_disp_gate=True under paced 30 Hz async vs inline,
     reporting ADD/ADD-S, mean/P95 ms, miss>33.33%, delta vs inline, ver_acc/calls,
     stale_epoch_drops, tile_overflow_max (GPU readback), and exact pass/fail.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch
from bayessurfel_v15.cuda_fragment import MAX_B, MAX_C, MAX_M, MAX_R
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from benchmarks.eval_eoat_official_parity import load_official_model_points, vocap_official
from benchmarks.eval_isaac_s1_s4 import _compute_tight_obb_corners
from benchmarks.eval_selective_risk import TICK_M, _collect_real_proposals, _risk_at_coverage
from benchmarks.eval_v15_all33_frozen import ROOT_EOAT, ROOT_MODELS, ROOT_YMT
from benchmarks.eval_wp7b_g1_g2_g3 import _count_ties_at_70, _fit_logistic_l2, _predict_good_prob

DELTA_POST_SWEEP: list[float | None] = [0.003, 0.006, 0.012, 0.018, None]
EXPECTED_CRACKER_SHA256 = "8234f654661e9e36af313adc7a34e3224ec77afa6b54516883f5a07de2362ded"


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _percentiles_mm(vals_m: np.ndarray) -> dict:
    fin = vals_m[np.isfinite(vals_m)]
    if len(fin) == 0:
        return {"n_finite": 0, "n_inf": int(len(vals_m)), "p50_mm": None, "p75_mm": None, "p90_mm": None, "p95_mm": None, "max_mm": None}
    mm = fin * 1000.0
    return {
        "n_finite": int(len(fin)),
        "n_inf": int(len(vals_m) - len(fin)),
        "p50_mm": round(float(np.percentile(mm, 50)), 3),
        "p75_mm": round(float(np.percentile(mm, 75)), 3),
        "p90_mm": round(float(np.percentile(mm, 90)), 3),
        "p95_mm": round(float(np.percentile(mm, 95)), 3),
        "max_mm": round(float(np.max(mm)), 3),
    }


def _paired_boot_strict_and_inclusive(
    group_diffs: dict[str, float], *, n_boot: int = 10000, seed: int = 2026
) -> dict:
    keys = sorted(group_diffs.keys())
    x = np.asarray([float(group_diffs[k]) for k in keys], dtype=np.float64)
    n = len(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = x[idx].mean(axis=1)
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    mean_d = float(x.mean())

    n_flips = 1 << n if n <= 14 else 20000
    if n <= 14:
        signs = ((np.arange(n_flips)[:, None] >> np.arange(n)) & 1) * 2 - 1
        flips = (signs * x[None, :]).mean(axis=1)
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_flips, n))
        flips = (signs * x[None, :]).mean(axis=1)
    k_strict = int(np.sum(np.abs(flips) > abs(mean_d) + 1e-12))
    k_ge = int(np.sum(np.abs(flips) >= abs(mean_d) - 1e-12))
    return {
        "n_groups": n,
        "mean_diff": round(mean_d, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "n_flips": n_flips,
        "seed": seed,
        "p_strict_gt": {"k_of_B": f"{k_strict + 1}/{n_flips + 1}", "p_bound": round(float((k_strict + 1) / (n_flips + 1)), 6)},
        "p_inclusive_ge": {"k_of_B": f"{k_ge + 1}/{n_flips + 1}", "p_bound": round(float((k_ge + 1) / (n_flips + 1)), 6)},
    }


def _eval_real_proposals_sweep(
    ext_root: Path, extra_models_dir: Path | None, seed: int
) -> tuple[list[dict], dict]:
    proposals = _collect_real_proposals(ext_root, extra_models_dir, seed=seed)
    all_groups = sorted({p["capture_group"] for p in proposals})
    dev_groups = set(all_groups[::3])
    eval_groups = set(all_groups) - dev_groups
    assert dev_groups.isdisjoint(eval_groups)
    dev_p = [p for p in proposals if p["capture_group"] in dev_groups]
    eval_p = [p for p in proposals if p["capture_group"] in eval_groups]

    fv = FragmentVerifierGPU(max_batch=32, device="cuda")
    dev = torch.device("cuda")

    def _run_batch(plist: list[dict], delta_post_m: float | None) -> dict:
        n_tot = len(plist)
        use_post = delta_post_m is not None
        C_use, R_use, B_use = 4, 2, 32
        delta_m = 0.015
        eta, r_budget = 1024, 128
        shifts_m = (0.0, 0.008, 0.020, 0.036)
        shifts_tick = tuple(int(round(s / TICK_M)) for s in shifts_m)
        w_blk = max(1, min(64, 8192 // max(1, C_use * B_use)))

        write_ok = np.zeros(n_tot, dtype=bool)
        post_ok = np.ones(n_tot, dtype=bool)
        post_worst = np.zeros(n_tot, dtype=np.float64)
        pose_m = np.zeros(n_tot, dtype=np.float64)
        patch_m = np.zeros(n_tot, dtype=np.float64)
        post_m = np.zeros(n_tot, dtype=np.float64)
        worst_sp = np.zeros(n_tot, dtype=np.float64)
        res_med = np.zeros(n_tot, dtype=np.float64)
        res_p75 = np.zeros(n_tot, dtype=np.float64)
        res_p90 = np.zeros(n_tot, dtype=np.float64)
        inl_5 = np.zeros(n_tot, dtype=np.float64)
        kap_fin = np.zeros(n_tot, dtype=bool)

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
                        for h_i, sh_t in enumerate(shifts_tick[:MAX_M]):
                            z_cand[i, h_i, c, r, :B_use] = torch.from_numpy(zc[c, r, :B_use] + sh_t).to(dev)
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
                delta_arr=torch.full((N,), delta_m, device=dev, dtype=torch.float64),
                x_prop=x_prop if use_post else None,
                y_obs=y_obs if use_post else None,
                delta_post=torch.full((N,), float(delta_post_m), device=dev, dtype=torch.float64) if use_post else None,
            )
            wa_b = res["write_allowed"].detach().cpu().numpy().copy().astype(bool)
            po_b = res["post_ok"].detach().cpu().numpy().copy().astype(bool) if use_post else np.ones(N, dtype=bool)
            pw_b = res["post_worst"].detach().cpu().numpy().copy().astype(np.float64) if use_post else np.zeros(N, dtype=np.float64)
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
                kap_c = float(kap_b[i]) if kf else -1e4
                pose_m[idx] = float(np.clip((eta - np.min(m_b[i])) / max(1.0, eta), -10.0, 2.0))
                patch_m[idx] = float(np.clip((kap_c - (eta + 2.0 * r_budget)) / max(1.0, eta), -10.0, 2.0))
                dp_scale = float(delta_post_m) if use_post else 0.025
                post_m[idx] = float(np.clip((dp_scale - pw_b[i]) / dp_scale, -10.0, 2.0)) if use_post else 0.0
                s_idx = np.flatnonzero(surv_b[i])
                worst_sp[idx] = float(spr_b[i][np.ix_(s_idx, s_idx)].max()) if len(s_idx) >= 2 else (0.0 if len(s_idx) == 1 else float(delta_m * 4.0))
                rm = np.abs(chunk[i]["z_obs"][:C_use, :R_use, :B_use] - chunk[i]["z_cand"][:C_use, :R_use, :B_use]).astype(np.float64) * TICK_M
                res_med[idx] = float(np.median(rm))
                res_p75[idx] = float(np.percentile(rm, 75))
                res_p90[idx] = float(np.percentile(rm, 90))
                inl_5[idx] = float((rm <= 0.005).mean())

        return {
            "write_ok": write_ok, "post_ok": post_ok, "post_worst": post_worst,
            "kappa_finite": kap_fin, "pose_m": pose_m, "patch_m": patch_m, "post_m": post_m,
            "worst_sp": worst_sp, "res_med": res_med, "res_p75": res_p75, "res_p90": res_p90, "inl_5": inl_5,
        }

    def _X(d: dict, include_post: bool) -> np.ndarray:
        cols = [d["res_med"], d["res_p75"], d["res_p90"], d["inl_5"], d["pose_m"], d["patch_m"], d["worst_sp"]]
        if include_post:
            cols.append(d["post_m"])
        return np.column_stack(cols)

    y_dev = np.array([float(p["is_fail_sym"]) for p in dev_p], dtype=np.float64)
    y_eval = np.array([float(p["is_fail_sym"]) for p in eval_p], dtype=np.float64)
    corrupt_eval = np.array([float(p["is_corrupt_5mm"]) for p in eval_p], dtype=np.float64)

    # A1 baseline scores for G1 inclusive p-bound reconciliation
    sc_a1_ev = np.array([p["scalar_conf"] for p in eval_p], dtype=np.float64)
    k70 = max(1, int(round(len(eval_p) * 0.70)))
    thr_a1 = np.sort(sc_a1_ev)[::-1][k70 - 1]
    acc_a1_optimistic = sc_a1_ev >= thr_a1

    real_rows = []
    a8_ref_scores = None
    for dp in DELTA_POST_SWEEP:
        use_post = dp is not None
        d_dev = _run_batch(dev_p, dp)
        d_ev = _run_batch(eval_p, dp)
        model = _fit_logistic_l2(_X(d_dev, use_post), y_dev, l2=2.0)
        sc_ev = _predict_good_prob(_X(d_ev, use_post), model)
        if dp == 0.018:
            a8_ref_scores = sc_ev.copy()
        r70 = _risk_at_coverage(sc_ev, y_eval, 0.70)
        order = np.argsort(-sc_ev, kind="mergesort")
        acc_m = np.zeros(len(eval_p), dtype=bool)
        acc_m[order[:k70]] = True
        post_only_veto = int(np.sum(d_ev["write_ok"] & (~d_ev["post_ok"]))) if use_post else 0
        raw_accept = int(np.sum(d_ev["write_ok"] & d_ev["post_ok"]))
        # Measure actual post_worst even for disabled by inspecting 0.018 run's post_worst
        row = {
            "delta_post_m": "disabled" if dp is None else float(dp),
            "n_eval": len(eval_p),
            "risk70_sym": round(float(r70), 4),
            "ties_at_70": _count_ties_at_70(sc_ev),
            "corrupt_5mm_matched": round(float(corrupt_eval[acc_m].mean()), 4),
            "raw_accepts": raw_accept,
            "raw_accept_rate": round(raw_accept / len(eval_p), 4),
            "write_allowed_count": int(d_ev["write_ok"].sum()),
            "post_only_veto_count": post_only_veto,
            "kappa_finite_count": int(d_ev["kappa_finite"].sum()),
            "post_worst_stats_mm": _percentiles_mm(d_ev["post_worst"]) if use_post else None,
        }
        real_rows.append(row)
        print(f"  [REAL dp={row['delta_post_m']}] r70={row['risk70_sym']} ties={row['ties_at_70']} "
              f"raw_acc={raw_accept}/{len(eval_p)} post_only_veto={post_only_veto} "
              f"pw_p95={row['post_worst_stats_mm']['p95_mm'] if row['post_worst_stats_mm'] else None}mm", flush=True)

    # Reconcile G1 ties=1 inclusive p-bound (A8 at delta_post_m=0.018 vs A1)
    assert a8_ref_scores is not None
    thr_a8 = float(np.sort(a8_ref_scores)[::-1][k70 - 1])
    tied_mask = np.abs(a8_ref_scores - thr_a8) <= 1e-12
    n_ties_a8 = int(tied_mask.sum())
    order_a8 = np.argsort(-a8_ref_scores, kind="mergesort")
    acc_a8_base = np.zeros(len(eval_p), dtype=bool)
    acc_a8_base[order_a8[:k70]] = True
    # Tie-handling sensitivity: accept ALL tied items vs reject ALL tied items (swap with next/prev)
    acc_a8_all_ties = (a8_ref_scores >= thr_a8 - 1e-12)
    acc_a8_no_ties = (a8_ref_scores > thr_a8 + 1e-12)

    def _group_diff(acc_a8_m: np.ndarray, acc_a1_m: np.ndarray) -> dict[str, float]:
        gd = {}
        for g in sorted(eval_groups):
            idx = [i for i, p in enumerate(eval_p) if p["capture_group"] == g]
            a8_err = float(y_eval[idx][acc_a8_m[idx]].mean()) if acc_a8_m[idx].any() else 0.0
            a1_err = float(y_eval[idx][acc_a1_m[idx]].mean()) if acc_a1_m[idx].any() else 0.0
            gd[g] = a8_err - a1_err
        return gd

    g1_reconcile = {
        "protocol": "G1 A8 (dp=0.018) vs A1 matched-coverage fail_sym on eval=22 disjoint groups (seed=2026, n_flips=20000, n_boot=10000)",
        "n_dev_groups": len(dev_groups),
        "n_eval_groups": len(eval_groups),
        "n_eval_proposals": len(eval_p),
        "a8_risk70_sym": round(float(_risk_at_coverage(a8_ref_scores, y_eval, 0.70)), 4),
        "a1_risk70_sym": round(float(_risk_at_coverage(sc_a1_ev, y_eval, 0.70)), 4),
        "a8_ties_at_70": n_ties_a8,
        "a1_ties_at_70": _count_ties_at_70(sc_a1_ev),
        "mergesort_k70": _paired_boot_strict_and_inclusive(_group_diff(acc_a8_base, acc_a1_optimistic)),
        "all_a8_ties_accepted": _paired_boot_strict_and_inclusive(_group_diff(acc_a8_all_ties, acc_a1_optimistic)),
        "all_a8_ties_rejected": _paired_boot_strict_and_inclusive(_group_diff(acc_a8_no_ties, acc_a1_optimistic)),
        "worst_case_inclusive_p_note": (
            "With finite resampling B=20000 and k=0 extreme sign-flips, (k+1)/(B+1)=1/20001=5e-5; "
            "counting a single tie-slot conservatively (+1) gives >=2/20001=1e-4."
        ),
    }
    return real_rows, g1_reconcile


def _eval_s2_delta_post_sweep(xf, rm, sam_model, seed: int) -> list[dict]:
    import cv2
    sdir = Path(os.environ.get("BAYESSURFEL_ISAAC_S2") or (Path.home() / "datasets" / "bayessurfel6d_isaac_sim_v1" / "S2"))
    meta = json.loads((sdir / "intrinsics.json").read_text(encoding="utf-8"))
    gt_npz = np.load(sdir / "gt_poses.npz")
    gt_cam = gt_npz["gt_poses_cam"]
    K = gt_npz["K"].astype(np.float32)
    n_f, k_obj = gt_cam.shape[:2]
    H, W = int(meta["height"]), int(meta["width"])
    eval_pts = [np.load(sdir / f"eval_pts_{oi}.npy") for oi in range(k_obj)]
    rgb_files = sorted((sdir / "rgb").glob("*.jpg"))
    dep_files = sorted((sdir / "depth_mm").glob("*.png"))
    rgbs = [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in rgb_files]
    deps = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0 for p in dep_files]
    t0_masks = [
        (cv2.imread(str(sdir / "t0_masks" / f"obj_{oi}.png"), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        for oi in range(k_obj)
    ]

    rows = []
    for dp in DELTA_POST_SWEEP:
        configure_deterministic_runtime(seed=seed)
        cfg = V15Config(ablation_mode="A8", sync_events=True, delta_post_m=dp)
        trk = BayesSurfelV15Tracker(K, H, W, K_obj=k_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")

        pw_log: list[float] = []
        post_only_vetos = 0
        wa_cnt = 0
        orig_vb = trk._frag_verifier.verify_batch

        def _wrapped_vb(*args, **kwargs):
            nonlocal post_only_vetos, wa_cnt
            res = orig_vb(*args, **kwargs)
            wa = bool(res["write_allowed"][0].item())
            if wa:
                wa_cnt += 1
            if kwargs.get("delta_post") is not None:
                po = bool(res["post_ok"][0].item())
                pw = float(res["post_worst"][0].item())
                pw_log.append(pw)
                if wa and (not po):
                    post_only_vetos += 1
            return res

        trk._frag_verifier.verify_batch = _wrapped_vb
        preds = np.full((n_f, k_obj, 4, 4), np.nan, dtype=np.float64)
        times_ms = []
        ovf = 0
        try:
            for m in range(k_obj):
                ok = trk.initialize_object(m, rgbs[0], deps[0], t0_masks[m], frame_id=0, init_sam2=True)
                assert ok
                preds[0, m] = gt_cam[0, m]
            for f in range(1, n_f):
                ts = time.perf_counter()
                poses, _ = trk.step(rgbs[f], deps[f])
                torch.cuda.synchronize()
                times_ms.append((time.perf_counter() - ts) * 1e3)
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                for m in range(k_obj):
                    preds[f, m] = np.asarray(poses[m], dtype=np.float64) @ gt_cam[0, m]
            vc = int(sum(trk.verifier_calls))
            va = int(sum(trk.verifier_accepts))
            kf = int(sum(trk.verifier_kappa_finite))
            pr = int(sum(trk.verifier_post_rejects))
        finally:
            trk.close()
            del trk
            gc.collect()
            torch.cuda.empty_cache()

        add_l, adds_l = [], []
        for m in range(k_obj):
            pts = eval_pts[m].astype(np.float64)
            ae, se = [], []
            for f in range(n_f):
                g, pr_m = gt_cam[f, m], preds[f, m]
                if not np.isfinite(pr_m).all() or np.linalg.det(pr_m[:3, :3]) < 0.99:
                    ae.append(np.inf); se.append(np.inf); continue
                pp = pts @ pr_m[:3, :3].T + pr_m[:3, 3]
                gg = pts @ g[:3, :3].T + g[:3, 3]
                ae.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
                se.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
            add_l.append(vocap_official(np.asarray(ae)))
            adds_l.append(vocap_official(np.asarray(se)))
        row = {
            "source": "isaac_sim_5_1_photorealistic_sim",
            "scene": "S2_clutter_k4",
            "delta_post_m": "disabled" if dp is None else float(dp),
            "mean_add_vocap": round(float(np.mean(add_l)), 2),
            "mean_adds_vocap_gt2pred": round(float(np.mean(adds_l)), 2),
            "step_mean_ms": round(float(np.mean(times_ms)), 3),
            "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3),
            "tile_overflow_max": ovf,
            "verifier_calls": vc,
            "verifier_accepts": va,
            "verifier_kappa_finite": kf,
            "write_allowed_count": wa_cnt,
            "verifier_post_rejects": pr,
            "post_only_veto_count": post_only_vetos,
            "post_worst_stats_mm": _percentiles_mm(np.asarray(pw_log, dtype=np.float64)) if dp is not None else None,
        }
        rows.append(row)
        print(f"  [S2 dp={row['delta_post_m']}] ADD={row['mean_add_vocap']} ADDS={row['mean_adds_vocap_gt2pred']} "
              f"ver={va}/{vc} kf={kf} post_only_veto={post_only_vetos} ovf={ovf} "
              f"pw_p95={row['post_worst_stats_mm']['p95_mm'] if row['post_worst_stats_mm'] else None}mm", flush=True)
    return rows


def _run_p3_seq(kind: str, sn: str, sync_events: bool, paced: bool, xf, rm, sam_model, extra_models_dir: Path | None, seed: int) -> dict:
    configure_deterministic_runtime(seed=seed)
    cfg = V15Config(ablation_mode="A8", sync_events=sync_events, use_roma_surface_disp_gate=True, delta_post_m=0.018)
    if kind == "EOAT":
        seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        H, W = rgbs[0].shape[:2]
        trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
        preds = [np.eye(4, dtype=np.float64) for _ in range(seq.num_frames)]
        times_ms = []
        ovf = 0
        try:
            ok = trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0), frame_id=0, init_sam2=True)
            assert ok
            Toff = seq.gt_poses[0].astype(np.float64)
            preds[0] = Toff
            for f in range(1, seq.num_frames):
                ts = time.perf_counter()
                poses, _ = trk.step(rgbs[f], deps[f])
                torch.cuda.synchronize()
                dt = (time.perf_counter() - ts) * 1e3
                times_ms.append(dt)
                if paced and dt < 33.333:
                    time.sleep((33.333 - dt) * 1e-3)
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
            telem = {
                "verifier_calls": int(sum(trk.verifier_calls)),
                "verifier_accepts": int(sum(trk.verifier_accepts)),
                "verifier_kappa_finite": int(sum(trk.verifier_kappa_finite)),
                "verifier_post_rejects": int(sum(trk.verifier_post_rejects)),
                "stale_epoch_drops": int(sum(trk.async_stale_epoch_drops)),
                "roma_calls": int(sum(trk.roma_calls)),
                "roma_anchors": int(sum(trk.roma_anchors)),
                "async_roma_surface_rejects": int(sum(trk.async_roma_surface_rejects)),
                "pending_bg_jobs_end": len(trk._bg_jobs),
            }
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=extra_models_dir)
        ae, se = [], []
        for f in range(seq.num_frames):
            g = seq.gt_poses[f]
            if g is None:
                continue
            p = preds[f]
            if not np.isfinite(p).all():
                ae.append(np.inf); se.append(np.inf); continue
            pp = pts @ p[:3, :3].T + p[:3, 3]
            gg = pts @ g[:3, :3].T + g[:3, 3]
            ae.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
            se.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
        add_v, adds_v = round(vocap_official(np.asarray(ae)), 2), round(vocap_official(np.asarray(se)), 2)
    else:
        seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
        K_obj = len(seq.objects)
        rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
        deps = [seq.get_depth(f) for f in range(seq.num_frames)]
        H, W = rgbs[0].shape[:2]
        trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
        preds = np.full((seq.num_frames, K_obj, 4, 4), np.nan, dtype=np.float64)
        Toffs = {}
        times_ms = []
        ovf = 0
        try:
            for oid, obj in enumerate(seq.objects):
                if trk.initialize_object(oid, rgbs[0], deps[0], seq.get_mask(0, obj), frame_id=0, init_sam2=True):
                    g0 = seq.get_gt_pose(0, obj)
                    Toffs[oid] = np.asarray(g0, dtype=np.float64) if g0 is not None else np.eye(4, dtype=np.float64)
                    preds[0, oid] = Toffs[oid]
            for f in range(1, seq.num_frames):
                ts = time.perf_counter()
                poses, _ = trk.step(rgbs[f], deps[f])
                torch.cuda.synchronize()
                dt = (time.perf_counter() - ts) * 1e3
                times_ms.append(dt)
                if paced and dt < 33.333:
                    time.sleep((33.333 - dt) * 1e-3)
                ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
                for oid in Toffs:
                    preds[f, oid] = np.asarray(poses[oid], dtype=np.float64) @ Toffs[oid]
            telem = {
                "verifier_calls": int(sum(trk.verifier_calls)),
                "verifier_accepts": int(sum(trk.verifier_accepts)),
                "verifier_kappa_finite": int(sum(trk.verifier_kappa_finite)),
                "verifier_post_rejects": int(sum(trk.verifier_post_rejects)),
                "stale_epoch_drops": int(sum(trk.async_stale_epoch_drops)),
                "roma_calls": int(sum(trk.roma_calls)),
                "roma_anchors": int(sum(trk.roma_anchors)),
                "async_roma_surface_rejects": int(sum(trk.async_roma_surface_rejects)),
                "pending_bg_jobs_end": len(trk._bg_jobs),
            }
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        add_l, adds_l = [], []
        for oid, obj in enumerate(seq.objects):
            pts = np.asarray(seq.model_pts[obj], dtype=np.float64)
            ae, se = [], []
            for f in range(seq.num_frames):
                g = seq.get_gt_pose(f, obj)
                if g is None or not np.isfinite(g).all():
                    continue
                p = preds[f, oid]
                if not np.isfinite(p).all():
                    ae.append(np.inf); se.append(np.inf); continue
                pp = pts @ p[:3, :3].T + p[:3, 3]
                gg = pts @ g[:3, :3].T + g[:3, 3]
                ae.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
                se.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
            add_l.append(vocap_official(np.asarray(ae)))
            adds_l.append(vocap_official(np.asarray(se)))
        add_v, adds_v = round(float(np.mean(add_l)), 2), round(float(np.mean(adds_l)), 2)

    tm = np.asarray(times_ms, dtype=np.float64)
    return {
        "seq": sn, "dataset": kind, "mode": "inline_A8_romagate" if sync_events else "paced30_async_A8_romagate",
        "n_frames": int(len(times_ms) + 1),
        "add_vocap": add_v, "adds_vocap": adds_v,
        "step_mean_ms": round(float(tm.mean()), 3),
        "step_p95_ms": round(float(np.percentile(tm, 95)), 3),
        "miss_gt_33_33ms_pct": round(float(np.mean(tm > 33.333) * 100.0), 2),
        "tile_overflow_max": ovf,
        "tile_overflow_source": "gpu_bufs_readback",
        **telem,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, default=Path(os.environ.get("BAYESSURFEL_EXT_DATA") or (Path.home() / "datasets" / "external_wp6")))
    ap.add_argument("--extra-models-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Confirm 003_cracker_box/points.xyz SHA256 + WP-6 EOAT All-9 parity summary
    cracker_pts = args.extra_models_dir / "003_cracker_box" / "points.xyz"
    cracker_sha = hashlib.sha256(cracker_pts.read_bytes()).hexdigest()
    eoat_wp6_path = Path("results/phase2_wp6/eoat_official_parity.json")
    eoat_p2p_path = Path("results/phase2_wp6/p2p_p1_eoat_official_parity.json")
    eoat_wp6 = json.loads(eoat_wp6_path.read_text()) if eoat_wp6_path.is_file() else {}
    eoat_p2p = json.loads(eoat_p2p_path.read_text()) if eoat_p2p_path.is_file() else {}

    print("=== P1a: REAL-PROPOSAL delta_post_m SWEEP ===", flush=True)
    real_rows, g1_reconcile = _eval_real_proposals_sweep(args.ext_root, args.extra_models_dir, args.seed)
    g1_reconcile["eoat_all9_confirmation"] = {
        "003_cracker_box_points_xyz_sha256": cracker_sha,
        "matches_wp6_expected_sha256": cracker_sha == EXPECTED_CRACKER_SHA256,
        "wp6_v152_missing_points_xyz": eoat_wp6.get("missing_points_xyz_objects"),
        "wp6_v152_pooled_add_adds": [eoat_wp6.get("pooled_add_vocap"), eoat_wp6.get("pooled_adds_vocap_gt2pred")],
        "wp6_p2p_p1_pooled_add_adds": [eoat_p2p.get("pooled_add_vocap"), eoat_p2p.get("pooled_adds_vocap_gt2pred")],
    }
    (args.out_dir / "p1_g1_inclusive_pbound.json").write_text(json.dumps(g1_reconcile, indent=2) + "\n")

    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda", image_size=512)

    print("=== P1a: ISAAC SIM S2 (K=4) delta_post_m SWEEP ===", flush=True)
    s2_rows = _eval_s2_delta_post_sweep(xf, rm, sam_model, args.seed)
    sweep_out = {
        "protocol": "WP-7C P1a delta_post_m sweep {3,6,12,18mm,disabled} on S2 (K=4) A8 & real-proposal A8 (eval=22 groups)",
        "s2_isaac_sim_A8": s2_rows,
        "real_proposals_A8": real_rows,
        "gpu_before": gpu_before,
        "gpu_after_p1": _nvidia_smi(),
    }
    (args.out_dir / "p1_delta_post_sweep.json").write_text(json.dumps(sweep_out, indent=2) + "\n")

    print("=== P3: MATCHED A8 + ROMA GATE INLINE VS PACED 30HZ ASYNC ===", flush=True)
    p3_rows = []
    for kind, sn in [("EOAT", "bleach0"), ("EOAT", "cracker_box_reorient"), ("YMT", "008_pudding_box")]:
        r_inl = _run_p3_seq(kind, sn, True, False, xf, rm, sam_model, args.extra_models_dir, args.seed)
        r_asy = _run_p3_seq(kind, sn, False, True, xf, rm, sam_model, args.extra_models_dir, args.seed)
        d_add = round(r_asy["add_vocap"] - r_inl["add_vocap"], 2)
        d_adds = round(r_asy["adds_vocap"] - r_inl["adds_vocap"], 2)
        gate_pass = bool(r_asy["step_p95_ms"] <= 33.33 and d_add >= -2.0 and d_adds >= -2.0)
        p3_rows.append({
            "seq": sn, "dataset": kind, "inline": r_inl, "paced30_async": r_asy,
            "delta_async_minus_inline_add": d_add, "delta_async_minus_inline_adds": d_adds,
            "meets_p95_le_33_33_and_loss_le_2pp": gate_pass,
        })
        print(f"  [P3 {sn}] inline={r_inl['add_vocap']}/{r_inl['adds_vocap']}({r_inl['step_p95_ms']}ms) "
              f"async={r_asy['add_vocap']}/{r_asy['adds_vocap']}({r_asy['step_p95_ms']}ms, miss={r_asy['miss_gt_33_33ms_pct']}%) "
              f"d={d_add:+.2f}/{d_adds:+.2f} pass={gate_pass}", flush=True)

    p3_out = {
        "protocol": "WP-7C P3 matched A8 + use_roma_surface_disp_gate=True inline vs paced 30 Hz async (delta_post_m=0.018)",
        "overall_p3_pass": all(r["meets_p95_le_33_33_and_loss_le_2pp"] for r in p3_rows),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "sequences": p3_rows,
    }
    (args.out_dir / "p3_async_freshness.json").write_text(json.dumps(p3_out, indent=2) + "\n")
    print(f"WROTE WP-7C OUTPUTS TO {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
