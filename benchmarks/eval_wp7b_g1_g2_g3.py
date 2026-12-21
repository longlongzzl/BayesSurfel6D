"""WP-7B: Fixed G2 within-class duplication invariance + matched-coverage A4 vs A3
+ G1/G3 continuous margin logistic ranking (incl. HOPE-Video external transfer!).

Reports finite-resampling p-bounds (k+1)/(B+1) — NEVER literal p=0.0.
Zero GT pose leakage into FragmentVerifierGPU or dev-fitted logistic rankers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel_v15.cuda_fragment import MAX_B, MAX_C, MAX_M, MAX_R
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU
from benchmarks.eval_selective_risk import TICK_M, _collect_real_proposals, _risk_at_coverage


def _paired_bootstrap_finite(group_diffs: dict[str, float], *, n_boot: int = 10000, seed: int = 2026) -> dict:
    """Finite-resampling paired capture-group bootstrap with (k+1)/(B+1) p-bound."""
    keys = sorted(group_diffs.keys())
    x = np.asarray([float(group_diffs[k]) for k in keys], dtype=np.float64)
    n = len(x)
    if n == 0:
        return {"n_groups": 0, "mean_diff": None, "ci_low": None, "ci_high": None, "p_bound_two_sided": None}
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
    k = int(np.sum(np.abs(flips) >= abs(mean_d) - 1e-12))
    p_bound = float((k + 1) / (n_flips + 1))
    return {
        "n_groups": n,
        "mean_diff": round(mean_d, 6),
        "ci_low": round(lo, 6),
        "ci_high": round(hi, 6),
        "p_bound_two_sided": round(p_bound, 6),
        "p_k_of_B": f"{k + 1}/{n_flips + 1}",
        "n_boot": n_boot,
        "seed": seed,
    }


def _fit_logistic_l2(X: np.ndarray, y: np.ndarray, l2: float = 1.0) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit L2-regularized logistic regression (returns w, b, mean, std) predicting P(is_fail_sym)."""
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-6)
    Xn = (X - mu) / sd

    def _loss(params):
        w, b = params[:-1], params[-1]
        z = np.clip(Xn @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        nll = -np.mean(y * np.log(np.maximum(p, 1e-12)) + (1.0 - y) * np.log(np.maximum(1.0 - p, 1e-12)))
        return float(nll + 0.5 * l2 * np.sum(w * w) / max(1, len(y)))

    res = minimize(_loss, np.zeros(Xn.shape[1] + 1), method="BFGS")
    return res.x[:-1], float(res.x[-1]), mu, sd


def _predict_good_prob(X: np.ndarray, model: tuple[np.ndarray, float, np.ndarray, np.ndarray]) -> np.ndarray:
    w, b, mu, sd = model
    Xn = (X - mu) / sd
    z = np.clip(Xn @ w + b, -30.0, 30.0)
    p_fail = 1.0 / (1.0 + np.exp(-z))
    return 1.0 - p_fail


def _run_verifier_features(
    fv: FragmentVerifierGPU,
    proposals: list[dict],
    *,
    C: int,
    R: int,
    delta_m: float,
    use_post: bool,
    eta: int = 1024,
    r_budget: int = 128,
    zero_class0_rep1: bool = False,
    dup_class0_rep0_to_rep1: bool = False,
    flatten_repeats_as_classes: bool = False,
) -> dict[str, np.ndarray]:
    """Run real FragmentVerifierGPU and CLONE outputs before next call.

    Returns continuous features for ranking (pose_margin, patch_margin, post_margin, res_med, support, write_allowed, post_ok).
    """
    N_all = len(proposals)
    write_ok = np.zeros(N_all, dtype=bool)
    post_ok = np.ones(N_all, dtype=bool)
    pose_margin = np.zeros(N_all, dtype=np.float64)
    patch_margin = np.zeros(N_all, dtype=np.float64)
    post_margin = np.zeros(N_all, dtype=np.float64)
    res_med_arr = np.zeros(N_all, dtype=np.float64)
    res_p75_arr = np.zeros(N_all, dtype=np.float64)
    res_p90_arr = np.zeros(N_all, dtype=np.float64)
    inlier_5mm_arr = np.zeros(N_all, dtype=np.float64)
    kappa_arr = np.zeros(N_all, dtype=np.float64)
    worst_spread_arr = np.zeros(N_all, dtype=np.float64)

    dev = "cuda"
    bs = 32
    shifts_tick = (0, 16, 40, 80)  # 0 / 4 / 10 / 20 mm rigid neighborhood around T_cand
    shifts_m = (0.0, 0.004, 0.010, 0.020)
    B_use = min(MAX_B, 32)
    C_use = min(MAX_C, C * R) if flatten_repeats_as_classes else min(MAX_C, C)
    R_use = 1 if flatten_repeats_as_classes else min(MAX_R, R)
    # Fixed w_blk independent of dup control!
    w_blk = max(1, min(64, 8192 // max(1, C_use * B_use)))

    for start in range(0, N_all, bs):
        chunk = proposals[start : start + bs]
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
                    if flatten_repeats_as_classes:
                        src_c = c // max(1, R)
                        src_r = c % max(1, R)
                    elif dup_class0_rep0_to_rep1 and c == 0 and r == 1:
                        src_c, src_r = 0, 0
                    else:
                        src_c, src_r = c % zo.shape[0], r % zo.shape[1]
                    z_obs[i, c, r, :B_use] = torch.from_numpy(zo[src_c, src_r, :B_use]).to(dev)
                    if zero_class0_rep1 and c == 0 and r == 1:
                        weights[i, c, r, :B_use] = 0
                    else:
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
        # CLONE immediately to avoid aliasing internal verifier scratch buffers!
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
            kap_c = float(kap_b[i])
            if not np.isfinite(kap_c):
                kap_c = -1e4
            kappa_arr[idx] = kap_c
            m_best = float(np.min(m_b[i]))
            pose_margin[idx] = float(np.clip((eta - m_best) / max(1.0, eta), -10.0, 2.0))
            patch_margin[idx] = float(np.clip((kap_c - (eta + 2.0 * r_budget)) / max(1.0, eta), -10.0, 2.0))
            post_margin[idx] = float(np.clip((0.025 - pw_b[i]) / 0.025, -10.0, 2.0)) if use_post else 0.0
            s_idx = np.flatnonzero(surv_b[i])
            worst_spread_arr[idx] = float(spr_b[i][np.ix_(s_idx, s_idx)].max()) if len(s_idx) >= 2 else (0.0 if len(s_idx) == 1 else float(delta_m * 4.0))
            rm = np.abs(chunk[i]["z_obs"][:C_use, :R_use, :B_use] - chunk[i]["z_cand"][:C_use, :R_use, :B_use]).astype(np.float64) * TICK_M
            res_med_arr[idx] = float(np.median(rm))
            res_p75_arr[idx] = float(np.percentile(rm, 75))
            res_p90_arr[idx] = float(np.percentile(rm, 90))
            inlier_5mm_arr[idx] = float((rm <= 0.005).mean())

    return {
        "write_allowed": write_ok,
        "post_ok": post_ok,
        "pose_margin": pose_margin,
        "patch_margin": patch_margin,
        "post_margin": post_margin,
        "res_med": res_med_arr,
        "res_p75": res_p75_arr,
        "res_p90": res_p90_arr,
        "inlier_5mm": inlier_5mm_arr,
        "kappa": kappa_arr,
        "worst_spread": worst_spread_arr,
    }


def _count_ties_at_70(scores: np.ndarray) -> int:
    k = max(1, int(round(len(scores) * 0.70)))
    thr = np.sort(scores)[::-1][k - 1]
    return int(np.sum(np.abs(scores - thr) <= 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, default=Path(os.environ.get("BAYESSURFEL_EXT_DATA") or (Path.home() / "datasets" / "external_wp6")))
    ap.add_argument("--extra-models-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-g2", type=Path, required=True)
    ap.add_argument("--out-g1-g3", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    proposals = _collect_real_proposals(args.ext_root, args.extra_models_dir, seed=args.seed)
    all_groups = sorted({p["capture_group"] for p in proposals})
    dev_groups = set(all_groups[::3])
    eval_groups = set(all_groups) - dev_groups
    assert dev_groups.isdisjoint(eval_groups)
    dev_p = [p for p in proposals if p["capture_group"] in dev_groups]
    eval_p = [p for p in proposals if p["capture_group"] in eval_groups]
    print(f"Real proposals: total={len(proposals)}, dev={len(dev_groups)}/{len(dev_p)}, eval={len(eval_groups)}/{len(eval_p)}", flush=True)

    fv = FragmentVerifierGPU(max_batch=32, device="cuda")

    # === 1. FIXED G2: EXACT WITHIN-CLASS DUPLICATION INVARIANCE (C=3, R=2 FIXED!) ===
    sub128 = eval_p[:128]
    g2_base = _run_verifier_features(fv, sub128, C=3, R=2, delta_m=0.012, use_post=False, zero_class0_rep1=True)
    g2_dup = _run_verifier_features(fv, sub128, C=3, R=2, delta_m=0.012, use_post=False, dup_class0_rep0_to_rep1=True)
    dup_flips = int(np.sum(g2_base["write_allowed"] != g2_dup["write_allowed"]))
    print(f"[G2 FIXED] within-class dup (C=3, R=2 fixed, weights[:,0,1,:]=0 control): flips={dup_flips}/128 allows={int(g2_base['write_allowed'].sum())}", flush=True)

    # Also evaluate matched-coverage A4 vs A3 (calibrated strictly on DEV!)
    y_dev = np.array([float(p["is_fail_sym"]) for p in dev_p], dtype=np.float64)
    y_eval = np.array([float(p["is_fail_sym"]) for p in eval_p], dtype=np.float64)
    corrupt_eval = np.array([float(p["is_corrupt_5mm"]) for p in eval_p], dtype=np.float64)
    uniq2mm_eval = np.array([float(p["n_unique_2mm"]) for p in eval_p], dtype=np.float64)
    is_clean_eval = np.array([p["h_kind"] == "clean" for p in eval_p], dtype=bool)
    is_bad_eval = np.array([p["h_kind"] in ("corrupt_drift", "gross_wrong") for p in eval_p], dtype=bool)
    hope_mask = np.array([p["dataset"] == "HOPE" for p in eval_p], dtype=bool)

    def _feat_matrix(d: dict[str, np.ndarray], include_verifier: bool, include_post: bool) -> np.ndarray:
        cols = [d["res_med"], d["res_p75"], d["res_p90"], d["inlier_5mm"]]
        if include_verifier:
            cols.extend([d["pose_margin"], d["patch_margin"], d["worst_spread"]])
        if include_post:
            cols.append(d["post_margin"])
        return np.column_stack(cols)

    # Collect DEV & EVAL features for A1..A8
    specs = {
        "A1": dict(C=4, R=2, delta_m=0.012, use_post=False, ver=False, post=False, mode="scalar"),
        "A2": dict(C=2, R=2, delta_m=0.012, use_post=False, ver=True, post=False, flatten=True),
        "A3": dict(C=1, R=1, delta_m=0.012, use_post=False, ver=True, post=False),
        "A4": dict(C=4, R=2, delta_m=0.012, use_post=False, ver=True, post=False),
        "A5": dict(C=4, R=2, delta_m=0.008, use_post=False, ver=True, post=False),
        "A6": dict(C=4, R=2, delta_m=0.012, use_post=False, ver=False, post=False, mode="scatter"),
        "A7": dict(C=4, R=2, delta_m=0.015, use_post=False, ver=True, post=False),
        "A8": dict(C=4, R=2, delta_m=0.015, use_post=True,  ver=True, post=True),
    }

    scores_eval: dict[str, np.ndarray] = {}
    acc_eval_matched: dict[str, np.ndarray] = {}
    acc_eval_raw: dict[str, np.ndarray] = {}
    summary_modes: dict[str, dict] = {}
    hope_modes: dict[str, dict] = {}

    for mname, sp in specs.items():
        if sp.get("mode") == "scalar":
            sc_dev = np.array([p["scalar_conf"] for p in dev_p], dtype=np.float64)
            sc_ev = np.array([p["scalar_conf"] for p in eval_p], dtype=np.float64)
            thr70 = float(np.quantile(sc_dev, 0.30))
            acc_raw = sc_ev >= thr70
        elif sp.get("mode") == "scatter":
            sc_dev = np.array([p["scatter_score"] for p in dev_p], dtype=np.float64)
            sc_ev = np.array([p["scatter_score"] for p in eval_p], dtype=np.float64)
            thr70 = float(np.quantile(sc_dev, 0.30))
            acc_raw = sc_ev >= thr70
        else:
            fd = _run_verifier_features(
                fv, dev_p, C=sp["C"], R=sp["R"], delta_m=sp["delta_m"], use_post=sp["use_post"],
                flatten_repeats_as_classes=sp.get("flatten", False),
            )
            fe = _run_verifier_features(
                fv, eval_p, C=sp["C"], R=sp["R"], delta_m=sp["delta_m"], use_post=sp["use_post"],
                flatten_repeats_as_classes=sp.get("flatten", False),
            )
            Xd = _feat_matrix(fd, sp["ver"], sp["post"])
            Xe = _feat_matrix(fe, sp["ver"], sp["post"])
            model = _fit_logistic_l2(Xd, y_dev, l2=2.0)
            sc_dev = _predict_good_prob(Xd, model)
            sc_ev = _predict_good_prob(Xe, model)
            thr70 = float(np.quantile(sc_dev, 0.30))
            acc_raw = fe["write_allowed"] & fe["post_ok"]

        acc_m = sc_ev >= thr70
        scores_eval[mname] = sc_ev
        acc_eval_matched[mname] = acc_m
        acc_eval_raw[mname] = acc_raw

        r70 = _risk_at_coverage(sc_ev, y_eval, 0.70)
        ties70 = _count_ties_at_70(sc_ev)
        bad_fa_m = float(acc_m[is_bad_eval].mean())
        corr_m = float(corrupt_eval[acc_m].mean()) if acc_m.any() else 0.0
        uniq_m = float(uniq2mm_eval[acc_m].sum() / max(1.0, uniq2mm_eval[is_clean_eval].sum()))

        summary_modes[mname] = {
            "raw_accept_rate": round(float(acc_raw.mean()), 4),
            "matched_accept_rate": round(float(acc_m.mean()), 4),
            "risk_at_70pct_cov_sym": round(r70, 4),
            "ties_at_70pct_cov": ties70,
            "bad_fa_matched": round(bad_fa_m, 4),
            "corrupt_5mm_matched": round(corr_m, 4),
            "uniq_2mm_cov_matched": round(uniq_m, 4),
            "corrupt_5mm_raw_veto": round(float(corrupt_eval[acc_raw].mean()) if acc_raw.any() else 0.0, 4),
            "bad_fa_raw_veto": round(float(acc_raw[is_bad_eval].mean()), 4),
        }
        # HOPE-Video external transfer subset
        if hope_mask.any():
            r70_h = _risk_at_coverage(sc_ev[hope_mask], y_eval[hope_mask], 0.70)
            acc_h = acc_m[hope_mask]
            corr_h = float(corrupt_eval[hope_mask][acc_h].mean()) if acc_h.any() else 0.0
            bad_h = float(acc_h[is_bad_eval[hope_mask]].mean()) if is_bad_eval[hope_mask].any() else 0.0
            hope_modes[mname] = {
                "n_eval": int(hope_mask.sum()),
                "risk_at_70pct_cov_sym": round(r70_h, 4),
                "bad_fa_matched": round(bad_h, 4),
                "corrupt_5mm_matched": round(corr_h, 4),
            }
        print(f"  [{mname}] raw_acc={acc_raw.mean():.3f} m_acc={acc_m.mean():.3f} risk70={r70:.4f} (ties={ties70}) bad_fa_m={bad_fa_m:.3f} corr5mm_m={corr_m:.3f} HOPE_r70={hope_modes.get(mname,{}).get('risk_at_70pct_cov_sym')}", flush=True)

    # Capture-group paired bootstrap (10k, finite p-bound!)
    def _group_risk_top70(mname: str, subset_mask: np.ndarray | None = None, metric: str = "fail_sym_matched") -> dict[str, float]:
        gd: dict[str, list[float]] = {}
        acc = acc_eval_matched[mname]
        for i, p in enumerate(eval_p):
            if subset_mask is not None and not subset_mask[i]:
                continue
            g = p["capture_group"]
            if metric == "fail_sym_matched" and acc[i]:
                gd.setdefault(g, []).append(float(p["is_fail_sym"]))
            elif metric == "corrupt_5mm_matched" and acc[i]:
                gd.setdefault(g, []).append(float(p["is_corrupt_5mm"]))
            elif metric == "bad_fa_matched" and p["h_kind"] in ("corrupt_drift", "gross_wrong"):
                gd.setdefault(g, []).append(float(acc[i]))
        return {g: float(np.mean(v)) for g, v in gd.items() if v}

    def _pair(ma: str, mb: str, metric: str, mask: np.ndarray | None = None) -> dict:
        ga, gb = _group_risk_top70(ma, mask, metric), _group_risk_top70(mb, mask, metric)
        common = sorted(set(ga) & set(gb))
        return _paired_bootstrap_finite({g: ga[g] - gb[g] for g in common}, n_boot=10000, seed=args.seed)

    g2_report = {
        "within_class_duplication_control": {
            "C_fixed": 3, "R_fixed": 2,
            "control": "weights[:,0,1,:]=0 vs dup rep 0->1 within class 0 (fixed w_blk)",
            "n_checked": 128,
            "baseline_write_allows": int(g2_base["write_allowed"].sum()),
            "flips": dup_flips,
            "duplication_invariant": dup_flips == 0,
        },
        "matched_coverage_A4_vs_A3": {
            "A3_matched_accept_rate": summary_modes["A3"]["matched_accept_rate"],
            "A4_matched_accept_rate": summary_modes["A4"]["matched_accept_rate"],
            "A3_risk70_sym": summary_modes["A3"]["risk_at_70pct_cov_sym"],
            "A4_risk70_sym": summary_modes["A4"]["risk_at_70pct_cov_sym"],
            "A4_vs_A3_bad_fa_matched": _pair("A4", "A3", "bad_fa_matched"),
            "A4_vs_A3_fail_sym_matched": _pair("A4", "A3", "fail_sym_matched"),
        },
    }

    a1_r70 = summary_modes["A1"]["risk_at_70pct_cov_sym"]
    a8_r70 = summary_modes["A8"]["risk_at_70pct_cov_sym"]
    h_a1_r70 = hope_modes["A1"]["risk_at_70pct_cov_sym"] if hope_modes else None
    h_a8_r70 = hope_modes["A8"]["risk_at_70pct_cov_sym"] if hope_modes else None
    g1_g3_report = {
        "protocol": "dev_calibrated_logistic_continuous_verifier_margins_disjoint_groups",
        "n_dev_proposals": len(dev_p),
        "n_eval_proposals": len(eval_p),
        "n_dev_groups": len(dev_groups),
        "n_eval_groups": len(eval_groups),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "modes": summary_modes,
        "rel_risk70_cut_A8_vs_A1_pct": round((a1_r70 - a8_r70) / max(1e-9, a1_r70) * 100.0, 2),
        "target_risk70_le_0_0904_met": a8_r70 <= 0.0904,
        "hope_transfer": {
            "modes": hope_modes,
            "rel_risk70_cut_A8_vs_A1_pct": round((h_a1_r70 - h_a8_r70) / max(1e-9, h_a1_r70) * 100.0, 2) if (h_a1_r70 and h_a8_r70 is not None) else None,
            "A8_vs_A1_hope_fail_sym_matched": _pair("A8", "A1", "fail_sym_matched", hope_mask),
            "A8_vs_A6_hope_corrupt_5mm_matched": _pair("A8", "A6", "corrupt_5mm_matched", hope_mask),
        },
        "paired_bootstrap_10k_finite_p": {
            "A8_vs_A1_fail_sym_matched": _pair("A8", "A1", "fail_sym_matched"),
            "A8_vs_A1_bad_fa_matched": _pair("A8", "A1", "bad_fa_matched"),
            "A8_vs_A6_corrupt_5mm_matched": _pair("A8", "A6", "corrupt_5mm_matched"),
            "A8_vs_A5_corrupt_5mm_matched": _pair("A8", "A5", "corrupt_5mm_matched"),
        },
    }

    args.out_g2.parent.mkdir(parents=True, exist_ok=True)
    args.out_g2.write_text(json.dumps(g2_report, indent=2) + "\n", encoding="utf-8")
    args.out_g1_g3.write_text(json.dumps(g1_g3_report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out_g2} & {args.out_g1_g3}", flush=True)


if __name__ == "__main__":
    main()
