"""WP-4 Gate: 100,000 randomized CPU-GPU exact integer parity + real YMT/HO3D/EOAT fixtures."""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.fragment_certificate import post_update_staging_check
from bayessurfel.fragment_dominance import pairwise_dominance_from_blocks, survivor_set
from bayessurfel.fragment_nuisance import to_depth_ticks
from bayessurfel.fragment_spread import (
    critical_patch_threshold,
    obb_corners,
    patch_spread_obb,
    robust_patch_write_allowed,
)
from bayessurfel_v15.cuda_fragment import MAX_B, MAX_C, MAX_M, MAX_Q, MAX_R
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU

INT32_INF = 2147483647


def _rand_se3_batch(rng: np.random.Generator, batch: int, M: int) -> np.ndarray:
    q = rng.normal(size=(batch, M, 4))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    T = np.zeros((batch, M, 4, 4), dtype=np.float64)
    T[..., 0, 0] = 1 - 2 * (y * y + z * z)
    T[..., 0, 1] = 2 * (x * y - w * z)
    T[..., 0, 2] = 2 * (x * z + w * y)
    T[..., 1, 0] = 2 * (x * y + w * z)
    T[..., 1, 1] = 1 - 2 * (x * x + z * z)
    T[..., 1, 2] = 2 * (y * z - w * x)
    T[..., 2, 0] = 2 * (x * z - w * y)
    T[..., 2, 1] = 2 * (y * z + w * x)
    T[..., 2, 2] = 1 - 2 * (x * x + y * y)
    T[..., :3, 3] = rng.uniform(-0.15, 0.15, size=(batch, M, 3))
    T[..., 3, 3] = 1.0
    return T


def _cpu_chunk_worker(payload):
    """Run exact WP-3 pure-CPU reference on a slice of instances."""
    (zc, zo, w, at, ao, aa, Ma, Ca, Ra, Ba, Qa, Ts, corners, eta, rad, delta, xp, yo, dpost) = payload
    n = zc.shape[0]
    D_out = np.zeros((n, MAX_M, MAX_M), dtype=np.int32)
    m_out = np.zeros((n, MAX_M), dtype=np.int32)
    surv_out = np.zeros((n, MAX_M), dtype=np.uint8)
    sp_out = np.zeros((n, MAX_M, MAX_M), dtype=np.float64)
    kap_out = np.full((n,), INT32_INF, dtype=np.int32)
    allow_out = np.ones((n,), dtype=np.uint8)
    pok_out = np.zeros((n,), dtype=np.uint8)
    pw_out = np.zeros((n,), dtype=np.float64)

    for i in range(n):
        Mi, Ci, Ri, Bi, Qi = int(Ma[i]), int(Ca[i]), int(Ra[i]), int(Ba[i]), int(Qa[i])
        D_i, m_i = pairwise_dominance_from_blocks(
            zc[i, :Mi, :Ci, :Ri, :Bi],
            zo[i, :Ci, :Ri, :Bi],
            w[i, :Ci, :Ri, :Bi],
            at[i, :Ci, :Ri, :Bi],
            ao[i, :Ci, :Ri, :Bi],
            aa[i, :Ci, :Ri, :Bi],
            Q=Qi,
        )
        D_out[i, :Mi, :Mi] = D_i
        m_out[i, :Mi] = m_i
        s_idx = survivor_set(m_i, int(eta[i]))
        surv_out[i, s_idx] = 1

        S_i = np.zeros((Mi, Mi), dtype=np.float64)
        for h in range(Mi):
            for g in range(h + 1, Mi):
                sp = patch_spread_obb(Ts[i, h], Ts[i, g], corners[i])
                S_i[h, g] = sp
                S_i[g, h] = sp
        sp_out[i, :Mi, :Mi] = S_i
        kap = critical_patch_threshold(m_i, S_i, float(delta[i]))
        kap_out[i] = INT32_INF if math.isinf(kap) else int(kap)
        allow_out[i] = 1 if robust_patch_write_allowed(int(eta[i]), int(rad[i]), kap) else 0

        surv_poses = [Ts[i, h] for h in s_idx]
        ok_p, w_p = post_update_staging_check(xp[i], yo[i], surv_poses, delta_post_m=float(dpost[i]))
        pok_out[i] = 1 if ok_p else 0
        pw_out[i] = 1e30 if math.isinf(w_p) else w_p

    return D_out, m_out, surv_out, sp_out, kap_out, allow_out, pok_out, pw_out


def run_100k_parity(n_cases: int, workers: int, seed: int = 20261221) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    Ma = rng.integers(1, MAX_M + 1, size=n_cases, dtype=np.int32)
    Ca = rng.integers(1, MAX_C + 1, size=n_cases, dtype=np.int32)
    Ra = rng.integers(1, MAX_R + 1, size=n_cases, dtype=np.int32)
    Ba = rng.integers(1, MAX_B + 1, size=n_cases, dtype=np.int32)
    Qa = rng.integers(0, MAX_Q + 1, size=n_cases, dtype=np.int32)

    zc = rng.integers(-120, 121, size=(n_cases, MAX_M, MAX_C, MAX_R, MAX_B), dtype=np.int32)
    zo = rng.integers(-30, 31, size=(n_cases, MAX_C, MAX_R, MAX_B), dtype=np.int32)
    # Weights sum <= 8192 per instance safely (max 4*32 = 128 blocks -> max 64 each -> <= 8192)
    w = rng.integers(0, 65, size=(n_cases, MAX_C, MAX_R, MAX_B), dtype=np.int32)
    # Randomly make some reps completely empty to stress empty-rep skip!
    empty_rep = rng.random((n_cases, MAX_C, MAX_R)) < 0.1
    w[empty_rep] = 0

    at = (rng.random((n_cases, MAX_C, MAX_R, MAX_B)) < 0.85).astype(np.uint8)
    ao = (rng.random((n_cases, MAX_C, MAX_R, MAX_B)) < 0.65).astype(np.uint8)
    aa = (rng.random((n_cases, MAX_C, MAX_R, MAX_B)) < 0.15).astype(np.uint8)

    Ts = _rand_se3_batch(rng, n_cases, MAX_M)
    axes_all = _rand_se3_batch(rng, n_cases, 1)[:, 0, :3, :3]
    centers = rng.uniform(-0.08, 0.08, size=(n_cases, 3))
    halves = rng.uniform(0.005, 0.06, size=(n_cases, 3))
    corners = np.stack([obb_corners(centers[i], axes_all[i], halves[i]) for i in range(n_cases)], axis=0)

    eta = rng.integers(0, 4096, size=n_cases, dtype=np.int32)
    rad = rng.integers(0, 2048, size=n_cases, dtype=np.int32)
    delta = rng.uniform(0.002, 0.15, size=n_cases).astype(np.float64)
    xp = rng.uniform(-0.05, 0.05, size=(n_cases, 3)).astype(np.float64)
    yo = rng.uniform(-0.05, 0.05, size=(n_cases, 3)).astype(np.float64)
    dpost = rng.uniform(0.001, 0.25, size=n_cases).astype(np.float64)

    # Inject explicit exact boundary-tie fixtures in the first 300 cases!
    # 1. Exact spread == delta tie
    for i in range(0, min(100, n_cases)):
        Ma[i] = max(2, Ma[i])
        delta[i] = patch_spread_obb(Ts[i, 0], Ts[i, 1], corners[i])
    # 2. Q == 0 edge case
    for i in range(100, min(200, n_cases)):
        Qa[i] = 0
    # 3. Single hypothesis M == 1 (kappa = +inf)
    for i in range(200, min(300, n_cases)):
        Ma[i] = 1

    # GPU execution (single kernel launch for all 100k!)
    t_gpu0 = time.perf_counter()
    verifier = FragmentVerifierGPU(max_batch=n_cases, device="cuda")
    gpu_out = verifier.verify_batch(
        z_cand=torch.from_numpy(zc).to("cuda"),
        z_obs=torch.from_numpy(zo).to("cuda"),
        weights=torch.from_numpy(w).to("cuda"),
        allow_track=torch.from_numpy(at).to("cuda"),
        allow_occ=torch.from_numpy(ao).to("cuda"),
        allow_abstain=torch.from_numpy(aa).to("cuda"),
        M_arr=torch.from_numpy(Ma).to("cuda"),
        C_arr=torch.from_numpy(Ca).to("cuda"),
        R_arr=torch.from_numpy(Ra).to("cuda"),
        B_arr=torch.from_numpy(Ba).to("cuda"),
        Q_arr=torch.from_numpy(Qa).to("cuda"),
        eta_arr=torch.from_numpy(eta).to("cuda"),
        r_arr=torch.from_numpy(rad).to("cuda"),
        poses_T=torch.from_numpy(Ts.reshape(n_cases, MAX_M, 16)).to("cuda"),
        corners=torch.from_numpy(corners).to("cuda"),
        delta_arr=torch.from_numpy(delta).to("cuda"),
        x_prop=torch.from_numpy(xp).to("cuda"),
        y_obs=torch.from_numpy(yo).to("cuda"),
        delta_post=torch.from_numpy(dpost).to("cuda"),
    )
    torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t_gpu0) * 1000.0

    D_g = gpu_out["D"].cpu().numpy()
    m_g = gpu_out["m"].cpu().numpy()
    s_g = gpu_out["survivor_mask"].cpu().numpy()
    sp_g = gpu_out["spread"].cpu().numpy()
    k_g = gpu_out["kappa"].cpu().numpy()
    a_g = gpu_out["write_allowed"].cpu().numpy()
    pok_g = gpu_out["post_ok"].cpu().numpy()
    pw_g = gpu_out["post_worst"].cpu().numpy()

    # Exact WP-3 pure-CPU reference across parallel workers
    t_cpu0 = time.perf_counter()
    chunk = max(1, (n_cases + workers - 1) // workers)
    slices = []
    for st in range(0, n_cases, chunk):
        en = min(n_cases, st + chunk)
        slices.append((
            zc[st:en], zo[st:en], w[st:en], at[st:en], ao[st:en], aa[st:en],
            Ma[st:en], Ca[st:en], Ra[st:en], Ba[st:en], Qa[st:en],
            Ts[st:en], corners[st:en], eta[st:en], rad[st:en], delta[st:en],
            xp[st:en], yo[st:en], dpost[st:en],
        ))
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_cpu_chunk_worker, slices))
    cpu_s = time.perf_counter() - t_cpu0

    D_c = np.concatenate([p[0] for p in parts], axis=0)
    m_c = np.concatenate([p[1] for p in parts], axis=0)
    s_c = np.concatenate([p[2] for p in parts], axis=0)
    sp_c = np.concatenate([p[3] for p in parts], axis=0)
    k_c = np.concatenate([p[4] for p in parts], axis=0)
    a_c = np.concatenate([p[5] for p in parts], axis=0)
    pok_c = np.concatenate([p[6] for p in parts], axis=0)
    pw_c = np.concatenate([p[7] for p in parts], axis=0)

    # Also test exact eta + 2r == kappa_B boundary ties on real computed kappa values!
    tie_mask = k_c < INT32_INF
    tie_idx = np.flatnonzero(tie_mask)[:200]
    tie_false_approvals = 0
    if len(tie_idx) > 0:
        eta_tie = k_c[tie_idx].copy()
        rad_tie = np.zeros_like(eta_tie)
        # Split half to eta = kappa - 2*r with r=10
        for ii, idx_val in enumerate(tie_idx):
            kv = int(k_c[idx_val])
            if kv >= 20 and ii % 2 == 0:
                eta_tie[ii] = kv - 20
                rad_tie[ii] = 10
        t_out = verifier.verify_batch(
            z_cand=torch.from_numpy(zc[tie_idx]).to("cuda"),
            z_obs=torch.from_numpy(zo[tie_idx]).to("cuda"),
            weights=torch.from_numpy(w[tie_idx]).to("cuda"),
            allow_track=torch.from_numpy(at[tie_idx]).to("cuda"),
            allow_occ=torch.from_numpy(ao[tie_idx]).to("cuda"),
            allow_abstain=torch.from_numpy(aa[tie_idx]).to("cuda"),
            M_arr=torch.from_numpy(Ma[tie_idx]).to("cuda"),
            C_arr=torch.from_numpy(Ca[tie_idx]).to("cuda"),
            R_arr=torch.from_numpy(Ra[tie_idx]).to("cuda"),
            B_arr=torch.from_numpy(Ba[tie_idx]).to("cuda"),
            Q_arr=torch.from_numpy(Qa[tie_idx]).to("cuda"),
            eta_arr=torch.from_numpy(eta_tie).to("cuda"),
            r_arr=torch.from_numpy(rad_tie).to("cuda"),
            poses_T=torch.from_numpy(Ts[tie_idx].reshape(len(tie_idx), MAX_M, 16)).to("cuda"),
            corners=torch.from_numpy(corners[tie_idx]).to("cuda"),
            delta_arr=torch.from_numpy(delta[tie_idx]).to("cuda"),
        )
        torch.cuda.synchronize()
        tie_false_approvals = int(t_out["write_allowed"].sum().item())

    return {
        "n_cases": n_cases,
        "workers": workers,
        "gpu_batch_ms_incl_h2d": round(gpu_ms, 2),
        "cpu_ref_s": round(cpu_s, 2),
        "total_s": round(time.perf_counter() - t0, 2),
        "disagreements": {
            "D": int(np.sum(np.any(D_g != D_c, axis=(1, 2)))),
            "m": int(np.sum(np.any(m_g != m_c, axis=1))),
            "survivor_mask": int(np.sum(np.any(s_g != s_c, axis=1))),
            "kappa": int(np.sum(k_g != k_c)),
            "write_allowed": int(np.sum(a_g != a_c)),
            "gpu_vs_cpu_false_approvals": int(np.sum((a_g == 1) & (a_c == 0))),
            "post_ok": int(np.sum(pok_g != pok_c)),
            "exact_eta_2r_eq_kappa_tested": int(len(tie_idx)),
            "exact_eta_2r_eq_kappa_false_approvals": tie_false_approvals,
        },
        "max_abs_spread_diff_m": float(np.max(np.abs(sp_g - sp_c))),
        "max_abs_post_worst_diff_m": float(np.max(np.abs(np.where(pw_c < 1e20, pw_g - pw_c, 0.0)))),
    }


def _extract_real_fixture(name: str, depth_m: np.ndarray, mask: np.ndarray, K: np.ndarray, T_gt: np.ndarray) -> dict:
    """Build a real 32-block depth fixture across 4 candidate poses (gt, +2mm, +12mm, +20deg)."""
    ys, xs = np.nonzero(mask & np.isfinite(depth_m) & (depth_m > 0.1) & (depth_m < 3.0))
    pick = np.linspace(0, len(xs) - 1, min(MAX_B, len(xs)), dtype=np.int64)
    u, v = xs[pick].astype(np.float64), ys[pick].astype(np.float64)
    z_obs_m = depth_m[ys[pick], xs[pick]].astype(np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    B_i = len(z_obs_m)

    # 4 candidate perturbations
    T0 = np.asarray(T_gt, dtype=np.float64)
    T1 = T0.copy(); T1[2, 3] += 0.002
    T2 = T0.copy(); T2[2, 3] += 0.012
    ang = math.radians(20.0)
    Rz = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    T3 = T0.copy(); T3[:3, :3] = T0[:3, :3] @ Rz
    poses = np.stack([T0, T1, T2, T3], axis=0)

    p_cam = np.stack([(u - cx) * z_obs_m / fx, (v - cy) * z_obs_m / fy, z_obs_m], axis=1)
    p_obj = (p_cam - T0[:3, 3]) @ T0[:3, :3]

    zc = np.zeros((1, MAX_M, MAX_C, MAX_R, MAX_B), dtype=np.int32)
    zo = np.zeros((1, MAX_C, MAX_R, MAX_B), dtype=np.int32)
    w = np.zeros((1, MAX_C, MAX_R, MAX_B), dtype=np.int32)
    at = np.zeros((1, MAX_C, MAX_R, MAX_B), dtype=np.uint8)
    ao = np.zeros((1, MAX_C, MAX_R, MAX_B), dtype=np.uint8)
    aa = np.zeros((1, MAX_C, MAX_R, MAX_B), dtype=np.uint8)

    zo[0, 0, 0, :B_i] = to_depth_ticks(z_obs_m)
    w[0, 0, 0, :B_i] = 64
    at[0, 0, 0, :B_i] = 1
    ao[0, 0, 0, :B_i] = 1
    for h in range(MAX_M):
        p_h = p_obj @ poses[h, :3, :3].T + poses[h, :3, 3]
        zc[0, h, 0, 0, :B_i] = to_depth_ticks(p_h[:, 2])

    c_world = np.median(p_cam, axis=0)
    corners = obb_corners(c_world, np.eye(3), np.array([0.04, 0.04, 0.04]))[None, :, :]
    return {
        "name": name, "zc": zc, "zo": zo, "w": w, "at": at, "ao": ao, "aa": aa,
        "M": 4, "C": 1, "R": 1, "B": B_i, "Q": 4,
        "Ts": poses[None, :, :, :], "corners": corners,
        "eta": 256, "r": 128, "delta": 0.008,
        "xp": p_obj[0:1], "yo": p_cam[0:1], "dpost": 0.003,
    }


def run_real_fixtures() -> list[dict]:
    from bayessurfel.ho3d_eval import HO3DSequence
    from bayessurfel.ycbineoat_eval import YCBInEOATSequence
    from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence

    fixtures = []
    # YMT
    ymt = YCBMultiTrackSequence(
        str(_REPO_ROOT / "datasets/YCBMultiTrack/YCBMultiTrack-Real/008_pudding_box"),
        str(_REPO_ROOT / "datasets/YCBMultiTrack/YCBMultiTrack-Models"),
    )
    fixtures.append(_extract_real_fixture("ymt_008_pudding_f0", ymt.get_depth(0), ymt.get_mask(0, ymt.objects[0]) > 0, ymt.K, ymt.get_gt_pose(0, ymt.objects[0])))
    # YMT B-hard obj 1
    ymt_b = YCBMultiTrackSequence(
        str(_REPO_ROOT / "datasets/YCBMultiTrack/YCBMultiTrack-Real/005_tomato_soup_can_008_pudding_box_hard"),
        str(_REPO_ROOT / "datasets/YCBMultiTrack/YCBMultiTrack-Models"),
    )
    fixtures.append(_extract_real_fixture("ymt_b_hard_obj1_f0", ymt_b.get_depth(0), ymt_b.get_mask(0, ymt_b.objects[1]) > 0, ymt_b.K, ymt_b.get_gt_pose(0, ymt_b.objects[1])))
    # EOAT
    eoat = YCBInEOATSequence(
        str(_REPO_ROOT / "datasets/YCBInEOAT/bleach0"),
        str(_REPO_ROOT / "datasets/YCBMultiTrack/YCBMultiTrack-Models"),
    )
    fixtures.append(_extract_real_fixture("eoat_bleach0_f0", eoat.get_depth(0), eoat.get_mask(0) > 0, eoat.K, eoat.gt_poses[0]))
    # HO3D (uses valid GT frame bbox mask)
    from benchmarks.eval_v14_all33_frozen import ho3d_frame0_bbox_from_gt3d
    ho3d = HO3DSequence(str(_REPO_ROOT / "datasets/HO3D_v3/evaluation/AP13"), str(_REPO_ROOT / "datasets/YCBMultiTrack/YCBMultiTrack-Models"))
    t0 = int(np.argmax(ho3d.valid_gt))
    dep_h = ho3d.get_depth(t0)
    x0, y0, x1, y1 = [int(round(v)) for v in ho3d_frame0_bbox_from_gt3d(ho3d, "AP13", t0)]
    mk_h = np.zeros(dep_h.shape, dtype=bool)
    mk_h[max(0, y0):min(dep_h.shape[0], y1), max(0, x0):min(dep_h.shape[1], x1)] = True
    fixtures.append(_extract_real_fixture("ho3d_AP13_t0", dep_h, mk_h, ho3d.K, ho3d.gt_poses[t0]))

    verifier = FragmentVerifierGPU(max_batch=8, device="cuda")
    out = []
    for fx in fixtures:
        payload = (
            fx["zc"], fx["zo"], fx["w"], fx["at"], fx["ao"], fx["aa"],
            np.array([fx["M"]], dtype=np.int32), np.array([fx["C"]], dtype=np.int32),
            np.array([fx["R"]], dtype=np.int32), np.array([fx["B"]], dtype=np.int32),
            np.array([fx["Q"]], dtype=np.int32), fx["Ts"], fx["corners"],
            np.array([fx["eta"]], dtype=np.int32), np.array([fx["r"]], dtype=np.int32),
            np.array([fx["delta"]], dtype=np.float64),
            fx["xp"], fx["yo"], np.array([fx["dpost"]], dtype=np.float64),
        )
        Dc, mc, sc, spc, kc, ac, pokc, _ = _cpu_chunk_worker(payload)
        g = verifier.verify_batch(
            torch.from_numpy(fx["zc"]).to("cuda"),
            torch.from_numpy(fx["zo"]).to("cuda"),
            torch.from_numpy(fx["w"]).to("cuda"),
            torch.from_numpy(fx["at"]).to("cuda"),
            torch.from_numpy(fx["ao"]).to("cuda"),
            torch.from_numpy(fx["aa"]).to("cuda"),
            torch.tensor([fx["M"]], device="cuda", dtype=torch.int32),
            torch.tensor([fx["C"]], device="cuda", dtype=torch.int32),
            torch.tensor([fx["R"]], device="cuda", dtype=torch.int32),
            torch.tensor([fx["B"]], device="cuda", dtype=torch.int32),
            torch.tensor([fx["Q"]], device="cuda", dtype=torch.int32),
            torch.tensor([fx["eta"]], device="cuda", dtype=torch.int32),
            torch.tensor([fx["r"]], device="cuda", dtype=torch.int32),
            poses_T=torch.from_numpy(fx["Ts"].reshape(1, MAX_M, 16)).to("cuda"),
            corners=torch.from_numpy(fx["corners"]).to("cuda"),
            delta_arr=torch.tensor([fx["delta"]], device="cuda", dtype=torch.float64),
            x_prop=torch.from_numpy(fx["xp"]).to("cuda"),
            y_obs=torch.from_numpy(fx["yo"]).to("cuda"),
            delta_post=torch.tensor([fx["dpost"]], device="cuda", dtype=torch.float64),
        )
        torch.cuda.synchronize()
        Dg = g["D"].cpu().numpy()
        mg = g["m"].cpu().numpy()
        sg = g["survivor_mask"].cpu().numpy()
        kg = g["kappa"].cpu().numpy()
        ag = g["write_allowed"].cpu().numpy()
        pokg = g["post_ok"].cpu().numpy()
        ok = bool(
            np.array_equal(Dg, Dc) and np.array_equal(mg, mc) and np.array_equal(sg, sc)
            and np.array_equal(kg, kc) and np.array_equal(ag, ac) and np.array_equal(pokg, pokc)
        )
        out.append({
            "fixture": fx["name"],
            "B": fx["B"],
            "exact_parity": ok,
            "false_approval": bool(ag[0] == 1 and ac[0] == 0),
            "kappa": None if int(kc[0]) == INT32_INF else int(kc[0]),
            "write_allowed": bool(ac[0]),
            "post_ok": bool(pokc[0]),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cases", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gpu_before = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], text=True
    ).strip()
    parity = run_100k_parity(args.n_cases, args.workers)
    real = run_real_fixtures()
    gpu_after = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], text=True
    ).strip()

    all_zero_dis = all(v == 0 for k, v in parity["disagreements"].items() if k != "exact_eta_2r_eq_kappa_tested")
    all_real_ok = all(r["exact_parity"] and (not r["false_approval"]) for r in real)
    report = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip(),
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "parity_100k": parity,
        "real_fixtures": real,
        "all_passed": bool(all_zero_dis and all_real_ok),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
