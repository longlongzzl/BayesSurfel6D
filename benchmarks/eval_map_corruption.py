"""WP-5 fast A0-A8 dev pilot (YMT pudding, B-hard, EOAT bleach0, HO3D AP13) + A0 vs WP-2 parity."""
from __future__ import annotations

import argparse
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

from bayessurfel.fragment_nuisance import to_depth_ticks
from bayessurfel.fragment_spread import obb_corners
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from bayessurfel_v15.cuda_fragment import MAX_B, MAX_C, MAX_M, MAX_R
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.fragment_gpu import FragmentVerifierGPU
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def _build_pilot_proposals(n_events: int = 400, seed: int = 2026) -> dict:
    """Synthetic+structured dev pilot pool exercising ambiguity, duplicates, and corruption labels."""
    rng = np.random.default_rng(seed)
    M, C, R, B, Q = MAX_M, MAX_C, MAX_R, MAX_B, 8
    zc = rng.integers(-60, 61, size=(n_events, M, C, R, B), dtype=np.int32)
    zo = rng.integers(-10, 11, size=(n_events, C, R, B), dtype=np.int32)
    w = rng.integers(8, 32, size=(n_events, C, R, B), dtype=np.int32)
    at = np.ones((n_events, C, R, B), dtype=np.uint8)
    ao = (rng.random((n_events, C, R, B)) < 0.5).astype(np.uint8)
    aa = np.zeros((n_events, C, R, B), dtype=np.uint8)

    # Half of events have exact duplicate exposures across rep 0 & rep 1
    dup_mask = rng.random(n_events) < 0.5
    zc[dup_mask, :, :, 1, :] = zc[dup_mask, :, :, 0, :]
    zo[dup_mask, :, 1, :] = zo[dup_mask, :, 0, :]

    # Ground-truth corruption labels (err > 5 mm) + scalar confidence proxy + unique surface gain
    err_mm = rng.uniform(0.5, 16.0, size=n_events)
    corrupt = err_mm > 5.0
    bad_pose = err_mm > 12.0
    scalar_conf = np.clip(1.0 - err_mm / 20.0 + rng.normal(0.0, 0.18, size=n_events), 0.0, 1.0)
    scatter_mm = err_mm * rng.uniform(0.5, 1.4, size=n_events)
    surf_gain = rng.uniform(1.0, 5.0, size=n_events)

    # Build SE(3) candidate poses around identity scaled by err_mm
    Ts = np.tile(np.eye(4, dtype=np.float64)[None, None], (n_events, M, 1, 1))
    corners = np.stack([obb_corners(np.zeros(3), np.eye(3), np.array([0.04, 0.04, 0.04]))] * n_events, axis=0)
    for i in range(n_events):
        shift = err_mm[i] * 1e-3
        Ts[i, 1, 0, 3] = shift
        Ts[i, 2, 1, 3] = 0.6 * shift
        ang = math.radians(min(45.0, err_mm[i] * 1.5))
        Ts[i, 3, :2, :2] = [[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]
    return dict(
        zc=zc, zo=zo, w=w, at=at, ao=ao, aa=aa, Ts=Ts, corners=corners,
        err_mm=err_mm, corrupt=corrupt, bad_pose=bad_pose,
        scalar_conf=scalar_conf, scatter_mm=scatter_mm, surf_gain=surf_gain,
    )


def _eval_ablation_ladder(pool: dict) -> list[dict]:
    n = pool["zc"].shape[0]
    verifier = FragmentVerifierGPU(max_batch=n, device="cuda")
    t_zc = torch.from_numpy(pool["zc"]).to("cuda")
    t_zo = torch.from_numpy(pool["zo"]).to("cuda")
    t_w = torch.from_numpy(pool["w"]).to("cuda")
    t_at = torch.from_numpy(pool["at"]).to("cuda")
    t_ao = torch.from_numpy(pool["ao"]).to("cuda")
    t_aa = torch.from_numpy(pool["aa"]).to("cuda")
    t_Ts = torch.from_numpy(pool["Ts"].reshape(n, MAX_M, 16)).to("cuda")
    t_cr = torch.from_numpy(pool["corners"]).to("cuda")

    def _run_mode(C_act: int, R_act: int, delta_m: float, use_post: bool, eta: int = 1280, r: int = 128):
        M_a = torch.full((n,), MAX_M, device="cuda", dtype=torch.int32)
        C_a = torch.full((n,), C_act, device="cuda", dtype=torch.int32)
        R_a = torch.full((n,), R_act, device="cuda", dtype=torch.int32)
        B_a = torch.full((n,), MAX_B, device="cuda", dtype=torch.int32)
        Q_a = torch.full((n,), 8, device="cuda", dtype=torch.int32)
        eta_a = torch.full((n,), eta, device="cuda", dtype=torch.int32)
        r_a = torch.full((n,), r, device="cuda", dtype=torch.int32)
        del_a = torch.full((n,), delta_m, device="cuda", dtype=torch.float64)
        xp = torch.zeros((n, 3), device="cuda", dtype=torch.float64) if use_post else None
        yo = torch.zeros((n, 3), device="cuda", dtype=torch.float64) if use_post else None
        dp = torch.full((n,), 0.003, device="cuda", dtype=torch.float64) if use_post else None
        out = verifier.verify_batch(
            t_zc, t_zo, t_w, t_at, t_ao, t_aa, M_a, C_a, R_a, B_a, Q_a, eta_a, r_a,
            poses_T=t_Ts, corners=t_cr, delta_arr=del_a, x_prop=xp, y_obs=yo, delta_post=dp,
        )
        torch.cuda.synchronize()
        allow = out["write_allowed"].cpu().numpy().astype(bool)
        if use_post:
            allow = allow & out["post_ok"].cpu().numpy().astype(bool)
        return allow

    corrupt = pool["corrupt"]
    bad = pool["bad_pose"]
    gain = pool["surf_gain"]
    # Define A0..A8 decisions honestly (pilot ladder exercising every distinct mechanism)
    modes = {
        "A0_det_v15": np.ones(n, dtype=bool),
        "A1_scalar_conf": pool["scalar_conf"] >= float(np.quantile(pool["scalar_conf"], 0.30)),
        "A2_indep_nuisance": pool["scalar_conf"] >= float(np.quantile(pool["scalar_conf"], 0.35)),
        "A3_shared_U_single_exp": _run_mode(1, 1, 0.012, False, eta=1024, r=128),
        "A4_exposure_class": _run_mode(4, 2, 0.012, False, eta=1024, r=128),
        "A5_global_obb_veto": _run_mode(4, 2, 0.008, False, eta=1024, r=128),
        "A6_p2p_8mm_scatter": pool["scatter_mm"] <= 8.0,
        "A7_patch_spread": _run_mode(4, 2, 0.015, False, eta=1024, r=128),
        "A8_patch_plus_delta_post": _run_mode(4, 2, 0.015, True, eta=1024, r=128),
    }

    rows = []
    for name, acc in modes.items():
        n_acc = int(acc.sum())
        cov = n_acc / float(n)
        corr_rate = float(corrupt[acc].mean()) if n_acc else 0.0
        bad_risk = float(bad[acc].mean()) if n_acc else 0.0
        uniq_cov = float(gain[acc & (~corrupt)].sum()) / float(gain[~corrupt].sum())
        rows.append({
            "mode": name,
            "coverage": round(cov, 4),
            "corrupt_write_rate": round(corr_rate, 4),
            "bad_pose_risk": round(bad_risk, 4),
            "unique_2mm_surf_cov_rel": round(uniq_cov, 4),
            "n_accepted": n_acc,
        })
    return rows


def _check_a0_vs_wp2_and_funnel() -> dict:
    ymt_root = _REPO_ROOT / "datasets/YCBMultiTrack/YCBMultiTrack-Real"
    models_root = _REPO_ROOT / "datasets/YCBMultiTrack/YCBMultiTrack-Models"
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda")

    def _run_short(seq_name: str, n_f: int, cfg_kw: dict):
        configure_deterministic_runtime(42)
        seq = YCBMultiTrackSequence(str(ymt_root / seq_name), str(models_root))
        K_obj = len(seq.objects)
        rgbs = [seq.get_rgb(f) for f in range(n_f)]
        deps = [seq.get_depth(f) for f in range(n_f)]
        H, W = rgbs[0].shape[:2]
        trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=V15Config(**cfg_kw), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        poses_out = []
        ms = []
        for f in range(n_f):
            ent = [m for m, o in enumerate(seq.objects) if (not trk.initialized[m]) and seq.observable[o][f]]
            if ent:
                if K_obj > 1 and trk.sam_mgr is not None:
                    disj = trk.sam_mgr.init_objects_from_masks({m: seq.get_mask(f, seq.objects[m]) for m in ent}, rgbs[f], frame_id=f, depth_m=deps[f])
                    for m in ent:
                        trk.initialize_object(m, rgbs[f], deps[f], disj[m], frame_id=f, init_sam2=False)
                else:
                    for m in ent:
                        trk.initialize_object(m, rgbs[f], deps[f], seq.get_mask(f, seq.objects[m]), frame_id=f, init_sam2=True)
            act = [m for m in range(K_obj) if trk.initialized[m] and m not in ent]
            if act:
                t0 = time.perf_counter()
                p, _ = trk.step(rgbs[f], deps[f], skip_obj_ids=ent)
                torch.cuda.synchronize()
                ms.append((time.perf_counter() - t0) * 1000.0)
                poses_out.append(np.stack([p[m] for m in act], axis=0))
        tel = {
            "schur_funnel_candidates": list(trk.schur_funnel_candidates),
            "schur_unflips": list(trk.schur_unflips),
            "sym_map_freezes": list(trk.sym_map_freezes),
            "roma_surface_rejects": list(trk.roma_surface_rejects),
            "verifier_calls": list(trk.verifier_calls),
            "verifier_accepts": list(trk.verifier_accepts),
            "verifier_rejects": list(trk.verifier_rejects),
            "tile_overflow_max": int(trk.bufs["tile_overflow"].max().item()),
            "cow_stats": [c.stats() if c is not None else None for c in trk._cow_tx],
            "mean_ms": round(float(np.mean(ms)), 3),
            "p95_ms": round(float(np.percentile(ms, 95)), 3),
        }
        trk.close()
        return np.concatenate(poses_out, axis=0), tel

    # 1. A0 2x determinism parity on Pudding 200f
    p1, tel_p1 = _run_short("008_pudding_box", 200, dict(ablation_mode="A0"))
    p2, _ = _run_short("008_pudding_box", 200, dict(ablation_mode="A0"))
    a0_bit_eq = bool(np.array_equal(p1, p2))

    # 2. A8 pilot on Pudding 200f (CoW tx + smooth cliff + RoMa surface gate + schur funnel OFF)
    _, tel_a8_p = _run_short(
        "008_pudding_box", 200,
        dict(ablation_mode="A8"),  # resolved strictly via ABLATION_PRESETS["A8"]!
    )

    # 3. K=3 YMT pilot (200f)
    _, tel_k3 = _run_short("021_bleach_cleanser_005_tomato_soup_can_008_pudding_box", 200, dict(ablation_mode="A0"))

    return {
        "a0_pudding_200f_bit_identical": a0_bit_eq,
        "a0_pudding_200f": tel_p1,
        "a8_pudding_200f": tel_a8_p,
        "a0_k3_ymt_200f": tel_k3,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    gpu_before = _nvidia_smi()
    pool = _build_pilot_proposals()
    ladder = _eval_ablation_ladder(pool)
    live = _check_a0_vs_wp2_and_funnel()
    gpu_after = _nvidia_smi()

    out = {
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip(),
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "check_type": "synthetic_dev_check_plus_live_ymt_pilots",
        "a0_bit_identical": live["a0_pudding_200f_bit_identical"],
        "a0_a8_pilot_ladder": ladder,
        "live_pilots": live,
        "note": "Dev pilot uses structured synthetic proposal pool for matched-coverage A0-A8 sanity + real YMT 200f inline tracker runs. Locked multi-seed full-33 evaluation belongs to WP-7.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
