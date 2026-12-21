"""Deterministic replay harness for BayesSurfel-v15 (WP-0 baseline, WP-1 & WP-2 exit gates)."""
from __future__ import annotations

import argparse
import json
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

from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime


def _nvidia_smi_state() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def _load_seq(seq_name: str, max_frames: int | None = None):
    ymt_root = _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Real"
    models_root = _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Models"
    seq = YCBMultiTrackSequence(str(ymt_root / seq_name), str(models_root))
    n_f = seq.num_frames if max_frames is None else min(seq.num_frames, max_frames)
    rgbs = [seq.get_rgb(f) for f in range(n_f)]
    deps = [seq.get_depth(f) for f in range(n_f)]
    return seq, n_f, rgbs, deps


def _run_once(seq, n_f: int, rgbs, deps, *, seed: int, cfg_kw: dict, xf, rm, sam_model, fixed_sam: dict | None = None):
    configure_deterministic_runtime(seed=seed)
    K_obj = len(seq.objects)
    H, W = rgbs[0].shape[:2]
    cfg = V15Config(**cfg_kw)
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")

    sam_rec: dict[int, tuple[torch.Tensor, dict]] = {}
    if trk.sam_mgr is not None:
        orig_trig = trk.sam_mgr.maybe_trigger_gpu

        def wrapped_trig(*args, **kwargs):
            fid = kwargs.get("frame_id", args[1] if len(args) > 1 else -1)
            if fixed_sam is not None and fid in fixed_sam:
                mf, mtf = fixed_sam[fid]
                return True, mf.clone(), dict(mtf)
            trig, mg, mt = orig_trig(*args, **kwargs)
            if mg is not None and len(mt) > 0:
                sam_rec[fid] = (mg.clone(), dict(mt))
            return trig, mg, mt

        trk.sam_mgr.maybe_trigger_gpu = wrapped_trig

    poses_all = np.full((n_f, K_obj, 4, 4), np.nan, dtype=np.float64)
    tc_max_per_f = []
    tc_gt128_per_f = []
    tc_ovf_max = 0
    roma_calls = []

    has_csr = "tile_offsets" in trk.bufs
    for f in range(n_f):
        entrants = [m for m, o in enumerate(seq.objects) if (not trk.initialized[m]) and seq.observable[o][f]]
        if entrants:
            if K_obj > 1 and trk.sam_mgr is not None:
                ent_masks = {m: seq.get_mask(f, seq.objects[m]) for m in entrants}
                disj = trk.sam_mgr.init_objects_from_masks(ent_masks, rgbs[f], frame_id=f, depth_m=deps[f])
                for m in entrants:
                    if trk.initialize_object(m, rgbs[f], deps[f], disj[m], frame_id=f, init_sam2=False):
                        poses_all[f, m] = np.eye(4, dtype=np.float64)
            else:
                for m in entrants:
                    mk = seq.get_mask(f, seq.objects[m])
                    if trk.initialize_object(m, rgbs[f], deps[f], mk, frame_id=f, init_sam2=True):
                        poses_all[f, m] = np.eye(4, dtype=np.float64)

        active_non_ent = [m for m in range(K_obj) if trk.initialized[m] and m not in entrants]
        if active_non_ent:
            poses, _ = trk.step(rgbs[f], deps[f], skip_obj_ids=entrants)
            torch.cuda.synchronize()
            for m in active_non_ent:
                poses_all[f, m] = np.asarray(poses[m], dtype=np.float64)
        tc = trk.bufs["tile_counts"]
        mx = int(tc.max().item())
        gt128 = int((tc > 128).sum().item())
        tc_max_per_f.append(mx)
        tc_gt128_per_f.append(gt128)
        if has_csr:
            ovf = int(trk.bufs["tile_overflow"].max().item())
            tc_ovf_max = max(tc_ovf_max, ovf)
            assert ovf == 0, f"CSR tile_overflow detected: {ovf} at frame {f}"
        roma_calls.append([int(x) for x in trk.roma_calls])

    mu_final = trk.mu.detach().cpu().numpy().copy()
    gc_stats = trk.gc_stats()
    trk.close()
    return {
        "poses": poses_all,
        "mu_final": mu_final,
        "tc_max": max(tc_max_per_f) if tc_max_per_f else 0,
        "tc_gt128_frames": sum(1 for v in tc_gt128_per_f if v > 0),
        "tc_first_gt128": next((i for i, v in enumerate(tc_gt128_per_f) if v > 0), None),
        "tile_overflow_max": tc_ovf_max if has_csr else None,
        "roma_calls": roma_calls,
        "sam_rec": sam_rec,
        "has_csr": has_csr,
        "gc": gc_stats,
    }


def _compare_pair(ref: dict, cur: dict) -> dict:
    pa, pb = ref["poses"], cur["poses"]
    valid = np.isfinite(pa) & np.isfinite(pb)
    if not np.array_equal(np.isfinite(pa), np.isfinite(pb)):
        return {"bit_identical": False, "first_exact_frame": -1, "reason": "nan_mask_mismatch"}
    n_f = pa.shape[0]
    first_exact = None
    first_1mm = None
    max_abs = 0.0
    max_dt_mm = 0.0
    for f in range(n_f):
        for m in range(pa.shape[1]):
            if not valid[f, m, 0, 0]:
                continue
            md = float(np.max(np.abs(pa[f, m] - pb[f, m])))
            dt_mm = float(np.linalg.norm(pa[f, m, :3, 3] - pb[f, m, :3, 3])) * 1000.0
            max_abs = max(max_abs, md)
            max_dt_mm = max(max_dt_mm, dt_mm)
            if first_exact is None and md > 0.0:
                first_exact = {"frame": f, "obj": m, "max_abs_mat": md, "dt_mm": dt_mm,
                               "roma_a": ref["roma_calls"][f][m], "roma_b": cur["roma_calls"][f][m]}
            if first_1mm is None and dt_mm > 1.0:
                first_1mm = {"frame": f, "obj": m, "max_abs_mat": md, "dt_mm": dt_mm}
    mu_diff = float(np.max(np.abs(ref["mu_final"] - cur["mu_final"])))
    bit_eq = bool(np.array_equal(pa[valid], pb[valid]) and np.array_equal(ref["mu_final"], cur["mu_final"]))
    return {
        "bit_identical": bit_eq,
        "max_abs_mat": max_abs,
        "max_dt_mm": max_dt_mm,
        "mu_final_maxdiff": mu_diff,
        "first_exact": first_exact,
        "first_1mm": first_1mm,
    }


def run_suite(name: str, seq_name: str, max_frames: int | None, reps: int, isolated: bool, seed: int, xf, rm, sam_model) -> dict:
    t0 = time.perf_counter()
    seq, n_f, rgbs, deps = _load_seq(seq_name, max_frames)
    cfg_kw = (
        dict(anchor_interval=999999, roma_anchor_interval=999999, roma_calm_interval=999999, use_roma_fallback=False)
        if isolated else {}
    )
    ref = _run_once(seq, n_f, rgbs, deps, seed=seed, cfg_kw=cfg_kw, xf=xf, rm=rm, sam_model=sam_model)
    fixed_sam = ref["sam_rec"] if isolated else None
    if isolated:
        ref = _run_once(seq, n_f, rgbs, deps, seed=seed, cfg_kw=cfg_kw, xf=xf, rm=rm, sam_model=sam_model, fixed_sam=fixed_sam)

    comps = []
    tc_max_all = ref["tc_max"]
    tc_gt128_max = ref["tc_gt128_frames"]
    ovf_max_all = ref["tile_overflow_max"]
    gc_runs = [ref["gc"]]
    for r in range(1, reps):
        cur = _run_once(seq, n_f, rgbs, deps, seed=seed, cfg_kw=cfg_kw, xf=xf, rm=rm, sam_model=sam_model, fixed_sam=fixed_sam)
        comps.append(_compare_pair(ref, cur))
        tc_max_all = max(tc_max_all, cur["tc_max"])
        tc_gt128_max = max(tc_gt128_max, cur["tc_gt128_frames"])
        if ovf_max_all is not None and cur["tile_overflow_max"] is not None:
            ovf_max_all = max(ovf_max_all, cur["tile_overflow_max"])
        gc_runs.append(cur["gc"])

    n_id = sum(1 for c in comps if c["bit_identical"])
    res = {
        "suite": name,
        "seq": seq_name,
        "n_frames": n_f,
        "k_obj": len(seq.objects),
        "isolated_cuda": isolated,
        "has_csr": ref["has_csr"],
        "decoder_dtype": rm.decoder_dtype,
        "seed": seed,
        "reps": reps,
        "identical_pairs": f"{n_id}/{len(comps)}",
        "all_bit_identical": n_id == len(comps),
        "max_tile_count": tc_max_all,
        "max_gt128_frames": tc_gt128_max,
        "tile_overflow_max": ovf_max_all,
        "first_gt128_frame": ref["tc_first_gt128"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gc_runs": gc_runs,
        "comparisons": comps,
    }
    print(
        f"[{name}] {seq_name} ({n_f}f, K={len(seq.objects)}, dtype={rm.decoder_dtype}) "
        f"identical={n_id}/{len(comps)}, max_tc={tc_max_all}, tile_overflow={ovf_max_all}, elapsed={res['elapsed_s']}s",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pre", "post", "wp2"], required=True)
    ap.add_argument("--decoder-dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    configure_deterministic_runtime(seed=args.seed)
    gpu_before = _nvidia_smi_state()
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype=args.decoder_dtype)
    sam_model = get_shared_fast_sam2(device="cuda")

    suites = []
    if args.mode == "pre":
        suites.append(run_suite("pudding_200f_isolated_pre", "008_pudding_box", 200, 2, True, args.seed, xf, rm, sam_model))
        suites.append(run_suite("pudding_200f_default_pre", "008_pudding_box", 200, 2, False, args.seed, xf, rm, sam_model))
    elif args.mode == "post":
        suites.append(run_suite("pudding_200f_isolated_10x", "008_pudding_box", 200, 10, True, args.seed, xf, rm, sam_model))
        suites.append(run_suite("pudding_1316f_isolated_3x", "008_pudding_box", None, 3, True, args.seed, xf, rm, sam_model))
        suites.append(run_suite("b_hard_isolated_3x", "005_tomato_soup_can_008_pudding_box_hard", None, 3, True, args.seed, xf, rm, sam_model))
    else:
        suites.append(run_suite("pudding_1316f_full_5x", "008_pudding_box", None, 5, False, args.seed, xf, rm, sam_model))
        suites.append(run_suite("b_hard_1587f_full_3x", "005_tomato_soup_can_008_pudding_box_hard", None, 3, False, args.seed, xf, rm, sam_model))
        suites.append(run_suite("k3_ymt_full_3x", "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box", None, 3, False, args.seed, xf, rm, sam_model))

    gpu_after = _nvidia_smi_state()
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--short"], cwd=str(_REPO_ROOT), text=True).strip())
    report = {
        "mode": args.mode,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "seed": args.seed,
        "decoder_dtype": rm.decoder_dtype,
        "deterministic_algorithms_warn_only": False,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "all_passed": all(s["all_bit_identical"] and (s["tile_overflow_max"] in (0, None)) for s in suites),
        "suites": suites,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (all_passed={report['all_passed']})")


if __name__ == "__main__":
    main()
