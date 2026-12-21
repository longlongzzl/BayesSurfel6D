"""WP-2 R0-R5 RoMa decoder_dtype ablation (varying ONLY decoder_dtype: BF16 vs FP16 vs FP32)."""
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
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc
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


def _run_ablation_point(label: str, dtype_name: str, seq, rgbs, deps, xf, rm, sam_model, seed: int = 42):
    configure_deterministic_runtime(seed=seed)
    rm.set_decoder_dtype(dtype_name)
    H, W = rgbs[0].shape[:2]
    n_f = len(rgbs)
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=1, cfg=V15Config(), xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")

    roma_ms: list[float] = []
    orig_match = rm.match_pyramids_to_3d

    def timed_match(*args, **kwargs):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        out = orig_match(*args, **kwargs)
        e.record()
        torch.cuda.synchronize()
        roma_ms.append(float(s.elapsed_time(e)))
        return out

    rm.match_pyramids_to_3d = timed_match
    obj = seq.objects[0]
    Toff = seq.get_gt_pose(0, obj)
    assert trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0, obj), frame_id=0, init_sam2=True)
    preds = [Toff.copy()]
    frame_ms = []
    ovf_max = 0
    try:
        for f in range(1, n_f):
            t0 = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            frame_ms.append((time.perf_counter() - t0) * 1000.0)
            preds.append(poses[0] @ Toff)
            ovf = int(trk.bufs["tile_overflow"].max().item())
            ovf_max = max(ovf_max, ovf)
            assert ovf == 0, f"tile_overflow={ovf}"
    finally:
        rm.match_pyramids_to_3d = orig_match
        gc_stats = trk.gc_stats()
        trk.close()

    pv, gv = [], []
    for f in range(n_f):
        if not seq.observable[obj][f]:
            continue
        gt = seq.get_gt_pose(f, obj)
        if gt is not None:
            pv.append(preds[f])
            gv.append(gt)
    pts = seq.model_pts[obj]
    add, adds, _, _ = compute_add_adds_batch(pv, gv, pts)
    add_auc = round(float(compute_bop_auc(add)), 2)
    adds_auc = round(float(compute_bop_auc(adds)), 2)
    ra = np.asarray(roma_ms, dtype=np.float64)
    fa = np.asarray(frame_ms, dtype=np.float64)
    rec = {
        "run": label,
        "decoder_dtype": rm.decoder_dtype,
        "n_frames": n_f,
        "n_eval": len(pv),
        "add_auc": add_auc,
        "adds_auc": adds_auc,
        "n_roma_matches": len(roma_ms),
        "roma_mean_ms": round(float(ra.mean()), 3) if len(ra) else None,
        "roma_p95_ms": round(float(np.percentile(ra, 95)), 3) if len(ra) else None,
        "frame_mean_ms": round(float(fa.mean()), 3) if len(fa) else None,
        "frame_p95_ms": round(float(np.percentile(fa, 95)), 3) if len(fa) else None,
        "tile_overflow_max": ovf_max,
        "gc": gc_stats,
    }
    print(f"[{label}] dtype={rm.decoder_dtype}: ADD={add_auc:.2f} ADD-S={adds_auc:.2f} | "
          f"roma={rec['roma_mean_ms']}/{rec['roma_p95_ms']} ms (n={len(roma_ms)}) | "
          f"frame={rec['frame_mean_ms']}/{rec['frame_p95_ms']} ms | ovf={ovf_max}", flush=True)
    return rec, np.stack(preds, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq", default="008_pudding_box")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = full sequence")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    configure_deterministic_runtime(seed=args.seed)
    gpu_before = _nvidia_smi_state()
    ymt_root = _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Real"
    models_root = _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Models"
    seq = YCBMultiTrackSequence(str(ymt_root / args.seq), str(models_root))
    n_f = seq.num_frames if args.max_frames <= 0 else min(seq.num_frames, args.max_frames)
    rgbs = [seq.get_rgb(f) for f in range(n_f)]
    deps = [seq.get_depth(f) for f in range(n_f)]

    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda")

    plan = [
        ("R0", "bfloat16"), ("R1", "bfloat16"),
        ("R2", "float16"),  ("R3", "float16"),
        ("R4", "float32"),  ("R5", "float32"),
    ]
    runs = []
    by_dtype: dict[str, list[tuple[dict, np.ndarray]]] = {}
    for label, dt in plan:
        rec, arr = _run_ablation_point(label, dt, seq, rgbs, deps, xf, rm, sam_model, seed=args.seed)
        runs.append(rec)
        by_dtype.setdefault(dt, []).append((rec, arr))

    summary = {}
    for dt, items in by_dtype.items():
        (r_a, p_a), (r_b, p_b) = items[0], items[1]
        bit_eq = bool(np.array_equal(p_a, p_b))
        max_abs = float(np.max(np.abs(p_a - p_b)))
        summary[dt] = {
            "bit_identical": bit_eq,
            "max_abs_diff": max_abs,
            "add_auc": r_a["add_auc"],
            "adds_auc": r_a["adds_auc"],
            "roma_mean_ms": round(0.5 * (r_a["roma_mean_ms"] + r_b["roma_mean_ms"]), 3) if r_a["roma_mean_ms"] is not None else None,
            "roma_p95_ms": round(0.5 * (r_a["roma_p95_ms"] + r_b["roma_p95_ms"]), 3) if r_a["roma_p95_ms"] is not None else None,
        }

    best_add = max(v["add_auc"] for v in summary.values())
    best_adds = max(v["adds_auc"] for v in summary.values())
    eligible = [
        (v["roma_mean_ms"] if v["roma_mean_ms"] is not None else 1e9, dt)
        for dt, v in summary.items()
        if v["bit_identical"] and (best_add - v["add_auc"] <= 0.5) and (best_adds - v["adds_auc"] <= 0.5)
    ]
    chosen = min(eligible)[1] if eligible else None

    gpu_after = _nvidia_smi_state()
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip()
    out = {
        "git_head": git_head,
        "seq": args.seq,
        "n_frames": n_f,
        "seed": args.seed,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "best_add_auc": best_add,
        "best_adds_auc": best_adds,
        "chosen_decoder_dtype": chosen,
        "selection_rule": "Fastest mode that is bitwise-repeatable and within 0.5 pp of best ADD & ADD-S AUC.",
        "summary_by_dtype": summary,
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"CHOSEN decoder_dtype={chosen} (best ADD={best_add:.2f}, ADD-S={best_adds:.2f}) -> {args.out}")


if __name__ == "__main__":
    main()
