"""WP-7A Endpoint T (G5): 10-minute accelerated GC soak comparing default vs tuned Gen-2 GC on K=1 & K=3."""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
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
from benchmarks.eval_v14_all33_frozen import ROOT_MODELS, ROOT_YMT


def _rss_mib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _run_phase(seq_name: str, duration_s: float, tuned_gc: bool, xf, rm, sam_model, *, seed: int = 2026) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{seq_name}", ROOT_MODELS)
    n_f = min(seq.num_frames, 250)
    rgbs = [seq.get_rgb(f) for f in range(n_f)]
    deps = [seq.get_depth(f) for f in range(n_f)]
    m0s = [seq.get_mask(0, o) for o in seq.objects]
    K_obj = len(seq.objects)
    H, W = rgbs[0].shape[:2]

    orig_thresh = gc.get_threshold()
    gc.collect()
    if tuned_gc:
        gc.freeze()
        gc.set_threshold(5000, 20, 100)  # Defer Gen-2 spikes during real-time loop
    else:
        gc.set_threshold(700, 10, 10)

    cfg = V15Config(ablation_mode="A8", sync_events=True)
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")
    step_ms: list[float] = []
    rss_start = _rss_mib()
    vram_start = float(torch.cuda.memory_allocated() / (1024 ** 2))
    try:
        for oid, m0 in enumerate(m0s):
            ok = trk.initialize_object(oid, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True)
            assert ok
        t_begin = time.perf_counter()
        idx = 1
        while (time.perf_counter() - t_begin) < duration_s:
            f = idx % n_f
            if f == 0:
                f = 1
            t0 = time.perf_counter()
            trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t0) * 1e3)
            if tuned_gc and (idx % 300 == 0):
                gc.collect(0)
            idx += 1
        gc_s = trk.gc_stats()
        wall_s = time.perf_counter() - t_begin
    finally:
        trk.close()
        del trk
        torch.cuda.empty_cache()
        if tuned_gc:
            gc.unfreeze()
        gc.set_threshold(*orig_thresh)

    rss_end = _rss_mib()
    vram_end = float(torch.cuda.memory_allocated() / (1024 ** 2))
    arr = np.asarray(step_ms, dtype=np.float64)
    return {
        "seq": seq_name, "k_obj": K_obj, "tuned_gc": tuned_gc,
        "wall_s": round(wall_s, 2), "n_steps": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(arr.max()), 3),
        "miss_gt_33_33ms_pct": round(float((arr > 33.33).mean() * 100.0), 3),
        "gc_stats": gc_s,
        "rss_start_mib": round(rss_start, 2),
        "rss_end_mib": round(rss_end, 2),
        "rss_growth_pct": round((rss_end - rss_start) / max(1.0, rss_start) * 100.0, 2),
        "vram_start_mib": round(vram_start, 2),
        "vram_end_mib": round(vram_end, 2),
        "vram_growth_pct": round((vram_end - vram_start) / max(1.0, vram_start) * 100.0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase-s", type=float, default=150.0, help="Seconds per phase (4 phases x 150s = 600s = 10 min)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    configure_deterministic_runtime(seed=2026)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda")

    k1_seq = "008_pudding_box"
    k3_seq = "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"

    phases = [
        ("k1_default_gc", k1_seq, False),
        ("k1_tuned_gc", k1_seq, True),
        ("k3_default_gc", k3_seq, False),
        ("k3_tuned_gc", k3_seq, True),
    ]
    res = {}
    for name, sn, tuned in phases:
        print(f"[GC SOAK] {name} ({sn}, {args.phase_s}s, tuned={tuned})", flush=True)
        r = _run_phase(sn, args.phase_s, tuned, xf, rm, sam_model)
        res[name] = r
        print(f"  -> n={r['n_steps']} mean={r['mean_ms']}ms p95={r['p95_ms']}ms p99={r['p99_ms']}ms max={r['max_ms']}ms gc_max={r['gc_stats']['gen_max_ms']} miss>33.33={r['miss_gt_33_33ms_pct']}%", flush=True)

    report = {
        "total_duration_s": round(sum(v["wall_s"] for v in res.values()), 2),
        "phase_target_s": args.phase_s,
        "phases": res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
