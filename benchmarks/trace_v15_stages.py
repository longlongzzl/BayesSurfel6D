"""Exclusive RTX 5090 timing & tile-occupancy tracer for tile-bin + E-step at K=1 and K=3."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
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
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config


def trace_seq(seq_name: str, max_frames: int, xf, rm, sam_model) -> dict:
    ymt_root = _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Real"
    models_root = _REPO_ROOT / "datasets" / "YCBMultiTrack" / "YCBMultiTrack-Models"
    seq = YCBMultiTrackSequence(str(ymt_root / seq_name), str(models_root))
    n_f = min(seq.num_frames, max_frames)
    rgbs = [seq.get_rgb(f) for f in range(n_f)]
    deps = [seq.get_depth(f) for f in range(n_f)]
    K_obj = len(seq.objects)
    H, W = rgbs[0].shape[:2]

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = V15Config()
    trk = BayesSurfelV15Tracker(seq.K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")

    # Instrument CUDA events around _bin_and_estep (or legacy k_proj + k_estep)
    ev_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    tc_max_list: list[int] = []
    tc_gt128_list: list[int] = []
    orig_launch = trk.cuda.launch
    has_csr = hasattr(trk, "_bin_and_estep")
    if has_csr:
        orig_bin = trk._bin_and_estep

        def timed_bin(*args, **kwargs):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            out = orig_bin(*args, **kwargs)
            e.record()
            ev_pairs.append((s, e))
            return out

        trk._bin_and_estep = timed_bin
    else:
        pending_start: dict[str, torch.cuda.Event | None] = {"s": None}

        def timed_launch(fn, grid, block, args, stream_ptr):
            if fn == trk.cuda.k_proj:
                s = torch.cuda.Event(enable_timing=True)
                s.record()
                pending_start["s"] = s
                return orig_launch(fn, grid, block, args, stream_ptr)
            if fn == trk.cuda.k_estep and pending_start["s"] is not None:
                out = orig_launch(fn, grid, block, args, stream_ptr)
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                ev_pairs.append((pending_start["s"], e))
                pending_start["s"] = None
                return out
            return orig_launch(fn, grid, block, args, stream_ptr)

        trk.cuda.launch = timed_launch

    for f in range(n_f):
        entrants = [m for m, o in enumerate(seq.objects) if (not trk.initialized[m]) and seq.observable[o][f]]
        if entrants:
            if K_obj > 1 and trk.sam_mgr is not None:
                ent_masks = {m: seq.get_mask(f, seq.objects[m]) for m in entrants}
                disj = trk.sam_mgr.init_objects_from_masks(ent_masks, rgbs[f], frame_id=f, depth_m=deps[f])
                for m in entrants:
                    trk.initialize_object(m, rgbs[f], deps[f], disj[m], frame_id=f, init_sam2=False)
            else:
                for m in entrants:
                    trk.initialize_object(m, rgbs[f], deps[f], seq.get_mask(f, seq.objects[m]), frame_id=f, init_sam2=True)
        active_non_ent = [m for m in range(K_obj) if trk.initialized[m] and m not in entrants]
        if active_non_ent:
            trk.step(rgbs[f], deps[f], skip_obj_ids=entrants)
            torch.cuda.synchronize()
            tc = trk.bufs["tile_counts"]
            tc_max_list.append(int(tc.max().item()))
            tc_gt128_list.append(int((tc > 128).sum().item()))

    torch.cuda.synchronize()
    # Skip first 5 warmup calls
    ms = [s.elapsed_time(e) for s, e in ev_pairs[5:]]
    trk.close()
    arr = np.asarray(ms, dtype=np.float64)
    return {
        "seq": seq_name,
        "k_obj": K_obj,
        "n_frames": n_f,
        "has_csr": has_csr,
        "n_bin_estep_calls": len(ms),
        "tile_estep_mean_ms": round(float(arr.mean()), 4) if len(arr) else None,
        "tile_estep_p50_ms": round(float(np.percentile(arr, 50)), 4) if len(arr) else None,
        "tile_estep_p95_ms": round(float(np.percentile(arr, 95)), 4) if len(arr) else None,
        "tile_estep_p99_ms": round(float(np.percentile(arr, 99)), 4) if len(arr) else None,
        "max_tile_count": max(tc_max_list) if tc_max_list else 0,
        "gt128_frames": sum(1 for v in tc_gt128_list if v > 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=200)
    args = ap.parse_args()

    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda")
    sam_model = get_shared_fast_sam2(device="cuda")

    k3_seq = "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"
    reports = [
        trace_seq("008_pudding_box", args.max_frames, xf, rm, sam_model),
        trace_seq("005_tomato_soup_can_008_pudding_box_hard", args.max_frames, xf, rm, sam_model),
        trace_seq(k3_seq, args.max_frames, xf, rm, sam_model),
    ]
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(_REPO_ROOT), text=True).strip()
    out = {"git_head": git_head, "results": reports}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for r in reports:
        print(f"TRACE {r['seq']} (K={r['k_obj']}, csr={r['has_csr']}): "
              f"mean={r['tile_estep_mean_ms']} p50={r['tile_estep_p50_ms']} "
              f"p95={r['tile_estep_p95_ms']} p99={r['tile_estep_p99_ms']} ms, max_tc={r['max_tile_count']}")


if __name__ == "__main__":
    main()
