"""Probe #5 (#140): True Multi-Object Throughput Scaling (K=1, 3, 5, 7) on REAL scenes.

Zero duplicate/cloned masks:
  - HOPE scene_0001 (K_vis=19 real distinct objects): K = 1, 3, 5, 7
  - DexYCB 20201002_104827 (K_vis=5 real distinct objects): K = 5
Compares v15.2 (A0) vs V4 (A0) vs V4 (A8) in BOTH:
  - async FG (non-blocking foreground)
  - full inline (sync_events=True)
Breaks down XFeat forward ms vs Surfel-EM ms vs durable verifier/ledger ms.
Appends results into results/vnext_v4/v4_deep_diagnostics.json['probe5_multi_object_scaling'].
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bayessurfel_v15.tracker_v15 as tv15
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_vnext_hard_suite import _load_dexycb_K


def _bench_cfg(K_mat, H, W, frames_rgb, frames_d, init_masks, cfg, xf, rm, sam, *, n_warm=5):
    tv15.configure_deterministic_runtime(seed=2026)
    K_obj = len(init_masks)
    trk = tv15.BayesSurfelV15Tracker(K_mat, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")

    acc = {"xfeat_ms": 0.0, "em_ms": 0.0, "ver_ms": 0.0, "n_steps": 0, "xf_calls": 0}
    orig_xf = trk.xfeat.extract_crops_batch_v1
    orig_em = trk._run_5ch_solver
    orig_ver = trk._eval_inline_verifier_obj

    def _w_xf(*a, **kw):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = orig_xf(*a, **kw)
        torch.cuda.synchronize(); acc["xfeat_ms"] += (time.perf_counter() - t0) * 1e3
        acc["xf_calls"] += 1
        return out

    def _w_em(*a, **kw):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = orig_em(*a, **kw)
        torch.cuda.synchronize(); acc["em_ms"] += (time.perf_counter() - t0) * 1e3
        return out

    def _w_ver(*a, **kw):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = orig_ver(*a, **kw)
        torch.cuda.synchronize(); acc["ver_ms"] += (time.perf_counter() - t0) * 1e3
        return out

    trk.xfeat.extract_crops_batch_v1 = _w_xf
    trk._run_5ch_solver = _w_em
    trk._eval_inline_verifier_obj = _w_ver

    tms = []
    ovf = 0
    try:
        for oi, mk in enumerate(init_masks):
            trk.initialize_object(oi, frames_rgb[0], frames_d[0], mk, frame_id=0, init_sam2=True)
        for f in range(1, len(frames_rgb)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            trk.step(frames_rgb[f], frames_d[f])
            torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1e3
            if f > n_warm:
                tms.append(dt)
                acc["n_steps"] += 1
            elif f == n_warm:
                acc["xfeat_ms"] = acc["em_ms"] = acc["ver_ms"] = 0.0
                acc["xf_calls"] = 0
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
    finally:
        trk.xfeat.extract_crops_batch_v1 = orig_xf
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    a = np.asarray(tms, dtype=np.float64)
    mean_ms = float(a.mean())
    p95_ms = float(np.percentile(a, 95))
    ns = max(1, acc["n_steps"])
    return {
        "K": K_obj,
        "n_frames_timed": int(len(tms)),
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "fps": round(1000.0 / max(1e-6, mean_ms), 1),
        "xfeat_ms_per_f": round(acc["xfeat_ms"] / ns, 2),
        "xfeat_calls_per_f": round(acc["xf_calls"] / ns, 2),
        "em_ms_per_f": round(acc["em_ms"] / ns, 2),
        "verifier_ms_per_f": round(acc["ver_ms"] / ns, 2),
        "ovf_max": ovf,
    }


def main() -> None:
    ext = Path(os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6"))
    diag_path = Path("results/vnext_v4/v4_deep_diagnostics.json")
    n_frames = 60

    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    # Load real HOPE scene_0001 (K_vis=19 real distinct objects!)
    sd = ext / "hope_video" / "hope_video" / "scene_0001"
    md = ext / "hope_video" / "meshes" / "eval"
    seq_h = HopeVideoSequence(sd, load_images=True)
    o0 = seq_h.get_frame_causal(0); gt0 = seq_h.get_gt_eval_only(0)
    meshes = {c: load_hope_mesh_m(md / f"{c}.obj") for c in sorted(gt0) if (md / f"{c}.obj").is_file()}
    m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
    ranked = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)
    rgbs_h = [seq_h.get_frame_causal(f)["rgb"] for f in range(min(n_frames, seq_h.num_frames))]
    deps_h = [seq_h.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(min(n_frames, seq_h.num_frames))]
    H, W = rgbs_h[0].shape[:2]

    # Load real DexYCB 20201002_104827 (K_vis=5 real distinct objects!)
    import yaml
    dex_root = ext / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    dcam = dex_root / "20201002-subject-08" / "20201002_104827" / "836212060125"
    seq_d = DexYCBOneViewSequence(dcam, K_d, load_images=True)
    meta_d = yaml.safe_load(open(dcam.parent / "meta.yml"))
    lb0_d = np.load(dcam / "labels_000000.npz")
    masks_d = [(lb0_d["seg"] == y).astype(np.uint8) for y in meta_d["ycb_ids"] if int((lb0_d["seg"] == y).sum()) >= 200]
    rgbs_d = [seq_d.get_frame_causal(f)["rgb"] for f in range(min(n_frames, seq_d.num_frames))]
    deps_d = [seq_d.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(min(n_frames, seq_d.num_frames))]

    cfgs = [
        ("v15_A0_async", lambda: tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v4=False)),
        ("v15_A0_inline", lambda: tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=False)),
        ("v4_A0_async_nb", lambda: tv15.V15Config(ablation_mode="A0", sync_events=False, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02, v4_paced_30hz=True)),
        ("v4_A0_inline", lambda: tv15.V15Config(ablation_mode="A0", sync_events=True, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02)),
        ("v4_A8_inline", lambda: tv15.V15Config(ablation_mode="A8", sync_events=True, use_vnext_v4=True, v4_mode="full", v4_w_lnorm=0.02)),
    ]

    hope_scaling = {}
    for K in (1, 3, 5, 7):
        mks = [(m0s[c] > 0).astype(np.uint8) for c in ranked[:K]]
        hope_scaling[f"K={K}"] = {}
        for cname, cfn in cfgs:
            r = _bench_cfg(o0["K"], H, W, rgbs_h, deps_h, mks, cfn(), xf, rm, sam)
            hope_scaling[f"K={K}"][cname] = r
            print(f"  [HOPE0001 K={K} {cname}] {r['mean_ms']}/{r['p95_ms']} ms ({r['fps']} FPS) xf={r['xfeat_ms_per_f']}ms ({r['xfeat_calls_per_f']}c) em={r['em_ms_per_f']}ms ver={r['verifier_ms_per_f']}ms ovf={r['ovf_max']}", flush=True)

    dex_scaling = {}
    for cname, cfn in cfgs:
        r = _bench_cfg(K_d, 480, 640, rgbs_d, deps_d, masks_d, cfn(), xf, rm, sam)
        dex_scaling[cname] = r
        print(f"  [DEX104827 K={len(masks_d)} {cname}] {r['mean_ms']}/{r['p95_ms']} ms ({r['fps']} FPS) xf={r['xfeat_ms_per_f']}ms ({r['xfeat_calls_per_f']}c) em={r['em_ms_per_f']}ms ver={r['verifier_ms_per_f']}ms ovf={r['ovf_max']}", flush=True)

    p5 = {
        "protocol": "Probe #5 (#140): Real multi-object scaling K=1,3,5,7 (HOPE scene_0001, zero cloned masks) + DexYCB 20201002_104827 K=5",
        "hope_scene_0001_objs_top7": ranked[:7],
        "hope_scene_0001": hope_scaling,
        "dexycb_104827_K5": dex_scaling,
    }
    Path("results/vnext_v4/probe5_multi_object.json").write_text(json.dumps(p5, indent=2) + "\n")
    if diag_path.is_file():
        d = json.loads(diag_path.read_text())
        d["probe5_multi_object_scaling"] = p5
        diag_path.write_text(json.dumps(d, indent=2) + "\n")
        print(f"APPENDED probe5_multi_object_scaling into {diag_path}", flush=True)
    else:
        print(f"WROTE results/vnext_v4/probe5_multi_object.json (main JSON not ready yet)", flush=True)


if __name__ == "__main__":
    main()
