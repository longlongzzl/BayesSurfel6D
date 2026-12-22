"""D3-D4 Speed Cuts Verification & Regression Gate Suite (#170).

Writes results/vnext_v5/v5_d3d4_speed.json:
  1. Real Multi-Object Scaling Ladder (HOPE0001 K=1,3,5,7,10 + DEX104827 K=5;
     async FG mean/p95 ms & FPS, drained E2E mean/p95 ms & FPS, xf/dt/sam/em/wr/lc/oth).
  2. Serial vs Overlap SAM parity (v5_sam_overlap=False vs True on HOPE0001 K=5 & bleach0_async).
  3. Accuracy & Mandate #100 regression gates:
     - HOPE 10/10 (inline top-3)
     - YMT hard 3 (inline, check 0 false MOVING!)
     - bleach0_async (A0 == A8 == V5a)
     - AP13 inline (A0 == A8)
     - HOPE scene_0003 inline (A0 == A8)
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bayessurfel_v15.tracker_v15 as tv15
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_vnext_hard_suite import YMT_HARD3, _load_dexycb_K
from benchmarks.eval_vnext_v4 import _run_eoat_one, _run_ho3d_one, _run_hope_one, _run_ymt_one

V5A_BLEACH_ASYNC_HASH = "91b3c514d5004dc5c5db37e76faaba379ff19f5454999f219647c87eebf7952d"


def _h_poses(pl: list[list[np.ndarray]]) -> str:
    h = hashlib.sha256()
    for fp in pl:
        for p in fp:
            h.update(np.ascontiguousarray(p, dtype=np.float32).tobytes())
    return h.hexdigest()


def _bench_one(K_mat, H, W, rgbs, deps, init_masks, xf, rm, sam, *, sam_overlap: bool = True, seed: int = 2026, n_warm: int = 5) -> dict:
    K_obj = len(init_masks)
    cfg = tv15.V15Config(
        ablation_mode="A0", sync_events=False, use_vnext_v5=True,
        v5_lean=True, v5_paced_30hz=False, v5_sam_overlap=sam_overlap,
    )
    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(K_mat, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")

    leg_xf = 0
    orig_leg = trk.xfeat.extract_crops_batch_v1

    def _w_leg(*a, **kw):
        nonlocal leg_xf
        leg_xf += 1
        return orig_leg(*a, **kw)

    trk.xfeat.extract_crops_batch_v1 = _w_leg
    tms, pl, ovf = [], [], 0
    st_warm = None
    try:
        for oi, mk in enumerate(init_masks):
            trk.initialize_object(oi, rgbs[0], deps[0], mk, frame_id=0, init_sam2=True)
        t_e2e0 = time.perf_counter()
        for f in range(1, len(rgbs)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1e3
            pl.append([np.asarray(p, dtype=np.float32) for p in poses])
            if f > n_warm:
                tms.append(dt)
            elif f == n_warm:
                st_warm = dict(trk._v5_lean_stats)
                leg_xf = 0
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
        t_dr0 = time.perf_counter()
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        torch.cuda.synchronize()
        drain_ms = (time.perf_counter() - t_dr0) * 1e3
        e2e_ms = (time.perf_counter() - t_e2e0) * 1e3
        st_end = dict(trk._v5_lean_stats)
        v5_calls = int(trk._v5_xfeat_calls)
    finally:
        trk.xfeat.extract_crops_batch_v1 = orig_leg
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    a = np.asarray(tms, dtype=np.float64)
    fg_mean = float(a.mean())
    fg_p95 = float(np.percentile(a, 95))
    st_warm = st_warm or {}
    d = {k: float(st_end.get(k, 0.0)) - float(st_warm.get(k, 0.0)) for k in ("xfeat_ms", "dt_cam_ms", "sam_ms", "em_ms", "writer_ms", "lifecycle_ms", "n_steps")}
    ns = max(1.0, d["n_steps"])
    sum_parts = (d["xfeat_ms"] + d["dt_cam_ms"] + d["sam_ms"] + d["em_ms"] + d["writer_ms"] + d["lifecycle_ms"]) / ns
    e2e_f = e2e_ms / max(1, len(rgbs) - 1)
    return {
        "K": K_obj, "sam_overlap": sam_overlap, "hash": _h_poses(pl),
        "n_frames_step": len(rgbs) - 1, "n_frames_timed": len(tms),
        "fg_mean_ms": round(fg_mean, 2), "fg_p95_ms": round(fg_p95, 2), "fg_fps": round(1000.0 / max(1e-6, fg_mean), 1),
        "e2e_drained_ms_per_f": round(e2e_f, 2), "e2e_drained_fps": round(1000.0 / max(1e-6, e2e_f), 1),
        "drain_ms": round(drain_ms, 2),
        "xfeat_ms_per_f": round(d["xfeat_ms"] / ns, 2),
        "dt_cam_ms_per_f": round(d["dt_cam_ms"] / ns, 2),
        "sam_ms_per_f": round(d["sam_ms"] / ns, 2),
        "em_ms_per_f": round(d["em_ms"] / ns, 2),
        "writer_ms_per_f": round(d["writer_ms"] / ns, 2),
        "lifecycle_ms_per_f": round(d["lifecycle_ms"] / ns, 2),
        "other_ms_per_f": round(fg_mean - sum_parts, 2),
        "v5_xfeat_calls_per_f": round(v5_calls / max(1, len(rgbs) - 1), 4),
        "legacy_xfeat_calls_per_f": round(leg_xf / max(1, len(tms)), 3),
        "ovf_max": ovf,
    }


def main() -> None:
    ext = Path(os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6"))
    seed = 2026
    t0 = time.perf_counter()
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)
    ovf_global = 0

    # 1. Real Multi-Object Scaling Ladder (HOPE0001 K=1,3,5,7,10 + DEX104827 K=5)
    print("=== [1/3] Scaling Ladder (HOPE0001 K=1..10, DEX104827 K=5) ===", flush=True)
    n_sc = 60
    hope_root = ext / "hope_video" / "hope_video"
    md = ext / "hope_video" / "meshes" / "eval"
    sh1 = HopeVideoSequence(hope_root / "scene_0001", load_images=True)
    o0 = sh1.get_frame_causal(0); gt0 = sh1.get_gt_eval_only(0)
    meshes1 = {c: load_hope_mesh_m(md / f"{c}.obj") for c in sorted(gt0) if (md / f"{c}.obj").is_file()}
    m0s1 = render_zbuffer_masks_t0(gt0, meshes1, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
    ranked1 = sorted(m0s1.keys(), key=lambda k: int(m0s1[k].sum()), reverse=True)
    rgbs_h = [sh1.get_frame_causal(f)["rgb"] for f in range(min(n_sc, sh1.num_frames))]
    deps_h = [sh1.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(min(n_sc, sh1.num_frames))]

    hope_scale = {}
    for K in (1, 3, 5, 7, 10):
        mks = [(m0s1[c] > 0).astype(np.uint8) for c in ranked1[:K]]
        sr = _bench_one(o0["K"], rgbs_h[0].shape[0], rgbs_h[0].shape[1], rgbs_h, deps_h, mks, xf, rm, sam, sam_overlap=True, seed=seed)
        ovf_global = max(ovf_global, sr["ovf_max"])
        hope_scale[f"K={K}"] = sr
        print(f"  [HOPE0001 K={K:2d}] FG={sr['fg_mean_ms']}/{sr['fg_p95_ms']}ms ({sr['fg_fps']} FPS) E2E={sr['e2e_drained_ms_per_f']}ms ({sr['e2e_drained_fps']} FPS) | xf={sr['xfeat_ms_per_f']} dt={sr['dt_cam_ms_per_f']} sam={sr['sam_ms_per_f']} em={sr['em_ms_per_f']} wr={sr['writer_ms_per_f']} lc={sr['lifecycle_ms_per_f']} oth={sr['other_ms_per_f']} ovf={sr['ovf_max']}", flush=True)

    # Serial vs Overlap parity on HOPE0001 K=5
    mks5 = [(m0s1[c] > 0).astype(np.uint8) for c in ranked1[:5]]
    sr_ser = _bench_one(o0["K"], rgbs_h[0].shape[0], rgbs_h[0].shape[1], rgbs_h, deps_h, mks5, xf, rm, sam, sam_overlap=False, seed=seed)
    ovf_global = max(ovf_global, sr_ser["ovf_max"])
    print(f"  [HOPE0001 K= 5 SERIAL] FG={sr_ser['fg_mean_ms']}/{sr_ser['fg_p95_ms']}ms sam={sr_ser['sam_ms_per_f']} equal_overlap={sr_ser['hash'] == hope_scale['K=5']['hash']}", flush=True)

    dex_root = ext / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    dcam = dex_root / "20201002-subject-08" / "20201002_104827" / "836212060125"
    seq_d = DexYCBOneViewSequence(dcam, K_d, load_images=True)
    meta_d = yaml.safe_load(open(dcam.parent / "meta.yml"))
    lb0_d = np.load(dcam / "labels_000000.npz")
    masks_d = [(lb0_d["seg"] == y).astype(np.uint8) for y in meta_d["ycb_ids"] if int((lb0_d["seg"] == y).sum()) >= 200]
    rgbs_d = [seq_d.get_frame_causal(f)["rgb"] for f in range(min(n_sc, seq_d.num_frames))]
    deps_d = [seq_d.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(min(n_sc, seq_d.num_frames))]
    dex_scale = _bench_one(K_d, 480, 640, rgbs_d, deps_d, masks_d, xf, rm, sam, sam_overlap=True, seed=seed)
    ovf_global = max(ovf_global, dex_scale["ovf_max"])
    print(f"  [DEX104827 K={len(masks_d)}] FG={dex_scale['fg_mean_ms']}/{dex_scale['fg_p95_ms']}ms ({dex_scale['fg_fps']} FPS) E2E={dex_scale['e2e_drained_ms_per_f']}ms | xf={dex_scale['xfeat_ms_per_f']} dt={dex_scale['dt_cam_ms_per_f']} sam={dex_scale['sam_ms_per_f']} em={dex_scale['em_ms_per_f']} wr={dex_scale['writer_ms_per_f']} lc={dex_scale['lifecycle_ms_per_f']} oth={dex_scale['other_ms_per_f']} ovf={dex_scale['ovf_max']}", flush=True)

    # 2. Accuracy regression gates (HOPE 10/10, YMT hard 3)
    print("=== [2/3] Accuracy Regression Gates (HOPE 10/10, YMT hard 3) ===", flush=True)
    def _cfg(mode="A0", sync=True, overlap=True):
        return tv15.V15Config(ablation_mode=mode, sync_events=sync, use_vnext_v5=True, v5_lean=True, v5_sam_overlap=overlap)

    ymt = {}
    ymt_false_m = 0
    for sn in YMT_HARD3:
        r, h, _, o, aud = _run_ymt_one(sn, _cfg("A0", True), xf, rm, sam, seed)
        ovf_global = max(ovf_global, o)
        st = aud.get("v5_lean_stats") or {}
        cm = int(st.get("cam_moving", 0))
        ymt_false_m += cm
        ymt[sn] = {"add": r["mean_add_vocap"], "adds": r["mean_adds_vocap"], "ms": r["step_mean_ms"], "hash": h, "ovf": o,
                   "cam": {"STATIC": int(st.get("cam_static", 0)), "MOVING": cm, "UNKNOWN": int(st.get("cam_unknown", 0))}}
        print(f"  [YMT {sn[:18]:18s}] ADD={r['mean_add_vocap']:5.2f}/{r['mean_adds_vocap']:5.2f} ms={r['step_mean_ms']} cam={ymt[sn]['cam']} ovf={o}", flush=True)

    hope = {}
    h_h3_a0 = None
    for sn in sorted(p.name for p in hope_root.iterdir() if p.is_dir() and p.name.startswith("scene_")):
        r, h, _, o, aud = _run_hope_one(ext, sn, _cfg("A0", True), xf, rm, sam, seed)
        ovf_global = max(ovf_global, o)
        st = aud.get("v5_lean_stats") or {}
        hope[sn] = {"add": r["mean_add_vocap"], "adds": r["mean_adds_vocap"], "ms": r["step_mean_ms"], "hash": h, "ovf": o,
                    "cam": {"STATIC": int(st.get("cam_static", 0)), "MOVING": int(st.get("cam_moving", 0)), "UNKNOWN": int(st.get("cam_unknown", 0))}}
        if sn == "scene_0003":
            h_h3_a0 = h
        print(f"  [HOPE {sn}] ADD={r['mean_add_vocap']:5.2f}/{r['mean_adds_vocap']:5.2f} ms={r['step_mean_ms']} cam={hope[sn]['cam']} ovf={o}", flush=True)

    # 3. Mandate #100 & Serial-vs-Overlap parity
    print("=== [3/3] Mandate #100 + Serial-vs-Overlap Parity ===", flush=True)
    r_bl_a0, h_bl_a0, _, o1, _ = _run_eoat_one("bleach0", _cfg("A0", False, True), xf, rm, sam, seed)
    r_bl_a8, h_bl_a8, _, o2, _ = _run_eoat_one("bleach0", _cfg("A8", False, True), xf, rm, sam, seed)
    r_bl_ser, h_bl_ser, _, o3, _ = _run_eoat_one("bleach0", _cfg("A0", False, False), xf, rm, sam, seed)
    r_ap_a0, h_ap_a0, _, o4 = _run_ho3d_one("AP13", _cfg("A0", True), xf, rm, sam, seed)
    r_ap_a8, h_ap_a8, _, o5 = _run_ho3d_one("AP13", _cfg("A8", True), xf, rm, sam, seed)
    r_h3_a8, h_h3_a8, _, o6, _ = _run_hope_one(ext, "scene_0003", _cfg("A8", True), xf, rm, sam, seed)
    ovf_global = max(ovf_global, o1, o2, o3, o4, o5, o6)

    parity = {
        "ap13_inline": {"A0": h_ap_a0, "A8": h_ap_a8, "equal": h_ap_a0 == h_ap_a8, "add": r_ap_a0["add_vocap"]},
        "bleach0_async": {
            "A0": h_bl_a0, "A8": h_bl_a8, "serial": h_bl_ser,
            "equal_a0_a8": h_bl_a0 == h_bl_a8,
            "equal_serial_overlap": h_bl_a0 == h_bl_ser,
            "matches_v5a": h_bl_a0 == V5A_BLEACH_ASYNC_HASH,
            "add": r_bl_a0["add_vocap"], "adds": r_bl_a0["adds_vocap"],
            "ms_a0": r_bl_a0["step_mean_ms"], "ms_a8": r_bl_a8["step_mean_ms"], "ms_serial": r_bl_ser["step_mean_ms"],
        },
        "hope_0003_inline": {"A0": h_h3_a0, "A8": h_h3_a8, "equal": h_h3_a0 == h_h3_a8, "add": r_h3_a8["mean_add_vocap"]},
        "hope_0001_k5_serial_vs_overlap": {
            "overlap": hope_scale["K=5"]["hash"], "serial": sr_ser["hash"],
            "equal": hope_scale["K=5"]["hash"] == sr_ser["hash"],
            "fg_ms_overlap": hope_scale["K=5"]["fg_mean_ms"], "fg_ms_serial": sr_ser["fg_mean_ms"],
        },
    }
    summary = {
        "hope_10_inline": {"add": round(float(np.mean([v["add"] for v in hope.values()])), 2), "adds": round(float(np.mean([v["adds"] for v in hope.values()])), 2)},
        "ymt_hard3_inline": {"add": round(float(np.mean([v["add"] for v in ymt.values()])), 2), "adds": round(float(np.mean([v["adds"] for v in ymt.values()])), 2), "false_moving": ymt_false_m},
        "mandate_100_all_equal": parity["ap13_inline"]["equal"] and parity["bleach0_async"]["equal_a0_a8"] and parity["hope_0003_inline"]["equal"],
        "serial_overlap_all_equal": parity["bleach0_async"]["equal_serial_overlap"] and parity["hope_0001_k5_serial_vs_overlap"]["equal"],
        "ovf_max_global": ovf_global,
    }
    print("=== D3-D4 SUMMARY ===", json.dumps(summary, indent=2), flush=True)
    print("=== D3-D4 PARITY ===", json.dumps(parity, indent=2), flush=True)

    out_path = Path("results/vnext_v5/v5_d3d4_speed.json")
    out_path.write_text(json.dumps({
        "protocol": "V5-Lean D3-D4 Speed Cuts Verification (#170: Cuts 1-4, K=1..10 ladder, serial==overlap, accuracy & Mandate #100)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "scaling_hope_scene_0001": hope_scale,
        "scaling_hope_scene_0001_k5_serial": sr_ser,
        "scaling_dexycb_104827": dex_scale,
        "ymt_hard3_inline": ymt,
        "hope_10_inline": hope,
        "parity": parity,
    }, indent=2) + "\n")
    print(f"=== SAVED {out_path} ({round(time.perf_counter()-t0, 2)}s) ===", flush=True)


if __name__ == "__main__":
    main()
