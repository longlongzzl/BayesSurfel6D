"""BayesSurfel-vNext V5-Lean Full Verification & Multi-Object Scaling Suite (#156).

Runs on 1x RTX 5090 with strict WP-1/2 determinism (warn_only=False, CUBLAS_WORKSPACE_CONFIG=:4096:8,
PYTHONHASHSEED=42, sticky ovf_max==0, zero post-t0 GT into trk.step):
  1. Full Hard-Dynamic Suite (V5-Lean A0, exact #104/V4 protocol via eval_vnext_v4 helpers):
     - EOAT hard 3 (inline & async30)
     - HO3D hard 4 (inline)
     - YMT hard 3 (inline)
     - HOPE 10/10 (inline, top-3 largest objects per scene)
     - DexYCB grasped 20 (inline)
  2. Mandate #100 bit-exact parity (V5_A8 == V5_A0, 0 byte diff):
     - HO3D AP13 (inline)
     - EOAT bleach0_async (sync_events=False, v5_paced_30hz=False) + compare vs V5a hash!
     - HOPE scene_0003 (inline, top-3)
  3. Real Multi-Object Scaling Ladder (zero cloned masks):
     - HOPE scene_0001 K=1,3,5,7,10 (async FG & drained E2E + exact per-stage ms breakdown)
     - DexYCB 20201002_104827 K=5 (async FG & drained E2E + exact per-stage ms breakdown)

Saves results/vnext_v5/v5_lean_verification.json.
"""
from __future__ import annotations

import gc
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
from benchmarks.eval_vnext_hard_suite import EOAT_HARD3, HO3D_HARD4, YMT_HARD3, _load_dexycb_K, _select_dexycb_grasped20
from benchmarks.eval_vnext_v4 import _run_dex_one, _run_eoat_one, _run_ho3d_one, _run_hope_one, _run_ymt_one

V5A_BLEACH_ASYNC_HASH = "91b3c514d5004dc5c5db37e76faaba379ff19f5454999f219647c87eebf7952d"


def _make_cfg(ablation: str = "A0", *, sync_events: bool = True, paced_30hz: bool = False, v5_lean: bool = True):
    return tv15.V15Config(
        ablation_mode=ablation,
        sync_events=sync_events,
        use_vnext_v5=True,
        v5_lean=v5_lean,
        v5_paced_30hz=paced_30hz,
    )


def _bench_scaling_one(K_mat, H, W, rgbs, deps, init_masks, xf, rm, sam, *, seed: int = 2026, n_warm: int = 5) -> dict:
    K_obj = len(init_masks)
    cfg = _make_cfg("A0", sync_events=False, paced_30hz=False, v5_lean=True)
    tv15.configure_deterministic_runtime(seed=seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    trk = tv15.BayesSurfelV15Tracker(K_mat, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")

    leg_xf_calls = 0
    orig_leg = trk.xfeat.extract_crops_batch_v1

    def _w_leg(*a, **kw):
        nonlocal leg_xf_calls
        leg_xf_calls += 1
        return orig_leg(*a, **kw)

    trk.xfeat.extract_crops_batch_v1 = _w_leg
    tms = []
    ovf = 0
    drain_ms = 0.0
    st_warm = None
    try:
        for oi, mk in enumerate(init_masks):
            trk.initialize_object(oi, rgbs[0], deps[0], mk, frame_id=0, init_sam2=True)
        t_e2e0 = time.perf_counter()
        for f in range(1, len(rgbs)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize(); dt = (time.perf_counter() - t0) * 1e3
            if f > n_warm:
                tms.append(dt)
            elif f == n_warm:
                st_warm = dict(trk._v5_lean_stats)
                leg_xf_calls = 0
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
        t_dr0 = time.perf_counter()
        if trk._v5_writer is not None:
            trk._v5_writer.drain()
        torch.cuda.synchronize()
        drain_ms = (time.perf_counter() - t_dr0) * 1e3
        e2e_ms = (time.perf_counter() - t_e2e0) * 1e3
        st_end = dict(trk._v5_lean_stats)
        v5_calls_total = int(trk._v5_xfeat_calls)
    finally:
        trk.xfeat.extract_crops_batch_v1 = orig_leg
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()

    a = np.asarray(tms, dtype=np.float64)
    fg_mean = float(a.mean())
    fg_p95 = float(np.percentile(a, 95))
    n_timed = max(1, len(tms))
    st_warm = st_warm or {}
    d = {k: float(st_end.get(k, 0.0)) - float(st_warm.get(k, 0.0)) for k in ("xfeat_ms", "dt_cam_ms", "sam_ms", "em_ms", "writer_ms", "lifecycle_ms", "n_steps")}
    ns = max(1.0, d["n_steps"])
    sum_parts = (d["xfeat_ms"] + d["dt_cam_ms"] + d["sam_ms"] + d["em_ms"] + d["writer_ms"] + d["lifecycle_ms"]) / ns
    other_ms = fg_mean - sum_parts
    e2e_per_f = e2e_ms / max(1, len(rgbs) - 1)
    return {
        "K": K_obj,
        "n_frames_step": len(rgbs) - 1,
        "n_frames_timed": len(tms),
        "fg_mean_ms": round(fg_mean, 2),
        "fg_p95_ms": round(fg_p95, 2),
        "fg_fps": round(1000.0 / max(1e-6, fg_mean), 1),
        "e2e_drained_ms_per_f": round(e2e_per_f, 2),
        "e2e_drained_fps": round(1000.0 / max(1e-6, e2e_per_f), 1),
        "drain_ms": round(drain_ms, 2),
        "xfeat_ms_per_f": round(d["xfeat_ms"] / ns, 2),
        "dt_cam_ms_per_f": round(d["dt_cam_ms"] / ns, 2),
        "sam_ms_per_f": round(d["sam_ms"] / ns, 2),
        "em_ms_per_f": round(d["em_ms"] / ns, 2),
        "writer_ms_per_f": round(d["writer_ms"] / ns, 2),
        "lifecycle_ms_per_f": round(d["lifecycle_ms"] / ns, 2),
        "other_ms_per_f": round(other_ms, 2),
        "v5_xfeat_calls_per_f": round(v5_calls_total / max(1, len(rgbs) - 1), 4),
        "legacy_xfeat_calls_per_f": round(leg_xf_calls / n_timed, 3),
        "cam_counts": {
            "STATIC": int(st_end.get("cam_static", 0)),
            "MOVING": int(st_end.get("cam_moving", 0)),
            "UNKNOWN": int(st_end.get("cam_unknown", 0)),
        },
        "ovf_max": ovf,
    }


def main() -> None:
    ext = Path(os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6"))
    out_path = Path("results/vnext_v5/v5_lean_verification.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seed = 2026
    t_all0 = time.perf_counter()

    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    ovf_global = 0

    # 1. EOAT hard 3 inline + async30
    print("=== [1/6] EOAT hard 3 inline + async30 ===", flush=True)
    eoat_in, eoat_a30 = {}, {}
    for sn in EOAT_HARD3:
        r_i, h_i, _, o_i, _ = _run_eoat_one(sn, _make_cfg("A0", sync_events=True), xf, rm, sam, seed)
        ovf_global = max(ovf_global, o_i)
        r_i["hash"] = h_i
        eoat_in[sn] = r_i
        print(f"  [EOAT inline  {sn}] ADD={r_i['add_vocap']}/{r_i['adds_vocap']} ms={r_i['step_mean_ms']}/{r_i['step_p95_ms']} ovf={o_i}", flush=True)

        r_a, h_a, _, o_a, _ = _run_eoat_one(sn, _make_cfg("A0", sync_events=False, paced_30hz=True), xf, rm, sam, seed, paced_30hz=True)
        ovf_global = max(ovf_global, o_a)
        r_a["hash"] = h_a
        eoat_a30[sn] = r_a
        print(f"  [EOAT async30 {sn}] ADD={r_a['add_vocap']}/{r_a['adds_vocap']} ms={r_a['step_mean_ms']}/{r_a['step_p95_ms']} ovf={o_a}", flush=True)

    # 2. HO3D hard 4 inline
    print("=== [2/6] HO3D hard 4 inline ===", flush=True)
    ho3d = {}
    ho3d_hashes = {}
    for sn in HO3D_HARD4:
        r, h, _, o = _run_ho3d_one(sn, _make_cfg("A0", sync_events=True), xf, rm, sam, seed)
        ovf_global = max(ovf_global, o)
        r["hash"] = h
        ho3d[sn] = r
        ho3d_hashes[sn] = h
        print(f"  [HO3D {sn}] ADD={r['add_vocap']}/{r['adds_vocap']} ms={r['step_mean_ms']}/{r['step_p95_ms']} ovf={o}", flush=True)

    # 3. YMT hard 3 inline
    print("=== [3/6] YMT hard 3 inline ===", flush=True)
    ymt = {}
    for sn in YMT_HARD3:
        r, h, _, o, _ = _run_ymt_one(sn, _make_cfg("A0", sync_events=True), xf, rm, sam, seed)
        ovf_global = max(ovf_global, o)
        r["hash"] = h
        ymt[sn] = r
        print(f"  [YMT {sn}] ADD={r['mean_add_vocap']}/{r['mean_adds_vocap']} ms={r['step_mean_ms']}/{r['step_p95_ms']} ovf={o}", flush=True)

    # 4. HOPE 10/10 inline (top-3 largest objects, exact #104 protocol!)
    print("=== [4/6] HOPE 10/10 inline (top-3) ===", flush=True)
    hope_root = ext / "hope_video" / "hope_video"
    hope_scenes = sorted(p.name for p in hope_root.iterdir() if p.is_dir() and p.name.startswith("scene_"))
    hope = {}
    hope_hashes = {}
    for sn in hope_scenes:
        r, h, _, o, aud = _run_hope_one(ext, sn, _make_cfg("A0", sync_events=True), xf, rm, sam, seed)
        ovf_global = max(ovf_global, o)
        st = aud.get("v5_lean_stats") or {}
        r["hash"] = h
        r["cam_counts"] = {
            "STATIC": int(st.get("cam_static", 0)),
            "MOVING": int(st.get("cam_moving", 0)),
            "UNKNOWN": int(st.get("cam_unknown", 0)),
        }
        hope[sn] = r
        hope_hashes[sn] = h
        print(f"  [HOPE {sn}] ADD={r['mean_add_vocap']}/{r['mean_adds_vocap']} ms={r['step_mean_ms']}/{r['step_p95_ms']} cam={r['cam_counts']} ovf={o}", flush=True)

    # 5. DexYCB grasped 20 inline
    print("=== [5/6] DexYCB grasped 20 inline ===", flush=True)
    dex_root = ext / "dexycb_s1_836212060125"
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=seed)
    dex = {}
    for it in chosen_d:
        tag = it["scene"].split("/")[-1]
        r, _, o = _run_dex_one(ext, it, _make_cfg("A0", sync_events=True), xf, rm, sam, seed)
        ovf_global = max(ovf_global, o)
        dex[tag] = r
        print(f"  [DEX {tag} {it['obj_name'][:14]}] ADD={r['add_vocap']}/{r['adds_vocap']} ms={r['step_mean_ms']} ovf={o}", flush=True)

    # 6. Mandate #100 parity (V5_A8 == V5_A0) on AP13, bleach0_async (non-paced exact), HOPE scene_0003
    print("=== [6/6] Mandate #100 Parity (A8 vs A0) + K=1..10 Scaling Ladder ===", flush=True)
    r_ap13_a8, h_ap13_a8, _, o_p1 = _run_ho3d_one("AP13", _make_cfg("A8", sync_events=True), xf, rm, sam, seed)
    r_bl_a0, h_bl_a0, _, o_p2, _ = _run_eoat_one("bleach0", _make_cfg("A0", sync_events=False, paced_30hz=False), xf, rm, sam, seed, paced_30hz=False)
    r_bl_a8, h_bl_a8, _, o_p3, _ = _run_eoat_one("bleach0", _make_cfg("A8", sync_events=False, paced_30hz=False), xf, rm, sam, seed, paced_30hz=False)
    r_h3_a8, h_h3_a8, _, o_p4, _ = _run_hope_one(ext, "scene_0003", _make_cfg("A8", sync_events=True), xf, rm, sam, seed)
    ovf_global = max(ovf_global, o_p1, o_p2, o_p3, o_p4)
    parity = {
        "ap13_inline": {"A0": ho3d_hashes["AP13"], "A8": h_ap13_a8, "equal": ho3d_hashes["AP13"] == h_ap13_a8, "add_a8": r_ap13_a8["add_vocap"]},
        "bleach0_async": {
            "A0": h_bl_a0, "A8": h_bl_a8, "equal": h_bl_a0 == h_bl_a8,
            "matches_v5a": h_bl_a0 == V5A_BLEACH_ASYNC_HASH,
            "add_a0": r_bl_a0["add_vocap"], "adds_a0": r_bl_a0["adds_vocap"],
            "ms_a0": r_bl_a0["step_mean_ms"], "ms_a8": r_bl_a8["step_mean_ms"],
        },
        "hope_0003_inline": {"A0": hope_hashes["scene_0003"], "A8": h_h3_a8, "equal": hope_hashes["scene_0003"] == h_h3_a8, "add_a8": r_h3_a8["mean_add_vocap"]},
    }
    print(f"  [PARITY] ap13={parity['ap13_inline']['equal']} bleach0_async={parity['bleach0_async']['equal']} (v5a={parity['bleach0_async']['matches_v5a']}, {r_bl_a0['add_vocap']}/{r_bl_a0['adds_vocap']}) hope0003={parity['hope_0003_inline']['equal']}", flush=True)

    # Real Multi-Object Scaling Ladder (HOPE scene_0001 K=1,3,5,7,10 + DexYCB 20201002_104827 K=5)
    n_sc = 60
    sd1 = hope_root / "scene_0001"
    md = ext / "hope_video" / "meshes" / "eval"
    sh1 = HopeVideoSequence(sd1, load_images=True)
    o0 = sh1.get_frame_causal(0); gt0 = sh1.get_gt_eval_only(0)
    meshes1 = {c: load_hope_mesh_m(md / f"{c}.obj") for c in sorted(gt0) if (md / f"{c}.obj").is_file()}
    m0s1 = render_zbuffer_masks_t0(gt0, meshes1, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
    ranked1 = sorted(m0s1.keys(), key=lambda k: int(m0s1[k].sum()), reverse=True)
    rgbs_h = [sh1.get_frame_causal(f)["rgb"] for f in range(min(n_sc, sh1.num_frames))]
    deps_h = [sh1.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(min(n_sc, sh1.num_frames))]
    hope_scale = {}
    for K in (1, 3, 5, 7, 10):
        mks = [(m0s1[c] > 0).astype(np.uint8) for c in ranked1[:K]]
        sr = _bench_scaling_one(o0["K"], rgbs_h[0].shape[0], rgbs_h[0].shape[1], rgbs_h, deps_h, mks, xf, rm, sam, seed=seed)
        ovf_global = max(ovf_global, sr["ovf_max"])
        hope_scale[f"K={K}"] = sr
        print(f"  [SCALE HOPE0001 K={K:2d}] FG={sr['fg_mean_ms']}/{sr['fg_p95_ms']}ms ({sr['fg_fps']} FPS) E2E={sr['e2e_drained_ms_per_f']}ms ({sr['e2e_drained_fps']} FPS) xf={sr['xfeat_ms_per_f']} dt={sr['dt_cam_ms_per_f']} sam={sr['sam_ms_per_f']} em={sr['em_ms_per_f']} wr={sr['writer_ms_per_f']} lc={sr['lifecycle_ms_per_f']} oth={sr['other_ms_per_f']} ovf={sr['ovf_max']}", flush=True)

    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    dcam = dex_root / "20201002-subject-08" / "20201002_104827" / "836212060125"
    seq_d = DexYCBOneViewSequence(dcam, K_d, load_images=True)
    meta_d = yaml.safe_load(open(dcam.parent / "meta.yml"))
    lb0_d = np.load(dcam / "labels_000000.npz")
    masks_d = [(lb0_d["seg"] == y).astype(np.uint8) for y in meta_d["ycb_ids"] if int((lb0_d["seg"] == y).sum()) >= 200]
    rgbs_d = [seq_d.get_frame_causal(f)["rgb"] for f in range(min(n_sc, seq_d.num_frames))]
    deps_d = [seq_d.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(min(n_sc, seq_d.num_frames))]
    dex_scale = _bench_scaling_one(K_d, 480, 640, rgbs_d, deps_d, masks_d, xf, rm, sam, seed=seed)
    ovf_global = max(ovf_global, dex_scale["ovf_max"])
    print(f"  [SCALE DEX104827 K={len(masks_d)}] FG={dex_scale['fg_mean_ms']}/{dex_scale['fg_p95_ms']}ms ({dex_scale['fg_fps']} FPS) E2E={dex_scale['e2e_drained_ms_per_f']}ms ({dex_scale['e2e_drained_fps']} FPS) xf={dex_scale['xfeat_ms_per_f']} dt={dex_scale['dt_cam_ms_per_f']} sam={dex_scale['sam_ms_per_f']} em={dex_scale['em_ms_per_f']} wr={dex_scale['writer_ms_per_f']} lc={dex_scale['lifecycle_ms_per_f']} oth={dex_scale['other_ms_per_f']} ovf={dex_scale['ovf_max']}", flush=True)

    summary = {
        "eoat_hard3_inline": {"add": round(float(np.mean([v["add_vocap"] for v in eoat_in.values()])), 2), "adds": round(float(np.mean([v["adds_vocap"] for v in eoat_in.values()])), 2)},
        "eoat_hard3_async30": {"add": round(float(np.mean([v["add_vocap"] for v in eoat_a30.values()])), 2), "adds": round(float(np.mean([v["adds_vocap"] for v in eoat_a30.values()])), 2)},
        "ho3d_hard4_inline": {"add": round(float(np.mean([v["add_vocap"] for v in ho3d.values()])), 2), "adds": round(float(np.mean([v["adds_vocap"] for v in ho3d.values()])), 2)},
        "ymt_hard3_inline": {"add": round(float(np.mean([v["mean_add_vocap"] for v in ymt.values()])), 2), "adds": round(float(np.mean([v["mean_adds_vocap"] for v in ymt.values()])), 2)},
        "hope_10_inline": {"add": round(float(np.mean([v["mean_add_vocap"] for v in hope.values()])), 2), "adds": round(float(np.mean([v["mean_adds_vocap"] for v in hope.values()])), 2)},
        "dexycb_grasped20_inline": {"add": round(float(np.mean([v["add_vocap"] for v in dex.values()])), 2), "adds": round(float(np.mean([v["adds_vocap"] for v in dex.values()])), 2)},
        "mandate_100_all_equal": all(v["equal"] for v in parity.values()),
        "ovf_max_global": ovf_global,
    }
    print("=== SUMMARY ===", json.dumps(summary, indent=2), flush=True)

    payload = {
        "protocol": "BayesSurfel-vNext V5-Lean Full Verification (#156: Hard-Dynamic Suite, Mandate #100, K=1..10 Scaling)",
        "seed": seed,
        "elapsed_s": round(time.perf_counter() - t_all0, 2),
        "summary": summary,
        "eoat_hard3_inline": eoat_in,
        "eoat_hard3_async30": eoat_a30,
        "ho3d_hard4_inline": ho3d,
        "ymt_hard3_inline": ymt,
        "hope_10_inline": hope,
        "dexycb_grasped20_inline": dex,
        "parity_a8_vs_a0": parity,
        "scaling_hope_scene_0001": hope_scale,
        "scaling_dexycb_104827": dex_scale,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"=== SAVED {out_path} ({payload['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
