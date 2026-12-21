"""Run BayesSurfel-6D A0 (deterministic, zero post-t0 GT) on HOPE-Video / DexYCB 1-cam."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel_v15.fast_roma import FastRoMaV15
from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import vocap_official


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unavailable"


def eval_hope_scene(
    scene_dir: Path,
    mesh_dir: Path,
    *,
    xf,
    rm,
    sam_model,
    seed: int = 42,
    max_objs: int = 3,
    max_frames: int | None = None,
) -> dict:
    configure_deterministic_runtime(seed=seed)
    seq = HopeVideoSequence(scene_dir, load_images=True)
    obs0 = seq.get_frame_causal(0)
    rgb0, dep0, K = obs0["rgb"], obs0["depth_m"], obs0["K"]
    H, W = rgb0.shape[:2]

    # Strictly t=0 GT ONLY to construct initial frame-0 masks (zero post-t0 GT!)
    gt0 = seq.get_gt_eval_only(0)
    meshes_m: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cls in sorted(gt0.keys()):
        mp = mesh_dir / f"{cls}.obj"
        if mp.is_file():
            meshes_m[cls] = load_hope_mesh_m(mp)

    masks0_all = render_zbuffer_masks_t0(gt0, meshes_m, K, H, W, obs_depth_m=dep0, depth_tol_m=0.05, min_pixels=200)
    # Pick up to max_objs largest visible foreground objects (matching K<=3 tracker scope)
    chosen = sorted(masks0_all.keys(), key=lambda k: int(masks0_all[k].sum()), reverse=True)[:max_objs]
    if not chosen:
        return {"scene": scene_dir.name, "status": "no_visible_t0_objects", "n_frames": 0}

    n_frames = seq.num_frames if max_frames is None else min(seq.num_frames, max_frames)
    k_obj = len(chosen)
    cfg = V15Config(ablation_mode="A0")
    trk = BayesSurfelV15Tracker(K, H, W, K_obj=k_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")

    pred_rel = np.full((n_frames, k_obj, 4, 4), np.nan, dtype=np.float64)
    times_ms = []
    init_ok = []
    try:
        for oid, cls in enumerate(chosen):
            ok = trk.initialize_object(oid, rgb0, dep0, masks0_all[cls], frame_id=0, init_sam2=True)
            init_ok.append(bool(ok))
            pred_rel[0, oid] = np.eye(4, dtype=np.float64)
        for i in range(1, n_frames):
            obs = seq.get_frame_causal(i)  # STRICTLY ZERO GT!
            t0 = time.perf_counter()
            poses, _ = trk.step(obs["rgb"], obs["depth_m"])
            import torch
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1e3)
            for oid in range(k_obj):
                pred_rel[i, oid] = np.asarray(poses[oid], dtype=np.float64)
    finally:
        trk.close()

    # Offline evaluation (GT->pred ADD-S, VOCap < 0.1m)
    per_obj = []
    for oid, cls in enumerate(chosen):
        if not init_ok[oid]:
            per_obj.append({"obj": cls, "init_ok": False, "n_eval": 0})
            continue
        verts = meshes_m[cls][0]
        T_align = np.linalg.inv(pred_rel[0, oid]) @ gt0[cls]
        add_e, adds_e = [], []
        for i in range(n_frames):
            gti = seq.get_gt_eval_only(i).get(cls)
            if gti is None or not np.isfinite(gti).all():
                continue
            pi = pred_rel[i, oid] @ T_align
            if not np.isfinite(pi).all() or np.linalg.det(pi[:3, :3]) < 0.99:
                add_e.append(np.inf)
                adds_e.append(np.inf)
                continue
            pp = verts @ pi[:3, :3].T + pi[:3, 3]
            gg = verts @ gti[:3, :3].T + gti[:3, 3]
            add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
            adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
        add_arr = np.asarray(add_e, dtype=np.float64)
        adds_arr = np.asarray(adds_e, dtype=np.float64)
        per_obj.append({
            "obj": cls,
            "init_ok": True,
            "t0_mask_px": int(masks0_all[cls].sum()),
            "n_eval": int(len(add_arr)),
            "add_vocap": round(vocap_official(add_arr), 2),
            "adds_vocap_gt2pred": round(vocap_official(adds_arr), 2),
            "adds_lt_20mm_pct": round(float((adds_arr < 0.02).mean() * 100.0), 2),
            "missed": int(np.sum(~np.isfinite(add_arr))),
        })

    scored = [o for o in per_obj if o.get("n_eval", 0) > 0]
    return {
        "scene": scene_dir.name,
        "status": "ok",
        "n_frames": int(n_frames),
        "n_objects_total_gt0": len(gt0),
        "n_objects_visible_t0": len(masks0_all),
        "k_tracked": k_obj,
        "objects": chosen,
        "step_mean_ms": round(float(np.mean(times_ms)), 3) if times_ms else None,
        "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3) if times_ms else None,
        "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in scored])), 2) if scored else None,
        "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in scored])), 2) if scored else None,
        "per_obj": per_obj,
    }



def _load_dexycb_K(calib_dir: Path, serial: str = "836212060125") -> np.ndarray:
    import yaml
    yml = calib_dir / "calibration" / "intrinsics" / f"{serial}_640x480.yml"
    if not yml.is_file():
        yml = calib_dir / "intrinsics" / f"{serial}_640x480.yml"
    raw = yml.read_text(encoding="utf-8").split("extrinsics:")[0]
    d = yaml.safe_load(raw)["color"]
    return np.array([
        [float(d["fx"]), 0.0, float(d["ppx"])],
        [0.0, float(d["fy"]), float(d["ppy"])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)


def eval_dexycb_seq(
    seq_dir: Path,
    models_dir: Path,
    K: np.ndarray,
    id_to_name: dict[int, str],
    *,
    xf,
    rm,
    sam_model,
    seed: int = 42,
    serial: str = "836212060125",
    max_objs: int = 3,
    max_frames: int | None = None,
) -> dict:
    import yaml
    from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence

    configure_deterministic_runtime(seed=seed)
    meta = yaml.safe_load((seq_dir / "meta.yml").read_text(encoding="utf-8"))
    ycb_ids = [int(x) for x in meta["ycb_ids"]]
    cam_dir = seq_dir / serial
    if not cam_dir.is_dir():
        return {"scene": seq_dir.name, "status": "missing_cam_dir", "n_frames": 0}

    seq = DexYCBOneViewSequence(cam_dir, K, load_images=True)
    if seq.num_frames == 0:
        return {"scene": seq_dir.name, "status": "empty_seq", "n_frames": 0}
    n_frames = seq.num_frames if max_frames is None else min(seq.num_frames, max_frames)

    # Strictly t=0 GT ONLY for initial segmentation mask
    lbl0 = np.load(cam_dir / "labels_000000.npz")
    seg0 = lbl0["seg"]
    pose0_all = lbl0["pose_y"]
    candidates = []
    for idx_m, yid in enumerate(ycb_ids):
        if yid not in id_to_name:
            continue
        p0 = pose0_all[idx_m]
        if not np.isfinite(p0).all() or np.linalg.norm(p0[:, 3]) < 1e-4:
            continue
        m0 = (seg0 == yid).astype(np.uint8)
        px = int(m0.sum())
        if px >= 150:
            candidates.append((px, idx_m, yid, id_to_name[yid], m0))
    candidates.sort(key=lambda x: -x[0])
    chosen = candidates[:max_objs]
    if not chosen:
        return {"scene": seq_dir.name, "status": "no_visible_t0_objects", "n_frames": 0}

    obs0 = seq.get_frame_causal(0)
    rgb0, dep0 = obs0["rgb"], obs0["depth_m"]
    H, W = rgb0.shape[:2]
    k_obj = len(chosen)
    cfg = V15Config(ablation_mode="A0")
    trk = BayesSurfelV15Tracker(K, H, W, K_obj=k_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam_model, device="cuda")

    pred_rel = np.full((n_frames, k_obj, 4, 4), np.nan, dtype=np.float64)
    times_ms = []
    init_ok = []
    try:
        for oid, (_, _, _, _, m0) in enumerate(chosen):
            ok = trk.initialize_object(oid, rgb0, dep0, m0, frame_id=0, init_sam2=True)
            init_ok.append(bool(ok))
            pred_rel[0, oid] = np.eye(4, dtype=np.float64)
        for i in range(1, n_frames):
            obs = seq.get_frame_causal(i)  # STRICTLY ZERO GT!
            t0 = time.perf_counter()
            poses, _ = trk.step(obs["rgb"], obs["depth_m"])
            import torch
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1e3)
            for oid in range(k_obj):
                pred_rel[i, oid] = np.asarray(poses[oid], dtype=np.float64)
    finally:
        trk.close()

    # Offline evaluation against full points.xyz (GT->pred VOCap < 0.1m)
    per_obj = []
    for oid, (px0, idx_m, yid, name, _) in enumerate(chosen):
        if not init_ok[oid]:
            per_obj.append({"obj": name, "ycb_id": yid, "init_ok": False, "n_eval": 0})
            continue
        pts_p = models_dir / name / "points.xyz"
        pts = np.loadtxt(str(pts_p), dtype=np.float64).reshape(-1, 3)
        gt0 = np.eye(4, dtype=np.float64)
        gt0[:3, :4] = pose0_all[idx_m]
        T_align = np.linalg.inv(pred_rel[0, oid]) @ gt0
        add_e, adds_e = [], []
        for i in range(n_frames):
            lbl_i = np.load(cam_dir / f"labels_{i:06d}.npz")
            p34 = lbl_i["pose_y"][idx_m]
            if not np.isfinite(p34).all() or np.linalg.norm(p34[:, 3]) < 1e-4:
                continue
            gti = np.eye(4, dtype=np.float64)
            gti[:3, :4] = p34
            pi = pred_rel[i, oid] @ T_align
            if not np.isfinite(pi).all() or np.linalg.det(pi[:3, :3]) < 0.99:
                add_e.append(np.inf)
                adds_e.append(np.inf)
                continue
            pp = pts @ pi[:3, :3].T + pi[:3, 3]
            gg = pts @ gti[:3, :3].T + gti[:3, 3]
            add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
            adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
        add_arr = np.asarray(add_e, dtype=np.float64)
        adds_arr = np.asarray(adds_e, dtype=np.float64)
        per_obj.append({
            "obj": name,
            "ycb_id": yid,
            "init_ok": True,
            "t0_mask_px": px0,
            "n_eval": int(len(add_arr)),
            "add_vocap": round(vocap_official(add_arr), 2),
            "adds_vocap_gt2pred": round(vocap_official(adds_arr), 2),
            "adds_lt_20mm_pct": round(float((adds_arr < 0.02).mean() * 100.0), 2),
            "missed": int(np.sum(~np.isfinite(add_arr))),
        })
    scored = [o for o in per_obj if o.get("n_eval", 0) > 0]
    return {
        "scene": f"{seq_dir.parent.name}/{seq_dir.name}",
        "status": "ok",
        "n_frames": int(n_frames),
        "k_tracked": k_obj,
        "objects": [c[3] for c in chosen],
        "step_mean_ms": round(float(np.mean(times_ms)), 3) if times_ms else None,
        "step_p95_ms": round(float(np.percentile(times_ms, 95)), 3) if times_ms else None,
        "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in scored])), 2) if scored else None,
        "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in scored])), 2) if scored else None,
        "per_obj": per_obj,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, default=Path(os.environ.get("BAYESSURFEL_EXT_DATA") or (Path.home() / "datasets" / "external_wp6")))
    ap.add_argument("--dataset", choices=["hope", "dexycb"], default="hope")
    ap.add_argument("--subjects", nargs="+", default=None)
    ap.add_argument("--max-seqs", type=int, default=None)
    ap.add_argument("--max-objs", type=int, default=3)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    configure_deterministic_runtime(seed=args.seed)
    gpu_before = _nvidia_smi()
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam_model = get_shared_fast_sam2(device="cuda")

    rows = []
    if args.dataset == "hope":
        hope_scenes_dir = args.ext_root / "hope_video" / "hope_video"
        mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
        scene_dirs = sorted(p for p in hope_scenes_dir.iterdir() if p.is_dir())
        if args.max_seqs is not None:
            scene_dirs = scene_dirs[: args.max_seqs]
        for sd in scene_dirs:
            print(f"[A0 HOPE] {sd.name}", flush=True)
            r = eval_hope_scene(
                sd, mesh_dir, xf=xf, rm=rm, sam_model=sam_model,
                seed=args.seed, max_objs=args.max_objs, max_frames=args.max_frames,
            )
            rows.append(r)
            print(f"  -> status={r['status']} ADD={r.get('mean_add_vocap')} ADD-S={r.get('mean_adds_vocap_gt2pred')} step={r.get('step_mean_ms')}ms", flush=True)
        ds_label = "HOPE-Video"
        init_policy = "t=0 mutually-occluded z-buffer rasterization of HOPE meshes/eval/*.obj (cm->m) with 50mm depth check; up to top-K=3 largest visible objects"
    else:
        dex_root = args.ext_root / "dexycb_s1_836212060125"
        models_dir = dex_root / "models"
        K = _load_dexycb_K(dex_root / "calibration", "836212060125")
        id_to_name = {}
        for d in sorted(models_dir.iterdir()):
            if d.is_dir() and "_" in d.name and d.name.split("_")[0].isdigit() and (d / "points.xyz").is_file():
                id_to_name[int(d.name.split("_")[0])] = d.name
        subjs = args.subjects or sorted(p.name for p in dex_root.iterdir() if p.is_dir() and p.name.startswith("2020"))
        seq_dirs = []
        for sj in subjs:
            sj_dir = dex_root / sj
            if sj_dir.is_dir():
                seq_dirs.extend(sorted(p for p in sj_dir.iterdir() if p.is_dir()))
        if args.max_seqs is not None:
            seq_dirs = seq_dirs[: args.max_seqs]
        for sd in seq_dirs:
            print(f"[A0 DexYCB] {sd.parent.name}/{sd.name}", flush=True)
            r = eval_dexycb_seq(
                sd, models_dir, K, id_to_name, xf=xf, rm=rm, sam_model=sam_model,
                seed=args.seed, max_objs=args.max_objs, max_frames=args.max_frames,
            )
            rows.append(r)
            print(f"  -> status={r['status']} ADD={r.get('mean_add_vocap')} ADD-S={r.get('mean_adds_vocap_gt2pred')} step={r.get('step_mean_ms')}ms", flush=True)
        ds_label = f"DexYCB S1 cam=836212060125 ({','.join(subjs)})"
        init_policy = "t=0 labels_000000.npz seg==ycb_id ONLY; zero post-t0 GT; up to top-K=3 largest visible objects; full points.xyz GT->pred VOCap < 0.1m"

    ok_rows = [r for r in rows if r["status"] == "ok" and r.get("mean_adds_vocap_gt2pred") is not None]
    report = {
        "dataset": ds_label,
        "method": "BayesSurfel-6D A0 (deterministic, bfloat16 RoMa, zero post-t0 GT)",
        "init_mask_policy": init_policy,
        "max_objs": args.max_objs,
        "max_frames": args.max_frames,
        "seed": args.seed,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "n_scenes": len(rows),
        "n_scenes_scored": len(ok_rows),
        "unweighted_mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in ok_rows])), 2) if ok_rows else None,
        "unweighted_mean_adds_vocap_gt2pred": round(float(np.mean([r["mean_adds_vocap_gt2pred"] for r in ok_rows])), 2) if ok_rows else None,
        "total_frames": int(sum(r["n_frames"] for r in rows)),
        "scenes": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
