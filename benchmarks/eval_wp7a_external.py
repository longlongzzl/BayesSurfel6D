"""WP-7A: HOPE-Video diagnosis + causal Point2Pose P1 on HOPE-Video (10/10) & DexYCB S1 (20-seq stratified)."""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.baselines.point2pose_causal import _add_sys_paths, validate_causal_mode
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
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


def run_hope_diagnosis(ext_root: Path, hope_a0_json: Path, dex_s1_json: Path | None, out_path: Path) -> None:
    hope_a0 = json.loads(hope_a0_json.read_text(encoding="utf-8"))
    hope_scenes_dir = ext_root / "hope_video" / "hope_video"
    mesh_dir = ext_root / "hope_video" / "meshes" / "eval"

    scene_diags = []
    for srow in hope_a0["scenes"]:
        sname = srow["scene"]
        seq = HopeVideoSequence(hope_scenes_dir / sname, load_images=True)
        n = seq.num_frames
        # Sample up to 30 evenly spaced frames for depth/motion stats
        idxs = np.linspace(0, n - 1, min(n, 30), dtype=int).tolist()
        dep_valid_pcts, dep_meds = [], []
        for idx in idxs:
            d = seq.get_frame_causal(idx)["depth_m"]
            dep_valid_pcts.append(float(((d > 0.05) & (d < 3.5)).mean() * 100.0))
            v = d[(d > 0.05) & (d < 3.5)]
            if v.size > 0:
                dep_meds.append(float(np.median(v)))

        # Compute per-object rotation/translation range & speed from GT (diagnosis only!)
        obj_stats = []
        for o in srow["per_obj"]:
            cls = o["obj"]
            verts, _ = load_hope_mesh_m(mesh_dir / f"{cls}.obj")
            diam = float(np.linalg.norm(verts.max(0) - verts.min(0)))
            poses = [seq.get_gt_eval_only(i).get(cls) for i in range(n)]
            valid_p = [p for p in poses if p is not None and np.isfinite(p).all()]
            rot_steps, trans_steps = [], []
            for a, b in zip(valid_p[:-1], valid_p[1:]):
                dR = a[:3, :3].T @ b[:3, :3]
                rot_steps.append(float(np.degrees(Rotation.from_matrix(dR).magnitude())))
                trans_steps.append(float(np.linalg.norm(b[:3, 3] - a[:3, 3])))
            p0 = valid_p[0]
            rot_from0 = [float(np.degrees(Rotation.from_matrix(p0[:3, :3].T @ p[:3, :3]).magnitude())) for p in valid_p]
            trans_from0 = [float(np.linalg.norm(p[:3, 3] - p0[:3, 3])) for p in valid_p]
            # Depth dropout inside projected bbox estimate at t0
            obj_stats.append({
                "obj": cls,
                "diameter_m": round(diam, 4),
                "t0_mask_px": o.get("t0_mask_px"),
                "add_vocap": o.get("add_vocap"),
                "adds_vocap": o.get("adds_vocap_gt2pred"),
                "max_rot_from_t0_deg": round(max(rot_from0), 1) if rot_from0 else None,
                "max_trans_from_t0_m": round(max(trans_from0), 3) if trans_from0 else None,
                "p95_step_rot_deg": round(float(np.percentile(rot_steps, 95)), 2) if rot_steps else None,
                "p95_step_trans_mm": round(float(np.percentile(trans_steps, 95) * 1000.0), 2) if trans_steps else None,
                "median_z_m": round(float(np.median([p[2, 3] for p in valid_p])), 3) if valid_p else None,
                "n_valid_gt": len(valid_p),
            })

        scene_diags.append({
            "scene": sname,
            "n_frames": n,
            "n_objects_total_gt0": srow["n_objects_total_gt0"],
            "n_objects_visible_t0": srow["n_objects_visible_t0"],
            "mean_add_vocap": srow["mean_add_vocap"],
            "mean_adds_vocap_gt2pred": srow["mean_adds_vocap_gt2pred"],
            "depth_valid_pct_mean": round(float(np.mean(dep_valid_pcts)), 2),
            "depth_valid_pct_min": round(float(np.min(dep_valid_pcts)), 2),
            "depth_median_m": round(float(np.mean(dep_meds)), 3) if dep_meds else None,
            "max_obj_rot_from_t0_deg": max((x["max_rot_from_t0_deg"] or 0.0) for x in obj_stats),
            "max_p95_step_rot_deg": max((x["p95_step_rot_deg"] or 0.0) for x in obj_stats),
            "max_p95_step_trans_mm": max((x["p95_step_trans_mm"] or 0.0) for x in obj_stats),
            "min_t0_mask_px": min((x["t0_mask_px"] or 0) for x in obj_stats),
            "objects": obj_stats,
        })

    # Compute correlations with scene mean ADD-S
    def _corr(xs, ys):
        x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        if x.std() < 1e-9 or y.std() < 1e-9:
            return 0.0
        return round(float(np.corrcoef(x, y)[0, 1]), 3)

    adds_v = [s["mean_adds_vocap_gt2pred"] for s in scene_diags]
    corrs = {
        "n_objects_total_gt0_vs_adds": _corr([s["n_objects_total_gt0"] for s in scene_diags], adds_v),
        "n_frames_vs_adds": _corr([s["n_frames"] for s in scene_diags], adds_v),
        "depth_valid_pct_vs_adds": _corr([s["depth_valid_pct_mean"] for s in scene_diags], adds_v),
        "max_obj_rot_from_t0_deg_vs_adds": _corr([s["max_obj_rot_from_t0_deg"] for s in scene_diags], adds_v),
        "max_p95_step_rot_deg_vs_adds": _corr([s["max_p95_step_rot_deg"] for s in scene_diags], adds_v),
        "max_p95_step_trans_mm_vs_adds": _corr([s["max_p95_step_trans_mm"] for s in scene_diags], adds_v),
    }

    report = {
        "hope_mean_add": hope_a0["unweighted_mean_add_vocap"],
        "hope_mean_adds": hope_a0["unweighted_mean_adds_vocap_gt2pred"],
        "clutter_group_0000_0002": {
            "mean_add": round(float(np.mean([s["mean_add_vocap"] for s in scene_diags[:3]])), 2),
            "mean_adds": round(float(np.mean([s["mean_adds_vocap_gt2pred"] for s in scene_diags[:3]])), 2),
            "avg_objects": round(float(np.mean([s["n_objects_total_gt0"] for s in scene_diags[:3]])), 1),
            "avg_frames": round(float(np.mean([s["n_frames"] for s in scene_diags[:3]])), 1),
        },
        "cleaner_group_0003_0009": {
            "mean_add": round(float(np.mean([s["mean_add_vocap"] for s in scene_diags[3:]])), 2),
            "mean_adds": round(float(np.mean([s["mean_adds_vocap_gt2pred"] for s in scene_diags[3:]])), 2),
            "avg_objects": round(float(np.mean([s["n_objects_total_gt0"] for s in scene_diags[3:]])), 1),
            "avg_frames": round(float(np.mean([s["n_frames"] for s in scene_diags[3:]])), 1),
        },
        "correlations_with_adds": corrs,
        "scenes": scene_diags,
    }
    if dex_s1_json is not None and dex_s1_json.is_file():
        report["dexycb_s1_reference"] = json.loads(dex_s1_json.read_text(encoding="utf-8"))["combined"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path} corrs={corrs}", flush=True)


def _run_p2p_stream(frames_iter, n_frames: int, K: np.ndarray, prompt0: np.ndarray, deps_root: Path, tapir_batch: int, seed: int, sam_model) -> tuple[np.ndarray, list[float], list[float], str | None]:
    import torch
    from bayessurfel_v15.fast_sam2 import FastBatchedSAM2V15
    from benchmarks.point2pose_runtime import PointToPose

    validate_causal_mode("P1", passed_gt_mask_after_t0=False, injected_gt_pose_after_t0=False)
    os.environ["P2P_TAPIR_BATCH"] = str(tapir_batch)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    k_obj, H, W = prompt0.shape
    sam_tracker = FastBatchedSAM2V15(k_obj, H, W, 512, model=sam_model, device="cuda")
    poses = np.full((n_frames, k_obj, 4, 4), np.nan, dtype=np.float64)
    p2p_ms, sam_ms = [], []
    err = None

    with tempfile.TemporaryDirectory(prefix="wp7a_p2p_") as work_dir:
        engine = PointToPose(k_obj, K.astype(np.float32).copy(), deps_root, Path(work_dir))
        try:
            for i, (rgb, dep) in enumerate(frames_iter):
                dep_c = dep.astype(np.float32).copy()
                dep_c[(dep_c < 0.05) | (dep_c > 5.0) | (~np.isfinite(dep_c))] = 0.0
                ts0 = time.perf_counter()
                if i == 0:
                    sam_tracker.init_objects_from_masks({m: prompt0[m].copy() for m in range(k_obj)}, rgb, 0, dep_c)
                    masks = prompt0.copy()
                else:
                    d_t = torch.as_tensor(dep_c, device="cuda", dtype=torch.float32)
                    a, active, _ = sam_tracker.track_batch_gpu(rgb, depth_t=d_t, frame_id=i, obj_ids=list(range(k_obj)))
                    masks = np.zeros((k_obj, H, W), dtype=np.uint8)
                    a_np = a.cpu().numpy()
                    for idx_a, oid in enumerate(active):
                        if 0 <= oid < k_obj:
                            masks[oid] = (a_np[idx_a] > 0).astype(np.uint8)
                torch.cuda.synchronize()
                sam_ms.append((time.perf_counter() - ts0) * 1e3)

                t0 = time.perf_counter()
                res = engine.step(i, rgb, dep_c, masks)
                torch.cuda.synchronize()
                p2p_ms.append((time.perf_counter() - t0) * 1e3)
                poses[i] = np.asarray(res, dtype=np.float64).reshape(k_obj, 4, 4)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        finally:
            engine.close()
    return poses, sam_ms, p2p_ms, err


def run_p2p_hope(ext_root: Path, deps_root: Path, out_path: Path, *, max_objs: int = 3, tapir_batch: int = 1024, seed: int = 7119) -> None:
    _add_sys_paths(deps_root)
    import benchmarks.point2pose_runtime  # noqa: F401
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
    sam_model = get_shared_fast_sam2(image_size=512, device="cuda")

    hope_scenes_dir = ext_root / "hope_video" / "hope_video"
    mesh_dir = ext_root / "hope_video" / "meshes" / "eval"
    scene_dirs = sorted(p for p in hope_scenes_dir.iterdir() if p.is_dir())
    gpu_before = _nvidia_smi()
    rows = []

    for sd in scene_dirs:
        print(f"[P2P P1 HOPE] {sd.name}", flush=True)
        seq = HopeVideoSequence(sd, load_images=True)
        obs0 = seq.get_frame_causal(0)
        rgb0, dep0, K = obs0["rgb"], obs0["depth_m"], obs0["K"]
        H, W = rgb0.shape[:2]
        gt0 = seq.get_gt_eval_only(0)
        meshes_m = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
        masks0 = render_zbuffer_masks_t0(gt0, meshes_m, K, H, W, obs_depth_m=dep0, depth_tol_m=0.05, min_pixels=200)
        chosen = sorted(masks0.keys(), key=lambda k: int(masks0[k].sum()), reverse=True)[:max_objs]
        prompt0 = np.stack([(masks0[c] > 0).astype(np.uint8) for c in chosen])

        def _gen():
            for i in range(seq.num_frames):
                o = seq.get_frame_causal(i)
                yield o["rgb"], o["depth_m"]

        poses, sam_ms, p2p_ms, err = _run_p2p_stream(_gen(), seq.num_frames, K, prompt0, deps_root, tapir_batch, seed, sam_model)
        per_obj = []
        if err is None:
            for oid, cls in enumerate(chosen):
                verts = meshes_m[cls][0]
                if not np.isfinite(poses[0, oid]).all():
                    per_obj.append({"obj": cls, "n_eval": 0, "missed": seq.num_frames})
                    continue
                T_align = np.linalg.inv(poses[0, oid]) @ gt0[cls]
                add_e, adds_e = [], []
                for i in range(seq.num_frames):
                    gti = seq.get_gt_eval_only(i).get(cls)
                    if gti is None or not np.isfinite(gti).all():
                        continue
                    pi = poses[i, oid] @ T_align
                    if not np.isfinite(pi).all() or np.linalg.det(pi[:3, :3]) < 0.99:
                        add_e.append(np.inf); adds_e.append(np.inf); continue
                    pp = verts @ pi[:3, :3].T + pi[:3, 3]
                    gg = verts @ gti[:3, :3].T + gti[:3, 3]
                    add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
                    adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
                add_a, adds_a = np.asarray(add_e), np.asarray(adds_e)
                per_obj.append({
                    "obj": cls, "n_eval": int(len(add_a)),
                    "add_vocap": round(vocap_official(add_a), 2),
                    "adds_vocap_gt2pred": round(vocap_official(adds_a), 2),
                    "missed": int(np.sum(~np.isfinite(add_a))),
                })
        scored = [o for o in per_obj if o.get("n_eval", 0) > 0 and "add_vocap" in o]
        row = {
            "scene": sd.name, "n_frames": seq.num_frames, "objects": chosen,
            "error": err,
            "sam_mean_ms": round(float(np.mean(sam_ms[1:])), 3) if len(sam_ms) > 1 else None,
            "p2p_mean_ms": round(float(np.mean(p2p_ms[1:])), 3) if len(p2p_ms) > 1 else None,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in scored])), 2) if scored else None,
            "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in scored])), 2) if scored else None,
            "per_obj": per_obj,
        }
        rows.append(row)
        print(f"  -> err={err} ADD={row['mean_add_vocap']} ADD-S={row['mean_adds_vocap_gt2pred']} p2p={row['p2p_mean_ms']}ms", flush=True)

    ok = [r for r in rows if r["mean_adds_vocap_gt2pred"] is not None]
    report = {
        "dataset": "HOPE-Video (10/10 scenes)",
        "method": "Point2Pose P1 (shared causal SAM2.1-tiny, zero post-t0 GT)",
        "tapir_batch": tapir_batch, "seed": seed, "max_objs": max_objs,
        "gpu_before": gpu_before, "gpu_after": _nvidia_smi(),
        "n_scenes": len(rows), "n_scored": len(ok),
        "total_frames": int(sum(r["n_frames"] for r in rows)),
        "unweighted_mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in ok])), 2) if ok else None,
        "unweighted_mean_adds_vocap_gt2pred": round(float(np.mean([r["mean_adds_vocap_gt2pred"] for r in ok])), 2) if ok else None,
        "scenes": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}", flush=True)


def run_p2p_dexycb_20(ext_root: Path, deps_root: Path, dex_s08_json: Path, dex_s09_json: Path, out_path: Path, *, max_objs: int = 3, tapir_batch: int = 1024, seed: int = 2026) -> None:
    import yaml
    _add_sys_paths(deps_root)
    import benchmarks.point2pose_runtime  # noqa: F401
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
    sam_model = get_shared_fast_sam2(image_size=512, device="cuda")

    dex_root = ext_root / "dexycb_s1_836212060125"
    models_dir = dex_root / "models"
    K = _load_dexycb_K(dex_root / "calibration", "836212060125")
    id_to_name = {
        int(d.name.split("_")[0]): d.name
        for d in sorted(models_dir.iterdir())
        if d.is_dir() and "_" in d.name and d.name.split("_")[0].isdigit() and (d / "points.xyz").is_file()
    }

    # Deterministic stratified sample: 10 visible-at-t0 seqs from s08 + 10 from s09 (seed=2026)
    rng = random.Random(seed)
    s08_ok = sorted(r["scene"] for r in json.loads(dex_s08_json.read_text())["scenes"] if r["status"] == "ok")
    s09_ok = sorted(r["scene"] for r in json.loads(dex_s09_json.read_text())["scenes"] if r["status"] == "ok")
    chosen_seqs = sorted(rng.sample(s08_ok, 10)) + sorted(rng.sample(s09_ok, 10))
    gpu_before = _nvidia_smi()
    rows = []

    for rel in chosen_seqs:
        print(f"[P2P P1 DexYCB] {rel}", flush=True)
        sd = dex_root / rel
        meta = yaml.safe_load((sd / "meta.yml").read_text(encoding="utf-8"))
        ycb_ids = [int(x) for x in meta["ycb_ids"]]
        cam_dir = sd / "836212060125"
        seq = DexYCBOneViewSequence(cam_dir, K, load_images=True)
        lbl0 = np.load(cam_dir / "labels_000000.npz")
        seg0, pose0_all = lbl0["seg"], lbl0["pose_y"]
        cands = []
        for idx_m, yid in enumerate(ycb_ids):
            if yid not in id_to_name:
                continue
            p0 = pose0_all[idx_m]
            if not np.isfinite(p0).all() or np.linalg.norm(p0[:, 3]) < 1e-4:
                continue
            m0 = (seg0 == yid).astype(np.uint8)
            if int(m0.sum()) >= 150:
                cands.append((int(m0.sum()), idx_m, yid, id_to_name[yid], m0))
        cands.sort(key=lambda x: -x[0])
        chosen = cands[:max_objs]
        prompt0 = np.stack([c[4] for c in chosen])

        def _gen():
            for i in range(seq.num_frames):
                o = seq.get_frame_causal(i)
                yield o["rgb"], o["depth_m"]

        poses, sam_ms, p2p_ms, err = _run_p2p_stream(_gen(), seq.num_frames, K, prompt0, deps_root, tapir_batch, 7119, sam_model)
        per_obj = []
        if err is None:
            for oid, (px0, idx_m, yid, name, _) in enumerate(chosen):
                pts = np.loadtxt(str(models_dir / name / "points.xyz"), dtype=np.float64).reshape(-1, 3)
                gt0 = np.eye(4, dtype=np.float64); gt0[:3, :4] = pose0_all[idx_m]
                if not np.isfinite(poses[0, oid]).all():
                    per_obj.append({"obj": name, "ycb_id": yid, "n_eval": 0, "missed": seq.num_frames})
                    continue
                T_align = np.linalg.inv(poses[0, oid]) @ gt0
                add_e, adds_e = [], []
                for i in range(seq.num_frames):
                    p34 = np.load(cam_dir / f"labels_{i:06d}.npz")["pose_y"][idx_m]
                    if not np.isfinite(p34).all() or np.linalg.norm(p34[:, 3]) < 1e-4:
                        continue
                    gti = np.eye(4, dtype=np.float64); gti[:3, :4] = p34
                    pi = poses[i, oid] @ T_align
                    if not np.isfinite(pi).all() or np.linalg.det(pi[:3, :3]) < 0.99:
                        add_e.append(np.inf); adds_e.append(np.inf); continue
                    pp = pts @ pi[:3, :3].T + pi[:3, 3]
                    gg = pts @ gti[:3, :3].T + gti[:3, 3]
                    add_e.append(float(np.linalg.norm(gg - pp, axis=1).mean()))
                    adds_e.append(float(cKDTree(pp).query(gg, workers=1)[0].mean()))
                add_a, adds_a = np.asarray(add_e), np.asarray(adds_e)
                per_obj.append({
                    "obj": name, "ycb_id": yid, "n_eval": int(len(add_a)),
                    "add_vocap": round(vocap_official(add_a), 2),
                    "adds_vocap_gt2pred": round(vocap_official(adds_a), 2),
                    "missed": int(np.sum(~np.isfinite(add_a))),
                })
        scored = [o for o in per_obj if o.get("n_eval", 0) > 0 and "add_vocap" in o]
        row = {
            "scene": rel, "n_frames": seq.num_frames, "objects": [c[3] for c in chosen],
            "error": err,
            "sam_mean_ms": round(float(np.mean(sam_ms[1:])), 3) if len(sam_ms) > 1 else None,
            "p2p_mean_ms": round(float(np.mean(p2p_ms[1:])), 3) if len(p2p_ms) > 1 else None,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in scored])), 2) if scored else None,
            "mean_adds_vocap_gt2pred": round(float(np.mean([o["adds_vocap_gt2pred"] for o in scored])), 2) if scored else None,
            "per_obj": per_obj,
        }
        rows.append(row)
        print(f"  -> err={err} ADD={row['mean_add_vocap']} ADD-S={row['mean_adds_vocap_gt2pred']} p2p={row['p2p_mean_ms']}ms", flush=True)

    # Also compute exact paired A0 subset mean on the exact same 20 sequences!
    a0_map = {}
    for jp in (dex_s08_json, dex_s09_json):
        for r in json.loads(jp.read_text())["scenes"]:
            a0_map[r["scene"]] = r
    a0_sub = [a0_map[s] for s in chosen_seqs if s in a0_map and a0_map[s].get("mean_adds_vocap_gt2pred") is not None]
    ok = [r for r in rows if r["mean_adds_vocap_gt2pred"] is not None]
    report = {
        "dataset": "DexYCB S1 cam=836212060125 (20-seq stratified: 10 s08 + 10 s09)",
        "method": "Point2Pose P1 (shared causal SAM2.1-tiny, zero post-t0 GT)",
        "sample_seed": seed, "selected_sequences": chosen_seqs,
        "tapir_batch": tapir_batch,
        "gpu_before": gpu_before, "gpu_after": _nvidia_smi(),
        "n_seqs": len(rows), "n_scored": len(ok),
        "total_frames": int(sum(r["n_frames"] for r in rows)),
        "p2p_mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in ok])), 2) if ok else None,
        "p2p_mean_adds_vocap_gt2pred": round(float(np.mean([r["mean_adds_vocap_gt2pred"] for r in ok])), 2) if ok else None,
        "a0_matched_20seq_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in a0_sub])), 2) if a0_sub else None,
        "a0_matched_20seq_adds_vocap_gt2pred": round(float(np.mean([r["mean_adds_vocap_gt2pred"] for r in a0_sub])), 2) if a0_sub else None,
        "sequences": rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["diagnose_hope", "p2p_hope", "p2p_dexycb20"], required=True)
    ap.add_argument("--ext-root", type=Path, default=Path(os.environ.get("BAYESSURFEL_EXT_DATA") or (Path.home() / "datasets" / "external_wp6")))
    ap.add_argument("--deps-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = _REPO_ROOT / "results" / "phase2_wp6"
    if args.task == "diagnose_hope":
        run_hope_diagnosis(args.ext_root, res / "hope_a0_all10.json", res / "dexycb_s1_a0_summary.json", args.out)
    elif args.task == "p2p_hope":
        assert args.deps_root is not None
        run_p2p_hope(args.ext_root, args.deps_root, args.out)
    else:
        assert args.deps_root is not None
        run_p2p_dexycb_20(args.ext_root, args.deps_root, res / "dexycb_s08_a0_all100.json", res / "dexycb_s09_a0_all100.json", args.out)


if __name__ == "__main__":
    main()
