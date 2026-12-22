"""Phase 3 Step 3.0: BayesSurfel-vNext Hard-Dynamic Baseline Harness.

ZERO edits to bayessurfel/ or bayessurfel_v15/. Strictly zero post-t0 GT leakage.
Direct GPU trk.bufs['tile_overflow'] readback on every run.

Suites:
  1. DexYCB S1 DYNAMIC GRASPED OBJECT ONLY (ycb_grasp_ind from meta.yml; 10 s08 + 10 s09,
     strictly excluding stationary table props!): BayesSurfel A0, A8, and causal Point2Pose P1.
  2. HOPE-Video 10/10 scenes (A0 + verified P1 ref).
  3. HO3D-v3 hard occlusion 4 (MPM10, AP10, AP13, SB11): A0 & A8.
  4. YCBMultiTrack-Real hard dynamic 3 (008_pudding_box, b_hard, K=3 incl. f=400..449 flip): A0 & A8.
  5. YCBInEOAT hard 3 (bleach0, tomato_soup_can_yalehand0, cracker_box_reorient): A0 & A8 inline + paced 30 Hz async.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import cKDTree

_REPO_ROOT = Path(os.environ.get("BAYESSURFEL_ROOT") or Path(__file__).resolve().parents[1])
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from benchmarks.baselines.point2pose_causal import _add_sys_paths
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import load_official_model_points, vocap_official
from benchmarks.eval_v15_all33_frozen import ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT, ho3d_frame0_bbox_from_gt3d

HO3D_HARD4 = ["MPM10", "AP10", "AP13", "SB11"]
YMT_HARD3 = [
    "008_pudding_box",
    "005_tomato_soup_can_008_pudding_box_hard",
    "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box",
]
EOAT_HARD3 = ["bleach0", "tomato_soup_can_yalehand0", "cracker_box_reorient"]


def _nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _rot_err_deg(Rp: np.ndarray, Rg: np.ndarray) -> float:
    tr = float(np.trace(Rp[:3, :3].T @ Rg[:3, :3]))
    c = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    return float(np.degrees(np.arccos(c)))


def _load_dexycb_K(calib_dir: Path, serial: str = "836212060125") -> np.ndarray:
    yml = calib_dir / "calibration" / "intrinsics" / f"{serial}_640x480.yml"
    if not yml.is_file():
        yml = calib_dir / "intrinsics" / f"{serial}_640x480.yml"
    if not yml.is_file():
        yml = next(calib_dir.rglob(f"{serial}_640x480.yml"))
    c = yaml.safe_load(yml.read_text(encoding="utf-8").split("extrinsics:")[0])["color"]
    return np.array([[float(c["fx"]), 0.0, float(c["ppx"])], [0.0, float(c["fy"]), float(c["ppy"])], [0.0, 0.0, 1.0]], dtype=np.float32)


def _select_dexycb_grasped20(dex_root: Path, seed: int = 2026) -> tuple[list[dict], dict]:
    """Stratified 10 s08 + 10 s09 dynamic grasped-only sequences (ycb_grasp_ind, visible at t=0, points.xyz present)."""
    id_to_name = {
        int(d.name.split("_")[0]): d.name
        for d in sorted((dex_root / "models").iterdir())
        if d.is_dir() and "_" in d.name and d.name.split("_")[0].isdigit() and (d / "points.xyz").is_file()
    }
    rng = random.Random(seed)
    chosen = []
    avail_counts = {}
    for sub in ("20201002-subject-08", "20201015-subject-09"):
        cands = []
        for sd in sorted((dex_root / sub).iterdir()):
            if not sd.is_dir() or not (sd / "meta.yml").is_file():
                continue
            meta = yaml.safe_load((sd / "meta.yml").read_text())
            gi = int(meta["ycb_grasp_ind"])
            yid = int(meta["ycb_ids"][gi])
            if yid not in id_to_name:
                continue
            cam = sd / "836212060125"
            lbl0 = np.load(cam / "labels_000000.npz")
            p0 = lbl0["pose_y"][gi]
            if not np.isfinite(p0).all() or np.linalg.norm(p0[:, 3]) < 1e-4:
                continue
            px0 = int((lbl0["seg"] == yid).sum())
            if px0 < 150:
                continue
            n_f = len(list(cam.glob("labels_*.npz")))
            pe = np.load(cam / f"labels_{n_f - 1:06d}.npz")["pose_y"][gi]
            disp_mm = float(np.linalg.norm(pe[:, 3] - p0[:, 3]) * 1000.0) if np.isfinite(pe).all() else -1.0
            disp_deg = _rot_err_deg(pe, p0) if np.isfinite(pe).all() else -1.0
            cands.append({
                "scene": f"{sub}/{sd.name}",
                "ycb_grasp_ind": gi,
                "ycb_id": yid,
                "obj_name": id_to_name[yid],
                "visible_at_t0": True,
                "t0_mask_px": px0,
                "n_frames": n_f,
                "gt_disp_mm": round(disp_mm, 1),
                "gt_disp_deg": round(disp_deg, 1),
            })
        avail_counts[sub] = len(cands)
        chosen.extend(sorted(rng.sample(cands, 10), key=lambda x: x["scene"]))
    return chosen, avail_counts


def _traj_metrics(pts: np.ndarray, preds: list[np.ndarray | None], gts: list[np.ndarray | None], *, window: tuple[int, int] | None = None) -> dict:
    add_e, adds_e, rot_e, trans_e, f_idxs = [], [], [], [], []
    first_drift = None
    worst_add = -1.0
    worst_frame = None
    for f, (p, g) in enumerate(zip(preds, gts)):
        if g is None or not np.isfinite(g).all():
            continue
        if p is None or not np.isfinite(p).all() or np.linalg.det(p[:3, :3]) < 0.99:
            ad, ads, rd, td = float("inf"), float("inf"), 180.0, float("inf")
        else:
            pp = pts @ p[:3, :3].T + p[:3, 3]
            gg = pts @ g[:3, :3].T + g[:3, 3]
            ad = float(np.linalg.norm(gg - pp, axis=1).mean())
            ads = float(cKDTree(pp).query(gg, workers=1)[0].mean())
            rd = _rot_err_deg(p, g)
            td = float(np.linalg.norm(p[:3, 3] - g[:3, 3]) * 1000.0)
        if first_drift is None and f > 0 and (rd > 15.0 or td > 30.0):
            first_drift = int(f)
        if np.isfinite(ad) and ad > worst_add:
            worst_add = ad
            worst_frame = int(f)
        add_e.append(ad); adds_e.append(ads); rot_e.append(rd); trans_e.append(td); f_idxs.append(f)

    add_a = np.asarray(add_e, dtype=np.float64)
    adds_a = np.asarray(adds_e, dtype=np.float64)
    rot_a = np.asarray(rot_e, dtype=np.float64)
    out = {
        "n_eval": int(len(add_a)),
        "add_vocap": round(vocap_official(add_a), 2),
        "adds_vocap": round(vocap_official(adds_a), 2),
        "rot_p95_deg": round(float(np.percentile(rot_a, 95)), 2) if len(rot_a) else None,
        "rot_max_deg": round(float(np.max(rot_a)), 2) if len(rot_a) else None,
        "first_drift_frame": first_drift,
        "worst_frame": worst_frame,
        "worst_add_mm": round(worst_add * 1000.0, 2) if worst_add >= 0 else None,
        "missed": int(np.sum(~np.isfinite(add_a))),
    }
    if window is not None:
        w0, w1 = window
        w_idx = [i for i, fi in enumerate(f_idxs) if w0 <= fi <= w1]
        if w_idx:
            out[f"window_{w0}_{w1}"] = {
                "n": len(w_idx),
                "add_vocap": round(vocap_official(add_a[w_idx]), 2),
                "adds_vocap": round(vocap_official(adds_a[w_idx]), 2),
                "rot_max_deg": round(float(np.max(rot_a[w_idx])), 2),
            }
    return out


def _run_p2p_dexycb_grasped20(ext_root: Path, deps_root: Path, cache_path: Path, seed: int) -> None:
    dex_root = ext_root / "dexycb_s1_836212060125"
    K = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen, avail = _select_dexycb_grasped20(dex_root, seed=seed)

    _add_sys_paths(deps_root)
    for _k in [k for k in sys.modules if k == "sam2" or k.startswith("sam2.")]:
        del sys.modules[_k]
    sys.path[:] = [str(deps_root / "sam2real")] + [q for q in sys.path if "sam2_pkg" not in q]
    sys.path.append(str(_REPO_ROOT / "third_party" / "sam2_pkg"))
    import benchmarks.point2pose_runtime  # noqa: F401
    from bayessurfel_v15.fast_sam2 import FastBatchedSAM2V15, get_shared_fast_sam2
    from benchmarks.point2pose_runtime import PointToPose

    sam_model = get_shared_fast_sam2(device="cuda", image_size=512)
    rows = []
    for item in chosen:
        rel, gi, yid, name = item["scene"], item["ycb_grasp_ind"], item["ycb_id"], item["obj_name"]
        cam = dex_root / rel / "836212060125"
        seq = DexYCBOneViewSequence(cam, K, load_images=True)
        lbl0 = np.load(cam / "labels_000000.npz")
        m0 = (lbl0["seg"] == yid).astype(np.uint8)
        gt0 = np.eye(4, dtype=np.float64); gt0[:3, :4] = lbl0["pose_y"][gi]
        gts = []
        for f in range(seq.num_frames):
            p34 = np.load(cam / f"labels_{f:06d}.npz")["pose_y"][gi]
            if np.isfinite(p34).all() and np.linalg.norm(p34[:, 3]) >= 1e-4:
                gm = np.eye(4, dtype=np.float64); gm[:3, :4] = p34; gts.append(gm)
            else:
                gts.append(None)
        pts = np.loadtxt(str(dex_root / "models" / name / "points.xyz"), dtype=np.float64).reshape(-1, 3)

        sam_t = FastBatchedSAM2V15(1, 480, 640, 512, model=sam_model, device="cuda")
        preds = [None] * seq.num_frames
        err = None
        t_list = []
        with tempfile.TemporaryDirectory(prefix="vn_p2p_") as wd:
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    eng = PointToPose(1, K.copy(), deps_root, Path(wd))
                T_al = None
                for f in range(seq.num_frames):
                    fo = seq.get_frame_causal(f)
                    rgb = fo["rgb"]
                    dc = fo["depth_m"].astype(np.float32).copy()
                    dc[(dc < 0.05) | (dc > 5.0) | (~np.isfinite(dc))] = 0.0
                    ts = time.perf_counter()
                    if f == 0:
                        sam_t.init_objects_from_masks({0: m0.copy()}, rgb, 0, dc)
                        masks = m0[None]
                    else:
                        a, act, _ = sam_t.track_batch_gpu(rgb, depth_t=torch.as_tensor(dc, device="cuda"), frame_id=f, obj_ids=[0])
                        masks = np.zeros((1, 480, 640), dtype=np.uint8)
                        if 0 in act:
                            masks[0] = (a.cpu().numpy()[list(act).index(0)] > 0).astype(np.uint8)
                    with contextlib.redirect_stdout(io.StringIO()):
                        res = eng.step(f, rgb, dc, masks)
                    torch.cuda.synchronize()
                    t_list.append((time.perf_counter() - ts) * 1e3)
                    rp = np.asarray(res, dtype=np.float64).reshape(4, 4)
                    if f == 0:
                        T_al = np.linalg.inv(rp) @ gt0
                    preds[f] = rp @ T_al
                try:
                    eng.close()
                except Exception:
                    pass
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
            finally:
                del sam_t
                gc.collect(); torch.cuda.empty_cache()

        met = _traj_metrics(pts, preds, gts) if err is None else {"error": err}
        rows.append({**item, **met, "step_p95_ms": round(float(np.percentile(t_list[1:], 95)), 2) if len(t_list) > 1 else None})
        print(f"  [P2P DexGrasp] {rel} ({name}, disp={item['gt_disp_mm']}mm): {met.get('add_vocap')}/{met.get('adds_vocap')} drift={met.get('first_drift_frame')}", flush=True)

    ok = [r for r in rows if "add_vocap" in r]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        "avail_counts_with_points_xyz": avail,
        "n_scored": len(ok),
        "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in ok])), 2) if ok else None,
        "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in ok])), 2) if ok else None,
        "sequences": rows,
    }, indent=2) + "\n")
    print(f"WROTE {cache_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-root", type=Path, required=True)
    ap.add_argument("--deps-root", type=Path, required=True)
    ap.add_argument("--extra-models-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--stage", choices=["p2p", "main"], required=True)
    args = ap.parse_args()

    p2p_cache = args.out.parent / "_dexycb_grasped20_p2p.json"
    if args.stage == "p2p":
        _run_p2p_dexycb_grasped20(args.ext_root, args.deps_root, p2p_cache, args.seed)
        return

    from bayessurfel.xfeat_anchor import GPUXFeatAnchor
    from bayessurfel_v15.fast_roma import FastRoMaV15
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, V15Config, configure_deterministic_runtime

    t0 = time.perf_counter()
    gpu_before = _nvidia_smi()
    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)

    # 1. DexYCB S1 DYNAMIC GRASPED OBJECT ONLY (A0 & A8 vs cached P2P P1)
    print("=== [1/5] DexYCB S1 GRASPED-ONLY (A0 & A8) ===", flush=True)
    dex_root = args.ext_root / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen_d, avail_d = _select_dexycb_grasped20(dex_root, seed=args.seed)
    dex_res = {}
    for mode in ("A0", "A8"):
        rows = []
        ovf_m = 0
        for item in chosen_d:
            rel, gi, yid, name = item["scene"], item["ycb_grasp_ind"], item["ycb_id"], item["obj_name"]
            cam = dex_root / rel / "836212060125"
            seq = DexYCBOneViewSequence(cam, K_d, load_images=True)
            lbl0 = np.load(cam / "labels_000000.npz")
            m0 = (lbl0["seg"] == yid).astype(np.uint8)
            gt0 = np.eye(4, dtype=np.float64); gt0[:3, :4] = lbl0["pose_y"][gi]
            gts = []
            for f in range(seq.num_frames):
                p34 = np.load(cam / f"labels_{f:06d}.npz")["pose_y"][gi]
                if np.isfinite(p34).all() and np.linalg.norm(p34[:, 3]) >= 1e-4:
                    gm = np.eye(4, dtype=np.float64); gm[:3, :4] = p34; gts.append(gm)
                else:
                    gts.append(None)
            pts = np.loadtxt(str(dex_root / "models" / name / "points.xyz"), dtype=np.float64).reshape(-1, 3)

            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(K_d, 480, 640, K_obj=1, cfg=V15Config(ablation_mode=mode, sync_events=True, delta_post_m=0.018), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds, tm, ovf_s = [None] * seq.num_frames, [], 0
            try:
                o0 = seq.get_frame_causal(0)
                if trk.initialize_object(0, o0["rgb"], o0["depth_m"].astype(np.float32), m0, frame_id=0, init_sam2=True):
                    preds[0] = gt0
                    for f in range(1, seq.num_frames):
                        fo = seq.get_frame_causal(f)
                        ts = time.perf_counter()
                        poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32))
                        torch.cuda.synchronize()
                        tm.append((time.perf_counter() - ts) * 1e3)
                        ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                        preds[f] = np.asarray(poses[0], dtype=np.float64) @ gt0
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_m = max(ovf_m, ovf_s)
            met = _traj_metrics(pts, preds, gts)
            rows.append({**item, **met, "ovf_max": ovf_s, "step_p95_ms": round(float(np.percentile(tm, 95)), 2) if tm else None})
        dex_res[mode] = {
            "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in rows])), 2),
            "ovf_max": ovf_m,
            "sequences": rows,
        }
        print(f"  [DexGrasp {mode}] {dex_res[mode]['mean_add_vocap']}/{dex_res[mode]['mean_adds_vocap']} ovf={ovf_m}", flush=True)
    p2p_dex = json.loads(p2p_cache.read_text()) if p2p_cache.is_file() else None
    dex_res["P2P_P1"] = p2p_dex
    dex_res["avail_counts_with_points_xyz"] = avail_d

    # 2. HOPE-Video 10/10 (A0 fresh + WP-7A P1 ref)
    print("=== [2/5] HOPE-Video 10/10 (A0) ===", flush=True)
    hope_dir = args.ext_root / "hope_video" / "hope_video"
    mesh_dir = args.ext_root / "hope_video" / "meshes" / "eval"
    hope_rows, ovf_h = [], 0
    for sd in sorted(p for p in hope_dir.iterdir() if p.is_dir()):
        seq = HopeVideoSequence(sd, load_images=True)
        o0 = seq.get_frame_causal(0)
        gt0 = seq.get_gt_eval_only(0)
        meshes = {c: load_hope_mesh_m(mesh_dir / f"{c}.obj") for c in sorted(gt0) if (mesh_dir / f"{c}.obj").is_file()}
        m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
        chosen = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
        configure_deterministic_runtime(seed=args.seed)
        trk = BayesSurfelV15Tracker(o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], K_obj=len(chosen), cfg=V15Config(ablation_mode="A0", sync_events=True), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
        preds = [[None] * len(chosen) for _ in range(seq.num_frames)]
        ovf_s, Toffs = 0, {}
        try:
            for oi, cls in enumerate(chosen):
                if trk.initialize_object(oi, o0["rgb"], o0["depth_m"].astype(np.float32), (m0s[cls] > 0).astype(np.uint8), frame_id=0, init_sam2=True):
                    Toffs[oi] = np.asarray(gt0[cls], dtype=np.float64); preds[0][oi] = Toffs[oi]
            for f in range(1, seq.num_frames):
                fo = seq.get_frame_causal(f)
                poses, _ = trk.step(fo["rgb"], fo["depth_m"].astype(np.float32))
                ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                for oi in Toffs:
                    preds[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs[oi]
        finally:
            trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
        ovf_h = max(ovf_h, ovf_s)
        objs = []
        for oi, cls in enumerate(chosen):
            gts = [seq.get_gt_eval_only(f).get(cls) for f in range(seq.num_frames)]
            objs.append({"obj": cls, **_traj_metrics(meshes[cls][0], [preds[f][oi] for f in range(seq.num_frames)], gts)})
        hope_rows.append({
            "scene": sd.name, "n_frames": seq.num_frames, "ovf_max": ovf_s,
            "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2),
            "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2),
            "per_obj": objs,
        })
    hope_out = {
        "A0": {
            "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in hope_rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in hope_rows])), 2),
            "ovf_max": ovf_h, "scenes": hope_rows,
        },
        "ref_P2P_P1": {"mean_add_vocap": 72.97, "mean_adds_vocap": 79.94},
    }
    print(f"  [HOPE A0] {hope_out['A0']['mean_add_vocap']}/{hope_out['A0']['mean_adds_vocap']} ovf={ovf_h}", flush=True)

    # 3. HO3D-v3 hard occlusion 4 (A0 & A8)
    print("=== [3/5] HO3D-v3 hard occlusion 4 (A0 & A8) ===", flush=True)
    ho3d_res = {}
    for mode in ("A0", "A8"):
        rows, ovf_m = [], 0
        for sn in HO3D_HARD4:
            seq = HO3DSequence(f"{ROOT_HO3D}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
            deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            bb0 = ho3d_frame0_bbox_from_gt3d(seq, sn, 0)
            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode=mode, sync_events=True, delta_post_m=0.018), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds, tm, ovf_s = [None] * seq.num_frames, [], 0
            try:
                if trk.initialize_object(0, rgbs[0], deps[0], None, frame_id=0, init_sam2=True, bbox_xyxy=bb0):
                    Toff = seq.gt_poses[0].astype(np.float64); preds[0] = Toff
                    for f in range(1, seq.num_frames):
                        ts = time.perf_counter()
                        poses, _ = trk.step(rgbs[f], deps[f])
                        torch.cuda.synchronize()
                        tm.append((time.perf_counter() - ts) * 1e3)
                        ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                        preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_m = max(ovf_m, ovf_s)
            gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
            met = _traj_metrics(np.asarray(seq.model_pts, dtype=np.float64), preds, gts)
            rows.append({"seq": sn, "n_frames": seq.num_frames, **met, "ovf_max": ovf_s, "step_p95_ms": round(float(np.percentile(tm, 95)), 2)})
        ho3d_res[mode] = {
            "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in rows])), 2),
            "ovf_max": ovf_m, "sequences": rows,
        }
        print(f"  [HO3D {mode}] {ho3d_res[mode]['mean_add_vocap']}/{ho3d_res[mode]['mean_adds_vocap']}", flush=True)

    # 4. YMT hard dynamic 3 (A0 & A8, incl. f=400..449 fast-flip window!)
    print("=== [4/5] YMT hard dynamic 3 (A0 & A8) ===", flush=True)
    ymt_res = {}
    for mode in ("A0", "A8"):
        rows, ovf_m = [], 0
        for sn in YMT_HARD3:
            seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
            deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=len(seq.objects), cfg=V15Config(ablation_mode=mode, sync_events=True, delta_post_m=0.018), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds = [[None] * len(seq.objects) for _ in range(seq.num_frames)]
            tm, ovf_s, Toffs = [], 0, {}
            try:
                for oi, obj in enumerate(seq.objects):
                    if trk.initialize_object(oi, rgbs[0], deps[0], seq.get_mask(0, obj), frame_id=0, init_sam2=True):
                        Toffs[oi] = seq.get_gt_pose(0, obj).astype(np.float64); preds[0][oi] = Toffs[oi]
                for f in range(1, seq.num_frames):
                    ts = time.perf_counter()
                    poses, _ = trk.step(rgbs[f], deps[f])
                    torch.cuda.synchronize()
                    tm.append((time.perf_counter() - ts) * 1e3)
                    ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                    for oi in Toffs:
                        preds[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs[oi]
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_m = max(ovf_m, ovf_s)
            objs = []
            for oi, obj in enumerate(seq.objects):
                gts = [seq.get_gt_pose(f, obj) for f in range(seq.num_frames)]
                objs.append({"obj": obj, **_traj_metrics(np.asarray(seq.model_pts[obj], dtype=np.float64), [preds[f][oi] for f in range(seq.num_frames)], gts, window=(400, 449))})
            rows.append({
                "seq": sn, "k_obj": len(seq.objects), "n_frames": seq.num_frames, "ovf_max": ovf_s,
                "step_p95_ms": round(float(np.percentile(tm, 95)), 2),
                "mean_add_vocap": round(float(np.mean([o["add_vocap"] for o in objs])), 2),
                "mean_adds_vocap": round(float(np.mean([o["adds_vocap"] for o in objs])), 2),
                "per_obj": objs,
            })
        ymt_res[mode] = {
            "mean_add_vocap": round(float(np.mean([r["mean_add_vocap"] for r in rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["mean_adds_vocap"] for r in rows])), 2),
            "ovf_max": ovf_m, "sequences": rows,
        }
        print(f"  [YMT {mode}] {ymt_res[mode]['mean_add_vocap']}/{ymt_res[mode]['mean_adds_vocap']}", flush=True)

    # 5. YCBInEOAT hard 3 (A0 & A8 inline + paced 30 Hz async)
    print("=== [5/5] EOAT hard 3 (inline & async 30 Hz) ===", flush=True)
    eoat_res = {}
    for tag, mode, sync_ev, paced in [
        ("A0_inline", "A0", True, False),
        ("A8_inline", "A8", True, False),
        ("A0_async30", "A0", False, True),
        ("A8_async30", "A8", False, True),
    ]:
        rows, ovf_m = [], 0
        for sn in EOAT_HARD3:
            seq = YCBInEOATSequence(f"{ROOT_EOAT}/{sn}", ROOT_MODELS)
            rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]
            deps = [seq.get_depth(f) for f in range(seq.num_frames)]
            pts, _ = load_official_model_points(YCBINEOAT_OBJ_MAP[sn], Path(ROOT_MODELS), Path(ROOT_EOAT) / sn, extra_models_dir=args.extra_models_dir)
            configure_deterministic_runtime(seed=args.seed)
            trk = BayesSurfelV15Tracker(seq.K, rgbs[0].shape[0], rgbs[0].shape[1], K_obj=1, cfg=V15Config(ablation_mode=mode, sync_events=sync_ev, delta_post_m=0.018), xfeat=xf, roma=rm, sam_model=sam, device="cuda")
            preds, tm, ovf_s = [None] * seq.num_frames, [], 0
            try:
                if trk.initialize_object(0, rgbs[0], deps[0], seq.get_mask(0), frame_id=0, init_sam2=True):
                    Toff = seq.gt_poses[0].astype(np.float64); preds[0] = Toff
                    for f in range(1, seq.num_frames):
                        ts = time.perf_counter()
                        poses, _ = trk.step(rgbs[f], deps[f])
                        torch.cuda.synchronize()
                        dt = (time.perf_counter() - ts) * 1e3
                        tm.append(dt)
                        if paced and dt < 33.333:
                            time.sleep((33.333 - dt) * 1e-3)
                        ovf_s = max(ovf_s, int(trk.bufs["tile_overflow"].max().item()))
                        preds[f] = np.asarray(poses[0], dtype=np.float64) @ Toff
            finally:
                trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
            ovf_m = max(ovf_m, ovf_s)
            gts = [seq.gt_poses[f].astype(np.float64) if seq.gt_poses[f] is not None else None for f in range(seq.num_frames)]
            met = _traj_metrics(pts, preds, gts)
            tma = np.asarray(tm, dtype=np.float64)
            rows.append({
                "seq": sn, "n_frames": seq.num_frames, **met, "ovf_max": ovf_s,
                "step_mean_ms": round(float(tma.mean()), 2), "step_p95_ms": round(float(np.percentile(tma, 95)), 2),
                "miss_gt_33_33ms_pct": round(float(np.mean(tma > 33.333) * 100.0), 2),
            })
        eoat_res[tag] = {
            "mean_add_vocap": round(float(np.mean([r["add_vocap"] for r in rows])), 2),
            "mean_adds_vocap": round(float(np.mean([r["adds_vocap"] for r in rows])), 2),
            "ovf_max": ovf_m, "sequences": rows,
        }
        print(f"  [EOAT {tag}] {eoat_res[tag]['mean_add_vocap']}/{eoat_res[tag]['mean_adds_vocap']}", flush=True)

    out = {
        "protocol": "Phase 3 Step 3.0 BayesSurfel-vNext Hard-Dynamic Baseline Harness (frozen 52b0595, zero core edits, zero post-t0 GT)",
        "frozen_commit": "52b0595",
        "seed": args.seed,
        "gpu_before": gpu_before,
        "gpu_after": _nvidia_smi(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dexycb_grasped_only_20": dex_res,
        "hope_video_all10": hope_out,
        "ho3d_hard4": ho3d_res,
        "ymt_hard3": ymt_res,
        "eoat_hard3": eoat_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
