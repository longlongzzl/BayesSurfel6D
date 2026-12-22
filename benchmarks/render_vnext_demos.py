"""Render honest V3 comparison demos into results/vnext_demos/ (H.264 yuv420p @ 30fps, <40 MiB total):
  N1_real_dexycb_grasped_3way.mp4    : DexYCB moving grasped object (ycb_grasp_ind) — V3_A8 | v15.2 A0 | P2P P1
  N2_real_hope_scene0003_3way.mp4    : HOPE scene_0003 — V3_A8 | v15.2 A0 | P2P P1
  N3_real_ho3d_ap10_2way.mp4         : HO3D AP10 — V3_A8 | v15.2 A0
  N4_real_eoat_bleach0_async_2way.mp4: EOAT bleach0 30 Hz async — V3_A8 | v15.2 A8
  N5_real_ymt_k3_2way.mp4            : YMT K=3 (tight OBBs) — V3_A8 | v15.2 A0
  vnext_demos_contact_sheet.jpg      : 2x3 QA contact sheet

Isolated --stage p2p subprocess prevents sam2real vs FastRoMaV15 BFloat16 dtype clash.
Zero post-t0 GT fed to any tracker; direct GPU trk.bufs['tile_overflow'] readback.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import trimesh
import yaml
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.ycbineoat_eval import YCBINEOAT_OBJ_MAP, YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from benchmarks.baselines.point2pose_causal import _add_sys_paths
from benchmarks.datasets.dexycb_oneview import DexYCBOneViewSequence
from benchmarks.datasets.hope_video import HopeVideoSequence, load_hope_mesh_m, render_zbuffer_masks_t0
from benchmarks.eval_eoat_official_parity import load_official_model_points
from benchmarks.eval_isaac_s1_s4 import _compute_tight_obb_corners, _draw_3d_bbox
from benchmarks.eval_v15_all33_frozen import ROOT_EOAT, ROOT_HO3D, ROOT_MODELS, ROOT_YMT, ho3d_frame0_bbox_from_gt3d
from benchmarks.eval_vnext_hard_suite import _load_dexycb_K, _select_dexycb_grasped20, _traj_metrics

OBJ_COLORS_BGR = [
    (40, 220, 120),   # green
    (40, 185, 255),   # amber
    (255, 160, 60),   # blue
]


def _open_h264(out_mp4: Path, w: int, h: int, ffmpeg_bin: str, fps: int = 30):
    cmd = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _draw_panel(rgb: np.ndarray, K: np.ndarray, poses_list: list[np.ndarray | None], obbs_list: list[np.ndarray], title: str, subtitle: str, badge_bgr: tuple[int, int, int]) -> np.ndarray:
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for oi, p in enumerate(poses_list):
        if p is not None and np.isfinite(p).all() and np.linalg.det(p[:3, :3]) > 0.99:
            _draw_3d_bbox(img, obbs_list[oi], p, K, OBJ_COLORS_BGR[oi % len(OBJ_COLORS_BGR)], thickness=2)
        else:
            cv2.putText(img, "LOST", (18, 86 + 24 * oi), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 255), 2, cv2.LINE_AA)
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 50), (18, 22, 30), -1)
    cv2.rectangle(img, (8, 8), (8 + max(130, len(title) * 9 + 14), 29), badge_bgr, -1)
    cv2.putText(img, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (195, 225, 215), 1, cv2.LINE_AA)
    return img


def _err_mm(pts: np.ndarray, p: np.ndarray | None, g: np.ndarray | None) -> float:
    if g is None or p is None or (not np.isfinite(g).all()) or (not np.isfinite(p).all()):
        return float("nan")
    pp = pts @ p[:3, :3].T + p[:3, 3]
    gg = pts @ g[:3, :3].T + g[:3, 3]
    return float(np.linalg.norm(gg - pp, axis=1).mean() * 1000.0)


def _run_p2p_cache(args, cache_path: Path) -> None:
    """Isolated subprocess for causal Point2Pose P1 on highest-motion DexYCB grasped seq & HOPE scene_0003."""
    _add_sys_paths(args.deps_root)
    for _k in [k for k in sys.modules if k == "sam2" or k.startswith("sam2.")]:
        del sys.modules[_k]
    sys.path[:] = [str(args.deps_root / "sam2real")] + [q for q in sys.path if "sam2_pkg" not in q]
    sys.path.append(str(REPO_ROOT / "third_party" / "sam2_pkg"))
    import benchmarks.point2pose_runtime  # noqa: F401
    from bayessurfel_v15.fast_sam2 import FastBatchedSAM2V15, get_shared_fast_sam2
    from benchmarks.point2pose_runtime import PointToPose

    sam_model = get_shared_fast_sam2(device="cuda", image_size=512)

    def _run_p2p_objs(rgbs, deps, K, init_masks, gt0_list):
        H, W = rgbs[0].shape[:2]
        n_f = len(rgbs)
        K_o = len(init_masks)
        out = [[None] * K_o for _ in range(n_f)]
        for oi, m0 in enumerate(init_masks):
            sam_t = FastBatchedSAM2V15(1, H, W, 512, model=sam_model, device="cuda")
            with tempfile.TemporaryDirectory(prefix="vn_d_p2p_") as wd:
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        eng = PointToPose(1, K.copy(), args.deps_root, Path(wd))
                    T_al = None
                    for f in range(n_f):
                        rgb = rgbs[f]
                        dc = deps[f].astype(np.float32).copy()
                        dc[(dc < 0.05) | (dc > 5.0) | (~np.isfinite(dc))] = 0.0
                        if f == 0:
                            sam_t.init_objects_from_masks({0: (m0 > 0).astype(np.uint8)}, rgb, 0, dc)
                            masks = (m0 > 0).astype(np.uint8)[None]
                        else:
                            a, act, _ = sam_t.track_batch_gpu(rgb, depth_t=torch.as_tensor(dc, device="cuda"), frame_id=f, obj_ids=[0])
                            masks = np.zeros((1, H, W), dtype=np.uint8)
                            if 0 in act:
                                masks[0] = (a.cpu().numpy()[list(act).index(0)] > 0).astype(np.uint8)
                        with contextlib.redirect_stdout(io.StringIO()):
                            res = eng.step(f, rgb, dc, masks)
                        rp = np.asarray(res, dtype=np.float64).reshape(4, 4)
                        if f == 0:
                            T_al = np.linalg.inv(rp) @ gt0_list[oi]
                        out[f][oi] = (rp @ T_al).tolist()
                    try:
                        eng.close()
                    except Exception:
                        pass
                finally:
                    del sam_t; gc.collect(); torch.cuda.empty_cache()
        return out

    dex_root = args.ext_root / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=args.seed)
    dex_item = max(chosen_d, key=lambda x: float(x.get("gt_disp_mm", 0.0)))
    cam = dex_root / dex_item["scene"] / "836212060125"
    d_seq = DexYCBOneViewSequence(cam, K_d, load_images=True)
    d_rgbs = [d_seq.get_frame_causal(f)["rgb"] for f in range(d_seq.num_frames)]
    d_deps = [d_seq.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(d_seq.num_frames)]
    lbl0 = np.load(cam / "labels_000000.npz")
    d_m0 = (lbl0["seg"] == dex_item["ycb_id"]).astype(np.uint8)
    d_gt0 = np.eye(4, dtype=np.float64); d_gt0[:3, :4] = lbl0["pose_y"][dex_item["ycb_grasp_ind"]]
    print(f"  [P2P] DexYCB {dex_item['scene']} ({dex_item['obj_name']}, disp={dex_item.get('gt_disp_mm')}mm)", flush=True)
    dex_abs = _run_p2p_objs(d_rgbs, d_deps, K_d, [d_m0], [d_gt0])

    sd = args.ext_root / "hope_video" / "hope_video" / "scene_0003"
    md = args.ext_root / "hope_video" / "meshes" / "eval"
    h_seq = HopeVideoSequence(sd, load_images=True)
    o0 = h_seq.get_frame_causal(0); gt0 = h_seq.get_gt_eval_only(0)
    meshes = {c: load_hope_mesh_m(md / f"{c}.obj") for c in sorted(gt0) if (md / f"{c}.obj").is_file()}
    m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
    chosen_h = sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
    h_rgbs = [h_seq.get_frame_causal(f)["rgb"] for f in range(h_seq.num_frames)]
    h_deps = [h_seq.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(h_seq.num_frames)]
    print(f"  [P2P] HOPE scene_0003 {chosen_h}", flush=True)
    hope_abs = _run_p2p_objs(h_rgbs, h_deps, o0["K"], [(m0s[c] > 0).astype(np.uint8) for c in chosen_h], [np.asarray(gt0[c], dtype=np.float64) for c in chosen_h])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        "dex_item": dex_item, "dex_abs": dex_abs,
        "hope_chosen": chosen_h, "hope_abs": hope_abs,
    }))
    print(f"WROTE P2P cache {cache_path}", flush=True)

def _run_tracker_traj(K, rgbs, deps, init_masks, init_bboxes, Toffs, cfg, xf, rm, sam, seed, paced=False):
    from bayessurfel_v15.tracker_v15 import BayesSurfelV15Tracker, configure_deterministic_runtime
    H, W = rgbs[0].shape[:2]
    K_obj = len(Toffs)
    configure_deterministic_runtime(seed=seed)
    trk = BayesSurfelV15Tracker(K, H, W, K_obj=K_obj, cfg=cfg, xfeat=xf, roma=rm, sam_model=sam, device="cuda")
    preds = [[None] * K_obj for _ in range(len(rgbs))]
    ovf = 0
    try:
        for oi in range(K_obj):
            m0 = init_masks[oi] if init_masks is not None else None
            b0 = init_bboxes[oi] if init_bboxes is not None else None
            if trk.initialize_object(oi, rgbs[0], deps[0], m0, frame_id=0, init_sam2=True, bbox_xyxy=b0):
                preds[0][oi] = Toffs[oi]
        for f in range(1, len(rgbs)):
            ts = time.perf_counter()
            poses, _ = trk.step(rgbs[f], deps[f])
            torch.cuda.synchronize()
            dt = (time.perf_counter() - ts) * 1e3
            if paced and dt < 33.333:
                time.sleep((33.333 - dt) * 1e-3)
            ovf = max(ovf, int(trk.bufs["tile_overflow"].max().item()))
            for oi in range(K_obj):
                preds[f][oi] = np.asarray(poses[oi], dtype=np.float64) @ Toffs[oi]
    finally:
        trk.close(); del trk; gc.collect(); torch.cuda.empty_cache()
    return preds, ovf


def _render_all(args) -> None:
    from bayessurfel.xfeat_anchor import GPUXFeatAnchor
    from bayessurfel_v15.fast_roma import FastRoMaV15
    from bayessurfel_v15.fast_sam2 import get_shared_fast_sam2
    from bayessurfel_v15.tracker_v15 import V15Config, configure_deterministic_runtime

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "_p2p_demo_cache.json"
    p2p_cache = json.loads(cache_path.read_text()) if cache_path.is_file() else None

    configure_deterministic_runtime(seed=args.seed)
    xf = GPUXFeatAnchor.get(device="cuda")
    rm = FastRoMaV15.get(res=336, device="cuda", decoder_dtype="bfloat16")
    sam = get_shared_fast_sam2(device="cuda", image_size=512)
    ff = args.ffmpeg_bin
    contact_tiles = []
    manifest = {"demos": [], "ovf_max": 0}

    def _save_video(name, frames_bgr, fps=30):
        out_p = out_dir / name
        h, w = frames_bgr[0].shape[:2]
        # Ensure even dims for yuv420p
        h2, w2 = (h // 2) * 2, (w // 2) * 2
        proc = _open_h264(out_p, w2, h2, ff, fps=fps)
        for fr in frames_bgr:
            proc.stdin.write(np.ascontiguousarray(fr[:h2, :w2]).tobytes())
        proc.stdin.close(); proc.wait()
        assert proc.returncode == 0, f"ffmpeg failed on {name}"
        mb = out_p.stat().st_size / (1024 * 1024)
        print(f"  WROTE {out_p} ({len(frames_bgr)}f, {mb:.2f} MiB)", flush=True)
        mid = frames_bgr[len(frames_bgr) // 2]
        contact_tiles.append((name.replace(".mp4", ""), mid))
        return round(mb, 3)

    # N1: DexYCB moving grasped object (ycb_grasp_ind) — V3_A8 | v15.2 A0 (| P2P P1 if cached)
    dex_root = args.ext_root / "dexycb_s1_836212060125"
    K_d = _load_dexycb_K(dex_root / "calibration", "836212060125")
    chosen_d, _ = _select_dexycb_grasped20(dex_root, seed=args.seed)
    dex_item = p2p_cache["dex_item"] if p2p_cache else max(chosen_d, key=lambda x: float(x.get("gt_disp_mm", 0.0)))
    cam = dex_root / dex_item["scene"] / "836212060125"
    d_seq = DexYCBOneViewSequence(cam, K_d, load_images=True)
    d_rgbs = [d_seq.get_frame_causal(f)["rgb"] for f in range(d_seq.num_frames)]
    d_deps = [d_seq.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(d_seq.num_frames)]
    lbl0 = np.load(cam / "labels_000000.npz")
    m0 = (lbl0["seg"] == dex_item["ycb_id"]).astype(np.uint8)
    gt0 = np.eye(4, dtype=np.float64); gt0[:3, :4] = lbl0["pose_y"][dex_item["ycb_grasp_ind"]]
    d_gts = []
    for f in range(d_seq.num_frames):
        p34 = np.load(cam / f"labels_{f:06d}.npz")["pose_y"][dex_item["ycb_grasp_ind"]]
        if np.isfinite(p34).all() and np.linalg.norm(p34[:, 3]) >= 1e-4:
            gm = np.eye(4, dtype=np.float64); gm[:3, :4] = p34; d_gts.append(gm)
        else:
            d_gts.append(None)
    pts_d = np.loadtxt(str(dex_root / "models" / dex_item["obj_name"] / "points.xyz"), dtype=np.float64).reshape(-1, 3)
    obb_d = _compute_tight_obb_corners(pts_d)
    p_v3, o1 = _run_tracker_traj(K_d, d_rgbs, d_deps, [m0], None, [gt0], V15Config(ablation_mode="A8", sync_events=True, use_vnext_v3=True), xf, rm, sam, args.seed)
    p_v0, o2 = _run_tracker_traj(K_d, d_rgbs, d_deps, [m0], None, [gt0], V15Config(ablation_mode="A0", sync_events=True), xf, rm, sam, args.seed)
    manifest["ovf_max"] = max(manifest["ovf_max"], o1, o2)
    m_v3 = _traj_metrics(pts_d, [x[0] for x in p_v3], d_gts)
    m_v0 = _traj_metrics(pts_d, [x[0] for x in p_v0], d_gts)
    p_p2p = [[np.asarray(x[0], dtype=np.float64) if x[0] is not None else None] for x in p2p_cache["dex_abs"]] if (p2p_cache and "dex_abs" in p2p_cache) else None
    m_p2p = _traj_metrics(pts_d, [x[0] for x in p_p2p], d_gts) if p_p2p else None
    frs = []
    for f in range(len(d_rgbs)):
        panels = [
            _draw_panel(d_rgbs[f], K_d, p_v3[f], [obb_d], "REAL: vNext V3_A8", f"f={f:03d} {dex_item['obj_name']} ADD={m_v3['add_vocap']:.1f} err={_err_mm(pts_d, p_v3[f][0], d_gts[f]):.1f}mm", (40, 160, 50)),
            _draw_panel(d_rgbs[f], K_d, p_v0[f], [obb_d], "REAL: v15.2 A0", f"f={f:03d} ADD={m_v0['add_vocap']:.1f} err={_err_mm(pts_d, p_v0[f][0], d_gts[f]):.1f}mm", (160, 110, 30)),
        ]
        if p_p2p is not None:
            panels.append(_draw_panel(d_rgbs[f], K_d, p_p2p[f], [obb_d], "REAL: Point2Pose P1", f"f={f:03d} ADD={m_p2p['add_vocap']:.1f} err={_err_mm(pts_d, p_p2p[f][0], d_gts[f]):.1f}mm", (50, 90, 180)))
        frs.append(np.hstack(panels))
    n1_name = "N1_real_dexycb_grasped_3way.mp4" if p_p2p else "N1_real_dexycb_grasped_2way.mp4"
    mb = _save_video(n1_name, frs)
    manifest["demos"].append({"file": n1_name, "mb": mb, "v3": m_v3, "v15_a0": m_v0, "p2p": m_p2p, "obj": dex_item["obj_name"]})

    # N2: HOPE scene_0003 — V3_A8 | v15.2 A0 (| P2P P1 if cached)
    sd = args.ext_root / "hope_video" / "hope_video" / "scene_0003"; md = args.ext_root / "hope_video" / "meshes" / "eval"
    h_seq = HopeVideoSequence(sd, load_images=True)
    o0 = h_seq.get_frame_causal(0); gt0 = h_seq.get_gt_eval_only(0)
    meshes = {c: load_hope_mesh_m(md / f"{c}.obj") for c in sorted(gt0) if (md / f"{c}.obj").is_file()}
    m0s = render_zbuffer_masks_t0(gt0, meshes, o0["K"], o0["rgb"].shape[0], o0["rgb"].shape[1], obs_depth_m=o0["depth_m"], depth_tol_m=0.05, min_pixels=200)
    chosen_h = p2p_cache["hope_chosen"] if p2p_cache else sorted(m0s.keys(), key=lambda k: int(m0s[k].sum()), reverse=True)[:3]
    h_rgbs = [h_seq.get_frame_causal(f)["rgb"] for f in range(h_seq.num_frames)]
    h_deps = [h_seq.get_frame_causal(f)["depth_m"].astype(np.float32) for f in range(h_seq.num_frames)]
    obbs_h = [_compute_tight_obb_corners(meshes[c][0]) for c in chosen_h]
    Toffs_h = [np.asarray(gt0[c], dtype=np.float64) for c in chosen_h]
    p_v3, o1 = _run_tracker_traj(o0["K"], h_rgbs, h_deps, [(m0s[c] > 0).astype(np.uint8) for c in chosen_h], None, Toffs_h, V15Config(ablation_mode="A8", sync_events=True, use_vnext_v3=True), xf, rm, sam, args.seed)
    p_v0, o2 = _run_tracker_traj(o0["K"], h_rgbs, h_deps, [(m0s[c] > 0).astype(np.uint8) for c in chosen_h], None, Toffs_h, V15Config(ablation_mode="A0", sync_events=True), xf, rm, sam, args.seed)
    manifest["ovf_max"] = max(manifest["ovf_max"], o1, o2)
    gts_h = [[h_seq.get_gt_eval_only(f).get(c) for f in range(h_seq.num_frames)] for c in chosen_h]
    sc_v3 = float(np.mean([_traj_metrics(meshes[c][0], [p_v3[f][oi] for f in range(h_seq.num_frames)], gts_h[oi])["add_vocap"] for oi, c in enumerate(chosen_h)]))
    sc_v0 = float(np.mean([_traj_metrics(meshes[c][0], [p_v0[f][oi] for f in range(h_seq.num_frames)], gts_h[oi])["add_vocap"] for oi, c in enumerate(chosen_h)]))
    p_p2p_h = [[np.asarray(x[oi], dtype=np.float64) if x[oi] is not None else None for oi in range(len(chosen_h))] for x in p2p_cache["hope_abs"]] if (p2p_cache and "hope_abs" in p2p_cache) else None
    sc_p2p = float(np.mean([_traj_metrics(meshes[c][0], [p_p2p_h[f][oi] for f in range(h_seq.num_frames)], gts_h[oi])["add_vocap"] for oi, c in enumerate(chosen_h)])) if p_p2p_h else None
    frs = []
    for f in range(len(h_rgbs)):
        panels = [
            _draw_panel(h_rgbs[f], o0["K"], p_v3[f], obbs_h, "REAL: vNext V3_A8", f"f={f:03d} HOPE scene_0003 ADD={sc_v3:.2f}", (40, 160, 50)),
            _draw_panel(h_rgbs[f], o0["K"], p_v0[f], obbs_h, "REAL: v15.2 A0", f"f={f:03d} HOPE scene_0003 ADD={sc_v0:.2f}", (160, 110, 30)),
        ]
        if p_p2p_h is not None:
            panels.append(_draw_panel(h_rgbs[f], o0["K"], p_p2p_h[f], obbs_h, "REAL: Point2Pose P1", f"f={f:03d} HOPE scene_0003 ADD={sc_p2p:.2f}", (50, 90, 180)))
        frs.append(np.hstack(panels))
    n2_name = "N2_real_hope_scene0003_3way.mp4" if p_p2p_h else "N2_real_hope_scene0003_2way.mp4"
    mb = _save_video(n2_name, frs)
    manifest["demos"].append({"file": n2_name, "mb": mb, "v3_add": round(sc_v3, 2), "v15_a0_add": round(sc_v0, 2), "p2p_add": round(sc_p2p, 2) if sc_p2p is not None else None})

    # N3: HO3D AP10 — V3_A8 | v15.2 A0
    seq = HO3DSequence(f"{ROOT_HO3D}/AP10", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    bb0 = ho3d_frame0_bbox_from_gt3d(seq, "AP10", 0); Toff = seq.gt_poses[0].astype(np.float64)
    pts_h = np.asarray(seq.model_pts, dtype=np.float64); obb_h = _compute_tight_obb_corners(pts_h)
    gts_ap = [g.astype(np.float64) if g is not None else None for g in seq.gt_poses]
    p_v3, o1 = _run_tracker_traj(seq.K, rgbs, deps, None, [bb0], [Toff], V15Config(ablation_mode="A8", sync_events=True, use_vnext_v3=True), xf, rm, sam, args.seed)
    p_v0, o2 = _run_tracker_traj(seq.K, rgbs, deps, None, [bb0], [Toff], V15Config(ablation_mode="A0", sync_events=True), xf, rm, sam, args.seed)
    manifest["ovf_max"] = max(manifest["ovf_max"], o1, o2)
    m3 = _traj_metrics(pts_h, [x[0] for x in p_v3], gts_ap); m0_m = _traj_metrics(pts_h, [x[0] for x in p_v0], gts_ap)
    frs = [np.hstack([
        _draw_panel(rgbs[f], seq.K, p_v3[f], [obb_h], "REAL: vNext V3_A8", f"f={f:03d} HO3D AP10 ADD={m3['add_vocap']:.2f} err={_err_mm(pts_h, p_v3[f][0], gts_ap[f]):.1f}mm", (40, 160, 50)),
        _draw_panel(rgbs[f], seq.K, p_v0[f], [obb_h], "REAL: v15.2 A0", f"f={f:03d} HO3D AP10 ADD={m0_m['add_vocap']:.2f} err={_err_mm(pts_h, p_v0[f][0], gts_ap[f]):.1f}mm", (160, 110, 30)),
    ]) for f in range(len(rgbs))]
    mb = _save_video("N3_real_ho3d_ap10_2way.mp4", frs)
    manifest["demos"].append({"file": "N3_real_ho3d_ap10_2way.mp4", "mb": mb, "v3": m3, "v15_a0": m0_m})

    # N4: EOAT bleach0 30 Hz async — V3_A8 | v15.2 A8
    seq = YCBInEOATSequence(f"{ROOT_EOAT}/bleach0", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    pts_e, _ = load_official_model_points(YCBINEOAT_OBJ_MAP["bleach0"], Path(ROOT_MODELS), Path(ROOT_EOAT) / "bleach0", extra_models_dir=args.extra_models_dir)
    obb_e = _compute_tight_obb_corners(pts_e); Toff = seq.gt_poses[0].astype(np.float64)
    gts_e = [g.astype(np.float64) if g is not None else None for g in seq.gt_poses]
    p_v3, o1 = _run_tracker_traj(seq.K, rgbs, deps, [seq.get_mask(0)], None, [Toff], V15Config(ablation_mode="A8", sync_events=False, use_vnext_v3=True, v3_fixed_release=True), xf, rm, sam, args.seed, paced=True)
    p_v8, o2 = _run_tracker_traj(seq.K, rgbs, deps, [seq.get_mask(0)], None, [Toff], V15Config(ablation_mode="A8", sync_events=False, delta_post_m=0.018), xf, rm, sam, args.seed, paced=True)
    manifest["ovf_max"] = max(manifest["ovf_max"], o1, o2)
    m3 = _traj_metrics(pts_e, [x[0] for x in p_v3], gts_e); m8 = _traj_metrics(pts_e, [x[0] for x in p_v8], gts_e)
    frs = [np.hstack([
        _draw_panel(rgbs[f], seq.K, p_v3[f], [obb_e], "REAL: vNext V3_A8 async30", f"f={f:03d} EOAT bleach0 ADD={m3['add_vocap']:.2f}", (40, 160, 50)),
        _draw_panel(rgbs[f], seq.K, p_v8[f], [obb_e], "REAL: v15.2 A8 async30", f"f={f:03d} EOAT bleach0 ADD={m8['add_vocap']:.2f}", (160, 110, 30)),
    ]) for f in range(len(rgbs))]
    mb = _save_video("N4_real_eoat_bleach0_async_2way.mp4", frs)
    manifest["demos"].append({"file": "N4_real_eoat_bleach0_async_2way.mp4", "mb": mb, "v3": m3, "v15_a8": m8})

    # N5: YMT K=3 (tight OBBs) — V3_A8 | v15.2 A0
    sn = "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box"
    seq = YCBMultiTrackSequence(f"{ROOT_YMT}/{sn}", ROOT_MODELS)
    rgbs = [seq.get_rgb(f) for f in range(seq.num_frames)]; deps = [seq.get_depth(f) for f in range(seq.num_frames)]
    obbs_y = [_compute_tight_obb_corners(np.asarray(seq.model_pts[o], dtype=np.float64)) for o in seq.objects]
    Toffs_y = [seq.get_gt_pose(0, o).astype(np.float64) for o in seq.objects]
    m0s_y = [seq.get_mask(0, o) for o in seq.objects]
    p_v3, o1 = _run_tracker_traj(seq.K, rgbs, deps, m0s_y, None, Toffs_y, V15Config(ablation_mode="A8", sync_events=True, use_vnext_v3=True), xf, rm, sam, args.seed)
    p_v0, o2 = _run_tracker_traj(seq.K, rgbs, deps, m0s_y, None, Toffs_y, V15Config(ablation_mode="A0", sync_events=True), xf, rm, sam, args.seed)
    manifest["ovf_max"] = max(manifest["ovf_max"], o1, o2)
    sc3 = float(np.mean([_traj_metrics(np.asarray(seq.model_pts[o], dtype=np.float64), [p_v3[f][oi] for f in range(len(rgbs))], [seq.get_gt_pose(f, o) for f in range(len(rgbs))])["add_vocap"] for oi, o in enumerate(seq.objects)]))
    sc0 = float(np.mean([_traj_metrics(np.asarray(seq.model_pts[o], dtype=np.float64), [p_v0[f][oi] for f in range(len(rgbs))], [seq.get_gt_pose(f, o) for f in range(len(rgbs))])["add_vocap"] for oi, o in enumerate(seq.objects)]))
    frs = [np.hstack([
        _draw_panel(rgbs[f], seq.K, p_v3[f], obbs_y, "REAL: vNext V3_A8", f"f={f:03d} YMT K=3 ADD={sc3:.2f}", (40, 160, 50)),
        _draw_panel(rgbs[f], seq.K, p_v0[f], obbs_y, "REAL: v15.2 A0", f"f={f:03d} YMT K=3 ADD={sc0:.2f}", (160, 110, 30)),
    ]) for f in range(len(rgbs))]
    mb = _save_video("N5_real_ymt_k3_2way.mp4", frs)
    manifest["demos"].append({"file": "N5_real_ymt_k3_2way.mp4", "mb": mb, "v3_add": round(sc3, 2), "v15_a0_add": round(sc0, 2)})

    # Build 2x3 contact sheet
    tiles = []
    for title, fr in contact_tiles:
        t = cv2.resize(fr, (640, 240), interpolation=cv2.INTER_AREA)
        cv2.putText(t, title, (8, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) < 6:
        tiles.append(np.full((240, 640, 3), 24, dtype=np.uint8))
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])
    cv2.imwrite(str(out_dir / "vnext_demos_contact_sheet.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    manifest["total_mb"] = round(sum(d["mb"] for d in manifest["demos"]), 2)
    (out_dir / "vnext_demos_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"WROTE contact sheet & manifest (total={manifest['total_mb']} MiB, ovf={manifest['ovf_max']})", flush=True)


def main() -> None:
    _def_ext = os.environ.get("BAYESSURFEL_EXT_ROOT") or str(REPO_ROOT.parent / "datasets" / "external_wp6")
    _def_extra = os.environ.get("BAYESSURFEL_EXTRA_MODELS") or ""
    _def_deps = os.environ.get("POINT2POSE_DEPS") or ""
    _def_ff = os.environ.get("FFMPEG_BIN") or "ffmpeg"
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["p2p", "render"], required=True)
    ap.add_argument("--ext-root", type=Path, default=Path(_def_ext))
    ap.add_argument("--extra-models-dir", type=Path, default=(Path(_def_extra) if _def_extra else None))
    ap.add_argument("--deps-root", type=Path, default=(Path(_def_deps) if _def_deps else None))
    ap.add_argument("--ffmpeg-bin", type=str, default=_def_ff)
    ap.add_argument("--out-dir", type=Path, default=Path("results/vnext_demos"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.stage == "p2p":
        _run_p2p_cache(args, args.out_dir / "_p2p_demo_cache.json")
    else:
        _render_all(args)


if __name__ == "__main__":
    main()
