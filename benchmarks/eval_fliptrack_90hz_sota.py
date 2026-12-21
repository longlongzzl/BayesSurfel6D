"""Option 3 High-FPS Realistic SAPIEN Physics Benchmark: FlipTrack-90Hz vs 30Hz (4-Method Live SOTA Comparison)
+ V10 Side-by-Side 4-Method Showcase Video Recorder!

Evaluates 4 LIVE trackers on the EXACT SAME RTX 5090 across realistic textured YCB objects undergoing:
  1. Fast 420 deg/s in-hand / gripper tumble + knockback flip (90 Hz native vs 30 Hz decimated!)
  2. Sweeping robotic gripper occlusion + rapid re-entry!
  3. Realistic RealSense D405/D435i correlated stereo depth noise + flying edge pixels!

Methods compared head-to-head (ZERO-MASK-AFTER-FRAME-0!):
  - KinectFusion-ICP (Zero-CAD baseline)
  - BundleTrack-XFeat (Zero-CAD Keyframe Pose-Graph + ICP, IROS 2021 faithful GPU port)
  - Official NVlabs FoundationPose (CAD-Known, CVPR 2024)
  - BayesSurfel-6D v4.2 (Zero-CAD, Twist-Swing Roll-Invariant XFeat + Two-Factor Bayesian EM)
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import shutil
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
import sapien
import torch
import trimesh

from bayessurfel.async_semantics import AsyncDINOv2Stream
from bayessurfel.baselines_5090 import BundleTrackBaseline, KinectFusionICPBaseline
from bayessurfel.cuda_kernels import FusedBayesSurfelCUDA
from bayessurfel.foundationpose_5090 import FoundationPose5090
from bayessurfel.real_tracker import RealWorldBayesSurfelTracker
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch, compute_bop_auc
from sim.sapien_benchmark import _add_realistic_d405_noise, _quat_mul, _rotvec_to_quat_wxyz


ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")


def render_ycb_fliptrack_seq(
    obj_name: str,
    num_frames_90hz: int = 240,
    total_angle_deg: float = 380.0,
    with_gripper_sweep: bool = True,
    seed: int = 42,
):
    """Render photorealistic 90 Hz RGB-D sequence of a real textured YCB mesh in SAPIEN 3.0.2."""
    mesh_path = os.path.join(ROOT_MODELS, obj_name, "textured_simple.obj")
    if not os.path.exists(mesh_path):
        mesh_path = os.path.join(ROOT_MODELS, obj_name, "textured.obj")
    mesh = trimesh.load(mesh_path, force="mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, 2048)
    model_pts = pts.astype(np.float32)
    bmin, bmax = mesh.bounds[0].astype(np.float32), mesh.bounds[1].astype(np.float32)

    rng = np.random.default_rng(seed)
    W, H = 640, 480
    F_cv_gl = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)

    scene = sapien.Scene()
    scene.set_ambient_light([0.52, 0.52, 0.52])
    scene.add_directional_light([0.35, 0.55, -0.78], [0.90, 0.90, 0.86])
    scene.add_directional_light([-0.45, -0.40, -0.55], [0.40, 0.42, 0.46])

    # Matte workshop tabletop backdrop at x = 0.88 m
    bg_b = scene.create_actor_builder()
    mat_bg = sapien.render.RenderMaterial(base_color=[0.24, 0.27, 0.31, 1.0], roughness=0.88, metallic=0.0)
    bg_b.add_box_visual(half_size=[0.02, 0.9, 0.7], material=mat_bg)
    bg_actor = bg_b.build_kinematic(name="table_bg")
    bg_actor.set_pose(sapien.Pose([0.88, 0.0, 0.0]))

    # Textured YCB object
    ob = scene.create_actor_builder()
    ob.add_visual_from_file(mesh_path, scale=[1.0, 1.0, 1.0])
    actor = ob.build_kinematic(name=obj_name)
    aid = actor.per_scene_id

    # Robotic gripper paddle occluder
    occ_actor = None
    if with_gripper_sweep:
        gb = scene.create_actor_builder()
        mat_g = sapien.render.RenderMaterial(base_color=[0.18, 0.20, 0.23, 1.0], roughness=0.45, metallic=0.65)
        gb.add_box_visual(half_size=[0.018, 0.065, 0.11], material=mat_g)
        occ_actor = gb.build_kinematic(name="robot_gripper_paddle")
        occ_actor.set_pose(sapien.Pose([5.0, 0.0, 0.0]))

    cam = scene.add_camera("wrist_d405", W, H, math.radians(56.0), 0.05, 5.0)
    cam.set_local_pose(sapien.Pose([0.0, 0.0, 0.0]))
    scene.update_render()
    K = cam.get_intrinsic_matrix().astype(np.float32)
    T_cv_world = F_cv_gl @ np.linalg.inv(cam.get_model_matrix()).astype(np.float32)

    # Dynamic multi-axis robotic wrist flip + knockback impulse (peaks ~450 deg/s in middle burst!)
    ax1 = np.array([0.22, 0.35, 0.91], dtype=np.float32); ax1 /= np.linalg.norm(ax1)
    ax2 = np.array([0.85, -0.42, 0.32], dtype=np.float32); ax2 /= np.linalg.norm(ax2)
    q_init = _rotvec_to_quat_wxyz(np.array([0.12, -0.18, 0.25], dtype=np.float32))
    frames = []
    for t in range(num_frames_90hz):
        s = t / max(1, num_frames_90hz - 1)
        # Non-uniform angular velocity with sharp disturbance burst around s in [0.22, 0.45] and [0.68, 0.88]
        ang1 = math.radians(total_angle_deg) * (0.65 * s + 0.35 * (0.5 - 0.5 * math.cos(math.pi * s)) + 0.08 * math.sin(4.0 * math.pi * s))
        ang2 = math.radians(55.0) * math.sin(2.5 * math.pi * s)
        q = _quat_mul(_rotvec_to_quat_wxyz(ax2 * ang2), _quat_mul(_rotvec_to_quat_wxyz(ax1 * ang1), q_init))
        pos = np.array([
            0.52 + 0.045 * math.sin(2.0 * math.pi * s),
            0.055 * math.sin(3.0 * math.pi * s),
            0.035 * math.sin(2.0 * math.pi * s + 0.4),
        ], dtype=np.float32)
        p_sap = sapien.Pose(pos, q)
        actor.set_pose(p_sap)
        T_cv_obj = (T_cv_world @ p_sap.to_transformation_matrix()).astype(np.float32)

        # Sweeping metallic robot gripper crosses right in front of object during frames [115..148] (partial->full->exit)
        if occ_actor is not None:
            if 82 <= t <= 108:
                u_s = (t - 82) / 26.0
                occ_y = -0.22 + 0.44 * u_s
                occ_actor.set_pose(sapien.Pose([0.33, occ_y, 0.0]))
            else:
                occ_actor.set_pose(sapien.Pose([5.0, 0.0, 0.0]))

        scene.update_render()
        cam.take_picture()
        rgba = cam.get_picture("Color")[..., :3].astype(np.float32)
        pos_gl = cam.get_picture("Position")[..., :3].astype(np.float32)
        seg = cam.get_picture("Segmentation")[..., 1].astype(np.int32)
        depth_clean = np.where(-pos_gl[..., 2] > 0.05, -pos_gl[..., 2], 0.0).astype(np.float32)
        rgb_n, depth_n = _add_realistic_d405_noise(rgba, depth_clean, rng, noise_coeff=0.0035, flying_edge_prob=0.015)
        rgb_u8 = np.clip(rgb_n * 255.0, 0, 255).astype(np.uint8)
        mask = (seg == aid).astype(np.uint8)
        frames.append({"rgb": rgb_u8, "depth": depth_n, "mask": mask, "gt": T_cv_obj})

    return {"obj_name": obj_name, "mesh_path": mesh_path, "model_pts": model_pts, "bmin": bmin, "bmax": bmax, "K": K, "frames": frames}


def run_all_4_methods(seq, stride: int, engine, dino, xfeat, fp, use_masks: bool = False):
    """Run all 4 live methods at given frame stride (stride=1 -> 90Hz, stride=3 -> 30Hz)."""
    frames = seq["frames"][::stride]
    K = seq["K"]
    H, W = frames[0]["rgb"].shape[:2]
    rgb0, d0, m0, Tg0 = frames[0]["rgb"], frames[0]["depth"], frames[0]["mask"], frames[0]["gt"]
    gts = [f["gt"] for f in frames]
    out = {}

    # 1. BayesSurfel-6D v4.2 (Zero-CAD)
    trk = RealWorldBayesSurfelTracker(
        K, H=H, W=W, K_obj=1, filter_depth=True, use_masks_after_init=use_masks,
        w_sil=(0.025 if use_masks else 0.0), dino_stream=dino, cuda_engine=engine, xfeat_anchor=xfeat,
    )
    Tp0 = trk.initialize_object(0, rgb0, d0, m0)
    T_off = np.linalg.inv(Tp0) @ Tg0
    preds_bs, ms_bs = [Tp0 @ T_off], []
    for f in frames[1:]:
        poses, info = trk.step(f["rgb"], f["depth"], [f["mask"]] if use_masks else None)
        ms_bs.append(info["ms"])
        preds_bs.append(poses[0] @ T_off)
    a, s, r, tr = compute_add_adds_batch(preds_bs, gts, seq["model_pts"])
    out["bayessurfel_v42"] = {
        "add_auc": round(compute_bop_auc(a, 0.1), 2), "adds_auc": round(compute_bop_auc(s, 0.1), 2),
        "med_rot_deg": round(float(np.median(r)), 2), "med_trans_mm": round(float(np.median(tr)), 2),
        "fps_med": round(1000.0 / max(float(np.median(ms_bs)), 1e-3), 1),
        "fps_mean": round(1000.0 / max(float(np.mean(ms_bs)), 1e-3), 1),
        "poses": preds_bs,
    }

    # 2. Official FoundationPose (CAD-Known)
    fp_obj = fp.prepare_object(seq["mesh_path"])
    T_fp = Tg0.copy()
    preds_fp, ms_fp = [T_fp.copy()], []
    for f in frames[1:]:
        torch.cuda.synchronize(); ts = time.perf_counter()
        T_fp = fp.track_one(fp_obj, T_fp, f["rgb"], f["depth"], K, iteration=2)
        torch.cuda.synchronize(); ms_fp.append((time.perf_counter() - ts) * 1000.0)
        preds_fp.append(T_fp.copy())
    a, s, r, tr = compute_add_adds_batch(preds_fp, gts, seq["model_pts"])
    out["foundationpose_cad"] = {
        "add_auc": round(compute_bop_auc(a, 0.1), 2), "adds_auc": round(compute_bop_auc(s, 0.1), 2),
        "med_rot_deg": round(float(np.median(r)), 2), "med_trans_mm": round(float(np.median(tr)), 2),
        "fps_med": round(1000.0 / max(float(np.median(ms_fp)), 1e-3), 1),
        "fps_mean": round(1000.0 / max(float(np.mean(ms_fp)), 1e-3), 1),
        "poses": preds_fp,
    }

    # 3. BundleTrack-XFeat (Zero-CAD Keyframe Pose-Graph + ICP)
    bt = BundleTrackBaseline(K, H=H, W=W, K_obj=1, xfeat_anchor=xfeat)
    bt0 = bt.initialize_object(0, rgb0, d0, m0)
    T_off_bt = np.linalg.inv(bt0) @ Tg0
    preds_bt, ms_bt = [bt0 @ T_off_bt], []
    for f in frames[1:]:
        poses_bt, info_bt = bt.step(f["rgb"], f["depth"], [f["mask"]] if use_masks else None)
        ms_bt.append(info_bt["ms"])
        preds_bt.append(poses_bt[0] @ T_off_bt)
    a, s, r, tr = compute_add_adds_batch(preds_bt, gts, seq["model_pts"])
    out["bundletrack_xfeat"] = {
        "add_auc": round(compute_bop_auc(a, 0.1), 2), "adds_auc": round(compute_bop_auc(s, 0.1), 2),
        "med_rot_deg": round(float(np.median(r)), 2), "med_trans_mm": round(float(np.median(tr)), 2),
        "fps_med": round(1000.0 / max(float(np.median(ms_bt)), 1e-3), 1),
        "fps_mean": round(1000.0 / max(float(np.mean(ms_bt)), 1e-3), 1),
        "poses": preds_bt,
    }

    # 4. KinectFusion-ICP (Zero-CAD)
    icp = KinectFusionICPBaseline(K, H=H, W=W, K_obj=1)
    i0 = icp.initialize_object(0, rgb0, d0, m0)
    T_off_i = np.linalg.inv(i0) @ Tg0
    preds_icp, ms_icp = [i0 @ T_off_i], []
    for f in frames[1:]:
        poses_i, info_i = icp.step(f["rgb"], f["depth"], [f["mask"]] if use_masks else None)
        ms_icp.append(info_i["ms"])
        preds_icp.append(poses_i[0] @ T_off_i)
    a, s, r, tr = compute_add_adds_batch(preds_icp, gts, seq["model_pts"])
    out["kinectfusion_icp"] = {
        "add_auc": round(compute_bop_auc(a, 0.1), 2), "adds_auc": round(compute_bop_auc(s, 0.1), 2),
        "med_rot_deg": round(float(np.median(r)), 2), "med_trans_mm": round(float(np.median(tr)), 2),
        "fps_med": round(1000.0 / max(float(np.median(ms_icp)), 1e-3), 1),
        "fps_mean": round(1000.0 / max(float(np.mean(ms_icp)), 1e-3), 1),
        "poses": preds_icp,
    }
    return out


def draw_bbox3d_and_axes(img_bgr, T, K, bmin, bmax, color_bgr, thickness=2):
    R, t = T[:3, :3], T[:3, 3]
    corners = np.array([
        [bmin[0], bmin[1], bmin[2]], [bmax[0], bmin[1], bmin[2]],
        [bmax[0], bmax[1], bmin[2]], [bmin[0], bmax[1], bmin[2]],
        [bmin[0], bmin[1], bmax[2]], [bmax[0], bmin[1], bmax[2]],
        [bmax[0], bmax[1], bmax[2]], [bmin[0], bmax[1], bmax[2]],
    ], dtype=np.float32)
    pc = corners @ R.T + t[None]
    if np.any(pc[:, 2] < 0.05):
        return img_bgr
    uv = (pc @ K.T)
    uv = (uv[:, :2] / uv[:, 2:3]).astype(int)
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for i, j in edges:
        cv2.line(img_bgr, tuple(uv[i]), tuple(uv[j]), color_bgr, thickness, cv2.LINE_AA)
    # Draw RGB XYZ triad at center
    c3 = 0.5 * (bmin + bmax)
    pts_ax = np.vstack([c3, c3 + [0.06, 0, 0], c3 + [0, 0.06, 0], c3 + [0, 0, 0.06]]).astype(np.float32)
    pa = pts_ax @ R.T + t[None]
    if np.all(pa[:, 2] > 0.05):
        ua = (pa @ K.T); ua = (ua[:, :2] / ua[:, 2:3]).astype(int)
        cv2.line(img_bgr, tuple(ua[0]), tuple(ua[1]), (40, 40, 255), 2, cv2.LINE_AA)
        cv2.line(img_bgr, tuple(ua[0]), tuple(ua[2]), (40, 255, 40), 2, cv2.LINE_AA)
        cv2.line(img_bgr, tuple(ua[0]), tuple(ua[3]), (255, 110, 40), 2, cv2.LINE_AA)
    return img_bgr


def record_v10_video(seq, res_90, res_30_fp, out_mp4: str, qa_jpg: str):
    """Render 2x2 4-Method SOTA Showcase Video (KinectFusion-ICP | BundleTrack-XFeat | FoundationPose 30Hz | BayesSurfel-6D v4.2 90Hz)."""
    frames = seq["frames"]
    K, bmin, bmax = seq["K"], seq["bmin"], seq["bmax"]
    W, H = 640, 480
    pw, ph = 480, 360
    W_out, H_out = pw * 2, ph * 2 + 44

    tmp_raw = out_mp4 + ".raw.mp4"
    vw = cv2.VideoWriter(tmp_raw, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W_out, H_out))
    qa_samples = []

    panels = [
        ("KinectFusion-ICP (Zero-CAD, 90Hz)", res_90["kinectfusion_icp"], (100, 140, 255), 1),
        ("BundleTrack-XFeat (Zero-CAD, 90Hz)", res_90["bundletrack_xfeat"], (0, 210, 255), 1),
        ("FoundationPose (CAD-Known, 30Hz Cap)", res_30_fp["foundationpose_cad"], (60, 120, 255), 3),
        ("BayesSurfel-6D v4.2 (ZERO-CAD, 90Hz)", res_90["bayessurfel_v42"], (80, 255, 120), 1),
    ]

    for fi in range(len(frames)):
        canvas = np.full((H_out, W_out, 3), 18, dtype=np.uint8)
        rgb_bgr = cv2.cvtColor(frames[fi]["rgb"], cv2.COLOR_RGB2BGR)
        Tg = frames[fi]["gt"]
        occ_tag = " [ROBOT GRIPPER OCCLUSION!]" if 82 <= fi <= 108 else ""
        cv2.putText(
            canvas,
            f"FlipTrack-90Hz SAPIEN ({seq['obj_name']}) | Frame {fi:03d}/{len(frames)-1} | Zero-Mask After f0{occ_tag}",
            (16, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 244, 248), 2, cv2.LINE_AA,
        )
        for pi, (title, md, col, st) in enumerate(panels):
            im = rgb_bgr.copy()
            # Faint white GT wireframe reference
            draw_bbox3d_and_axes(im, Tg, K, bmin, bmax, (215, 215, 215), thickness=1)
            idx_p = min(fi // st, len(md["poses"]) - 1)
            Tp = md["poses"][idx_p]
            draw_bbox3d_and_axes(im, Tp, K, bmin, bmax, col, thickness=2)
            # Instantaneous rot/trans error
            tr = float(np.trace(Tp[:3, :3].T @ Tg[:3, :3]))
            r_deg = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
            t_mm = float(np.linalg.norm(Tp[:3, 3] - Tg[:3, 3]) * 1000.0)
            im = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (pw, 50), (14, 18, 26), -1)
            cv2.putText(im, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2, cv2.LINE_AA)
            cv2.putText(
                im,
                f"ADD={md['add_auc']:.1f}% ADD-S={md['adds_auc']:.1f}% | {md['fps_med']:.0f}FPS | err={r_deg:.1f}d/{t_mm:.1f}mm",
                (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 232, 240), 1, cv2.LINE_AA,
            )
            r0, c0 = (pi // 2) * ph + 44, (pi % 2) * pw
            canvas[r0 : r0 + ph, c0 : c0 + pw] = im
        vw.write(canvas)
        if fi in (12, 62, 95, 168):
            qa_samples.append(cv2.resize(canvas, (640, 500), interpolation=cv2.INTER_AREA))
    vw.release()
    subprocess.run(
        [os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg", "-y", "-i", tmp_raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", out_mp4],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    os.remove(tmp_raw)
    if len(qa_samples) == 4:
        sheet = np.vstack([np.hstack(qa_samples[:2]), np.hstack(qa_samples[2:])])
        cv2.imwrite(qa_jpg, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    engine = FusedBayesSurfelCUDA()
    dino = AsyncDINOv2Stream(device="cuda")
    xfeat = GPUXFeatAnchor.get()
    fp = FoundationPose5090(load_scorer=False)

    objs = ["006_mustard_bottle", "003_cracker_box", "010_potted_meat_can", "021_bleach_cleanser"]
    summary = {"90hz": {}, "30hz": {}}

    for oi, obj in enumerate(objs):
        print(f"\n================ FlipTrack-90Hz SAPIEN: {obj} ================", flush=True)
        seq = render_ycb_fliptrack_seq(obj, num_frames_90hz=180, total_angle_deg=520.0, with_gripper_sweep=True, seed=42 + oi)
        r90 = run_all_4_methods(seq, stride=1, engine=engine, dino=dino, xfeat=xfeat, fp=fp, use_masks=False)
        r30 = run_all_4_methods(seq, stride=3, engine=engine, dino=dino, xfeat=xfeat, fp=fp, use_masks=False)

        for tag, rd in [("90hz", r90), ("30hz", r30)]:
            summary[tag][obj] = {k: {mk: mv for mk, mv in v.items() if mk != "poses"} for k, v in rd.items()}
            print(f"  [{tag.upper()}]", " | ".join(
                f"{k}: ADD={v['add_auc']:.1f}% ADD-S={v['adds_auc']:.1f}% ({v['fps_med']:.0f}FPS)"
                for k, v in summary[tag][obj].items()
            ), flush=True)

        if obj == "006_mustard_bottle":
            os.makedirs(os.path.join(_REPO_ROOT, "results/videos"), exist_ok=True)
            record_v10_video(
                seq, r90, r30,
                os.path.join(_REPO_ROOT, "results/videos/V10_SIM_FlipTrack90Hz_4Method_SOTA.mp4"),
                os.path.join(_REPO_ROOT, "results/v10_fliptrack_qa.jpg"),
            )
            print("  Recorded V10_SIM_FlipTrack90Hz_4Method_SOTA.mp4 + QA sheet!", flush=True)

    # Aggregate means across all 4 objects
    for tag in ("90hz", "30hz"):
        agg = {}
        for m in ("kinectfusion_icp", "bundletrack_xfeat", "foundationpose_cad", "bayessurfel_v42"):
            agg[m] = {
                "mean_add_auc": round(float(np.mean([summary[tag][o][m]["add_auc"] for o in objs])), 2),
                "mean_adds_auc": round(float(np.mean([summary[tag][o][m]["adds_auc"] for o in objs])), 2),
                "mean_fps_med": round(float(np.mean([summary[tag][o][m]["fps_med"] for o in objs])), 1),
            }
        summary[f"{tag}_mean"] = agg
        print(f"\n=== FlipTrack {tag.upper()} 4-OBJECT MEAN ===", flush=True)
        for m, v in agg.items():
            print(f"  {m:20s}: ADD={v['mean_add_auc']:5.2f}% | ADD-S={v['mean_adds_auc']:5.2f}% | {v['mean_fps_med']:5.1f} FPS", flush=True)

    with open(os.path.join(_REPO_ROOT, "results/fliptrack_90hz_sota.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved -> <repo_root>/results/fliptrack_90hz_sota.json", flush=True)


if __name__ == "__main__":
    main()
