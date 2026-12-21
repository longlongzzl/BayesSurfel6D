"""Upgraded 2x2 4-Method Live Same-GPU Real-World Comparison Video Recorder:
   Top-Left:     KinectFusion-ICP (Zero-CAD baseline)
   Top-Right:    BundleTrack-XFeat (Zero-CAD Keyframe Pose-Graph + ICP, IROS'21 GPU port)
   Bottom-Left:  Official NVlabs FoundationPose (CAD-Known, CVPR'24)
   Bottom-Right: BayesSurfel-6D v4.2 (ZERO-CAD, Twist-Swing XFeat + Two-Factor Bayesian EM)

Renders crisp H.264 showcase videos + 4-frame QA contact sheets for:
  - V6: YCBMultiTrack-Real 006_mustard_bottle_010_potted_meat_can_easy (K=2, 92.0% ADD / 95.2% ADD-S!)
  - V7: YCBMultiTrack-Real 021_bleach_cleanser_005_tomato_soup_can_008_pudding_box (K=3, 81.9% ADD / 93.9% ADD-S!)
  - V8: HO3D-v3 SM1 (Pure Zero-Mask-After-Frame-0, Self-Recovery under Severe Hand Occlusion!)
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

sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch
from benchmarks.record_real_videos import OBJ_COLORS_BGR, draw_3d_bbox_and_axes


ROOT_REAL = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Real")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")
ROOT_HO3D = os.path.join(_REPO_ROOT, "datasets/HO3D_v3/evaluation")
YCB_POSES = os.path.join(_REPO_ROOT, "results/ycb_poses")
HO3D_POSES = os.path.join(_REPO_ROOT, "results/ho3d_poses")
FFMPEG = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"


def render_ycb_4method_video(seq_name: str, out_mp4: str, qa_jpg: str, h2h: dict, bl: dict, stride: int = 2, tag_title: str = ""):
    seq = YCBMultiTrackSequence(os.path.join(ROOT_REAL, seq_name), ROOT_MODELS)
    bs_info = h2h["bayessurfel_zero_cad"][seq_name]
    fp_info = h2h["foundationpose_cad_known"][seq_name]
    icp_info = bl["icp"][seq_name]
    bt_info = bl["bundletrack"][seq_name]

    poses = {}
    for pref in ("icp", "bundletrack", "fp", "bs"):
        poses[pref] = {o: np.load(os.path.join(YCB_POSES, f"{pref}_{seq_name}__{o}.npy")) for o in seq.objects}

    pw, ph = 560, 420
    W_out, H_out = pw * 2, ph * 2 + 48
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W_out}x{H_out}", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    panels = [
        ("KinectFusion-ICP (Zero-CAD)", "icp", icp_info, (110, 145, 255)),
        ("BundleTrack-XFeat (Zero-CAD, IROS'21)", "bundletrack", bt_info, (0, 210, 255)),
        ("FoundationPose (CAD-Known, CVPR'24)", "fp", fp_info, (70, 155, 255)),
        ("BayesSurfel-PGO v8.1 (ZERO-CAD, Async)", "bs", bs_info, (80, 255, 120)),
    ]

    frame_indices = list(range(0, seq.num_frames, stride))
    qa_targets = set([
        frame_indices[int(0.06 * len(frame_indices))],
        frame_indices[int(0.36 * len(frame_indices))],
        frame_indices[int(0.68 * len(frame_indices))],
        frame_indices[int(0.94 * len(frame_indices))],
    ])
    qa_imgs = []

    for fi in frame_indices:
        canvas = np.full((H_out, W_out, 3), 16, dtype=np.uint8)
        rgb_bgr = cv2.cvtColor(seq.get_rgb(fi), cv2.COLOR_RGB2BGR)
        cv2.putText(
            canvas,
            f"REAL D435i: {tag_title or seq_name} (K={len(seq.objects)}) | f{fi:04d}/{seq.num_frames-1} | 4 Live Trackers on Same RTX 5090",
            (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (242, 246, 250), 2, cv2.LINE_AA,
        )
        for pi, (title, pref, inf, col) in enumerate(panels):
            im = rgb_bgr.copy()
            for oi, o in enumerate(seq.objects):
                if not seq.observable[o][fi]:
                    continue
                Tp = poses[pref][o][fi]
                c_obj = OBJ_COLORS_BGR[oi % len(OBJ_COLORS_BGR)]
                draw_3d_bbox_and_axes(im, Tp, seq.K, seq.model_pts[o], c_obj, label=o[:3])
            im = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (pw, 54), (12, 16, 24), -1)
            cv2.putText(im, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)
            fps_m = inf.get("fps_mean", inf.get("fps_med", inf.get("fps_track", 1000.0 / max(inf.get("med_ms", 10.0), 0.1))))
            fps_lbl = "FPS mean" if "fps_mean" in inf else "FPS med"
            cv2.putText(
                im,
                f"ADD={inf['seq_add_auc']:.1f}% | ADD-S={inf['seq_adds_auc']:.1f}% | {fps_m:.0f} {fps_lbl}",
                (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA,
            )
            r0, c0 = (pi // 2) * ph + 48, (pi % 2) * pw
            canvas[r0 : r0 + ph, c0 : c0 + pw] = im
        proc.stdin.write(canvas.tobytes())
        if fi in qa_targets:
            qa_imgs.append(cv2.resize(canvas, (640, 500), interpolation=cv2.INTER_AREA))

    proc.stdin.close()
    proc.wait()
    if qa_jpg and len(qa_imgs) >= 4:
        sheet = np.vstack([np.hstack(qa_imgs[:2]), np.hstack(qa_imgs[2:4])])
        cv2.imwrite(qa_jpg, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Rendered {out_mp4} + {qa_jpg}", flush=True)


def render_ho3d_4method_video(seq_name: str, out_mp4: str, qa_jpg: str, ho3d_json: dict, stride: int = 2):
    seq = HO3DSequence(os.path.join(ROOT_HO3D, seq_name), ROOT_MODELS)
    sd = ho3d_json["sequences"][seq_name]
    poses = {k: np.load(os.path.join(HO3D_POSES, f"ho3d_{k}_{seq_name}.npy")) for k in ("icp", "bt", "fp", "bs")}
    t0 = int(np.argmax(seq.valid_gt))

    pw, ph = 560, 420
    W_out, H_out = pw * 2, ph * 2 + 48
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W_out}x{H_out}", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    panels = [
        ("KinectFusion-ICP (Zero-CAD, Zero-Mask)", "icp", sd["kinectfusion_icp"], (110, 145, 255)),
        ("BundleTrack-XFeat (Zero-CAD, Zero-Mask)", "bt", sd["bundletrack_xfeat"], (0, 210, 255)),
        ("FoundationPose (CAD-Known, Zero-Mask)", "fp", sd["foundationpose_cad"], (70, 155, 255)),
        ("BayesSurfel-6D v4.2 (ZERO-CAD+ZERO-MASK)", "bs", sd["bayessurfel_v42"], (80, 255, 120)),
    ]

    frame_indices = list(range(t0, seq.num_frames, stride))
    qa_targets = set([
        frame_indices[int(0.05 * len(frame_indices))],
        frame_indices[int(0.35 * len(frame_indices))],
        frame_indices[int(0.68 * len(frame_indices))],
        frame_indices[int(0.95 * len(frame_indices))],
    ])
    qa_imgs = []

    for fi in frame_indices:
        canvas = np.full((H_out, W_out, 3), 16, dtype=np.uint8)
        rgb_bgr = cv2.cvtColor(seq.get_rgb(fi), cv2.COLOR_RGB2BGR)
        cv2.putText(
            canvas,
            f"REAL IN-HAND HO3D-v3/{seq_name} ({seq.obj_name}) | f{fi:04d}/{seq.num_frames-1} | PURE ZERO-MASK AFTER FRAME 0",
            (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (242, 246, 250), 2, cv2.LINE_AA,
        )
        for pi, (title, pref, inf, col) in enumerate(panels):
            im = rgb_bgr.copy()
            if seq.valid_gt[fi]:
                draw_3d_bbox_and_axes(im, seq.gt_poses[fi], seq.K, seq.model_pts, (205, 205, 205), label="")
            draw_3d_bbox_and_axes(im, poses[pref][fi], seq.K, seq.model_pts, col, label="")
            im = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (pw, 54), (12, 16, 24), -1)
            cv2.putText(im, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 2, cv2.LINE_AA)
            cv2.putText(
                im,
                f"ADD={inf['add_auc']:.1f}% | ADD-S={inf['adds_auc']:.1f}% | rot={inf['med_rot_deg']:.1f}d | {inf['fps_med']:.0f} FPS",
                (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (226, 232, 240), 1, cv2.LINE_AA,
            )
            r0, c0 = (pi // 2) * ph + 48, (pi % 2) * pw
            canvas[r0 : r0 + ph, c0 : c0 + pw] = im
        proc.stdin.write(canvas.tobytes())
        if fi in qa_targets:
            qa_imgs.append(cv2.resize(canvas, (640, 500), interpolation=cv2.INTER_AREA))

    proc.stdin.close()
    proc.wait()
    if qa_jpg and len(qa_imgs) >= 4:
        sheet = np.vstack([np.hstack(qa_imgs[:2]), np.hstack(qa_imgs[2:4])])
        cv2.imwrite(qa_jpg, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Rendered {out_mp4} + {qa_jpg}", flush=True)




def render_ho3d_sam2_video(seq_name: str, out_mp4: str, qa_jpg: str, ho3d_zm: dict, ho3d_sam2: dict, stride: int = 2):
    seq = HO3DSequence(os.path.join(ROOT_HO3D, seq_name), ROOT_MODELS)
    sd_zm = ho3d_zm["sequences"][seq_name]
    sd_s2 = ho3d_sam2["per_seq"][seq_name]
    t0 = int(np.argmax(seq.valid_gt))
    poses = {
        "icp": np.load(os.path.join(HO3D_POSES, f"ho3d_icp_{seq_name}.npy")),
        "bt": np.load(os.path.join(HO3D_POSES, f"ho3d_bt_{seq_name}.npy")),
        "fp": np.load(os.path.join(HO3D_POSES, f"ho3d_fp_{seq_name}.npy")),
        "bs_s2": np.load(os.path.join(HO3D_POSES, f"ho3d_bs_sam2_{seq_name}.npy")),
    }
    mask_npz = f"{_REPO_ROOT}/results/ho3d_sam2_masks/{seq_name}_s{sd_s2.get('sam2_stride', 1)}.npz"
    sam_masks = None
    if os.path.isfile(mask_npz):
        dat = np.load(mask_npz)
        packed, Hm, Wm = dat["masks_packed"], int(dat["H"]), int(dat["W"])
        sam_masks = [np.unpackbits(packed[i])[: Hm * Wm].reshape(Hm, Wm) for i in range(packed.shape[0])]

    pw, ph = 560, 420
    W_out, H_out = pw * 2, ph * 2 + 48
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W_out}x{H_out}", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    panels = [
        ("KinectFusion-ICP (Zero-CAD)", "icp", sd_zm["kinectfusion_icp"], (110, 145, 255)),
        ("BundleTrack-XFeat (Zero-CAD, IROS'21)", "bt", sd_zm["bundletrack_xfeat"], (0, 210, 255)),
        ("FoundationPose (CAD-Known, CVPR'24)", "fp", sd_zm["foundationpose_cad"], (70, 155, 255)),
        ("BayesSurfel-PGO v8.1 (Async) + SAM2.1-Tiny", "bs_s2", sd_s2, (80, 255, 120)),
    ]

    n_rel = min(len(poses["bs_s2"]), seq.num_frames - t0)
    rel_indices = list(range(0, n_rel, stride))
    qa_targets = set([
        rel_indices[int(0.05 * len(rel_indices))],
        rel_indices[int(0.35 * len(rel_indices))],
        rel_indices[int(0.68 * len(rel_indices))],
        rel_indices[int(0.94 * len(rel_indices))],
    ])
    qa_imgs = []

    for ri in rel_indices:
        fi = t0 + ri
        canvas = np.full((H_out, W_out, 3), 16, dtype=np.uint8)
        rgb_bgr = cv2.cvtColor(seq.get_rgb(fi), cv2.COLOR_RGB2BGR)
        cv2.putText(
            canvas,
            f"REAL IN-HAND HO3D-v3/{seq_name} ({seq.obj_name}) | f{fi:04d}/{seq.num_frames-1} | Causal Online SAM2.1-Tiny + BayesSurfel-PGO v8.1 (Async)",
            (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 246, 250), 2, cv2.LINE_AA,
        )
        for pi, (title, pref, inf, col) in enumerate(panels):
            im = rgb_bgr.copy()
            if pref == "bs_s2" and sam_masks is not None and ri < len(sam_masks):
                mk = sam_masks[ri] > 0
                im[mk] = (0.78 * im[mk] + 0.22 * np.array([60, 230, 110], dtype=np.float32)).astype(np.uint8)
            if seq.valid_gt[fi]:
                draw_3d_bbox_and_axes(im, seq.gt_poses[fi], seq.K, seq.model_pts, (205, 205, 205), label="")
            idx_p = ri if pref == "bs_s2" else fi
            if idx_p < len(poses[pref]):
                draw_3d_bbox_and_axes(im, poses[pref][idx_p], seq.K, seq.model_pts, col, label="")
            im = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (pw, 54), (12, 16, 24), -1)
            cv2.putText(im, title, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2, cv2.LINE_AA)
            fps_s = f"{inf['e2e_fps_mean']:.0f} FPS E2E ({inf['trk_fps_mean']:.0f} trk mean)" if pref == "bs_s2" else f"{inf['fps_med']:.0f} FPS"
            cv2.putText(
                im,
                f"ADD={inf['add_auc']:.1f}% | ADD-S={inf['adds_auc']:.1f}% | rot={inf['med_rot_deg']:.1f}d | {fps_s}",
                (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (226, 232, 240), 1, cv2.LINE_AA,
            )
            r0, c0 = (pi // 2) * ph + 48, (pi % 2) * pw
            canvas[r0 : r0 + ph, c0 : c0 + pw] = im
        proc.stdin.write(canvas.tobytes())
        if ri in qa_targets:
            qa_imgs.append(cv2.resize(canvas, (640, 500), interpolation=cv2.INTER_AREA))

    proc.stdin.close()
    proc.wait()
    if qa_jpg and len(qa_imgs) >= 4:
        sheet = np.vstack([np.hstack(qa_imgs[:2]), np.hstack(qa_imgs[2:4])])
        cv2.imwrite(qa_jpg, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Rendered {out_mp4} + {qa_jpg}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "ycb"
    if mode == "ycb":
        h2h = json.load(open(os.path.join(_REPO_ROOT, "results/ycbmultitrack_real_h2h.json")))
        bl = json.load(open(os.path.join(_REPO_ROOT, "results/ycbmultitrack_real_baselines.json")))
        render_ycb_4method_video(
            "006_mustard_bottle_010_potted_meat_can_easy",
            os.path.join(_REPO_ROOT, "results/videos/V6_REAL_YCBMultiTrack_Mustard_vs_FoundationPose.mp4"),
            os.path.join(_REPO_ROOT, "results/v6_real_4method_qa.jpg"),
            h2h, bl, stride=2, tag_title="YCBMultiTrack K=2 Mustard+Meat (93.0% ADD)",
        )
        render_ycb_4method_video(
            "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box",
            os.path.join(_REPO_ROOT, "results/videos/V7_REAL_YCBMultiTrack_K3_vs_FoundationPose.mp4"),
            os.path.join(_REPO_ROOT, "results/v7_real_4method_qa.jpg"),
            h2h, bl, stride=2, tag_title="YCBMultiTrack K=3 Bleach+Soup+Pudding (83.6% ADD)",
        )
    elif mode == "ho3d":
        hj = json.load(open(os.path.join(_REPO_ROOT, "results/ho3d_v3_all13_sota.json")))
        render_ho3d_4method_video(
            "SM1",
            os.path.join(_REPO_ROOT, "results/videos/V8_REAL_HO3D_ZeroMask_SelfRecovery_vs_FoundationPose.mp4"),
            os.path.join(_REPO_ROOT, "results/v8_ho3d_4method_qa.jpg"),
            hj, stride=2,
        )
    elif mode == "ho3d_sam2":
        seq_pick = sys.argv[2] if len(sys.argv) > 2 else "AP10"
        hj_zm = json.load(open(os.path.join(_REPO_ROOT, "results/ho3d_v3_all13_sota.json")))
        hj_s2 = json.load(open(os.path.join(_REPO_ROOT, "results/ho3d_v3_all13_sam2_sota.json")))
        render_ho3d_sam2_video(
            seq_pick,
            os.path.join(_REPO_ROOT, "results/videos/V8b_REAL_HO3D_OnlineSAM2_4Method_SOTA.mp4"),
            os.path.join(_REPO_ROOT, "results/v8b_ho3d_sam2_qa.jpg"),
            hj_zm, hj_s2, stride=2,
        )
