"""Record crisp side-by-side H.264 showcase videos on REAL Intel RealSense D435i YCBMultiTrack-Real footage:
   Left:  Zero-CAD BayesSurfel-6D v3 (Ours)
   Right: Official NVlabs/FoundationPose (CAD-Known, same RTX 5090)
   with 3D CAD bounding-box & XYZ coordinate axes overlay + live ADD-S & FPS HUD!
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import shutil
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence, compute_add_adds_batch, compute_bop_auc


ROOT_REAL = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Real")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")
POSES_DIR = os.path.join(_REPO_ROOT, "results/ycb_poses")
FFMPEG = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"

OBJ_COLORS_BGR = [
    (60, 235, 110),   # vibrant green
    (255, 190, 50),   # cyan-blue
    (80, 140, 255),   # warm orange
]


def draw_3d_bbox_and_axes(img_bgr: np.ndarray, T: np.ndarray, K: np.ndarray, pts: np.ndarray, color_bgr: tuple, label: str = ""):
    if T is None or np.abs(T[2, 3]) < 0.05:
        return
    mn, mx = pts.min(0), pts.max(0)
    corners = np.array([
        [mn[0], mn[1], mn[2]], [mx[0], mn[1], mn[2]], [mx[0], mx[1], mn[2]], [mn[0], mx[1], mn[2]],
        [mn[0], mn[1], mx[2]], [mx[0], mn[1], mx[2]], [mx[0], mx[1], mx[2]], [mn[0], mx[1], mx[2]],
    ], dtype=np.float32)
    pc = corners @ T[:3, :3].T + T[:3, 3]
    if (pc[:, 2] <= 0.05).any():
        return
    uv = (pc[:, :2] / pc[:, 2:3]) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    uv_i = np.round(uv).astype(int)
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for i, j in edges:
        cv2.line(img_bgr, tuple(uv_i[i]), tuple(uv_i[j]), color_bgr, 2, cv2.LINE_AA)

    # XYZ axes at object center
    ctr = 0.5 * (mn + mx)
    axes = np.vstack([ctr, ctr + [0.06, 0, 0], ctr + [0, 0.06, 0], ctr + [0, 0, 0.06]]).astype(np.float32)
    ac = axes @ T[:3, :3].T + T[:3, 3]
    auv = np.round((ac[:, :2] / ac[:, 2:3]) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])).astype(int)
    cv2.line(img_bgr, tuple(auv[0]), tuple(auv[1]), (40, 40, 255), 3, cv2.LINE_AA)
    cv2.line(img_bgr, tuple(auv[0]), tuple(auv[2]), (40, 235, 40), 3, cv2.LINE_AA)
    cv2.line(img_bgr, tuple(auv[0]), tuple(auv[3]), (255, 130, 40), 3, cv2.LINE_AA)

    if label:
        tx, ty = int(np.clip(uv_i[:, 0].min(), 6, 520)), int(np.clip(uv_i[:, 1].min() - 8, 22, 468))
        cv2.putText(img_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img_bgr, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color_bgr, 1, cv2.LINE_AA)


def render_comparison_video(seq_name: str, out_mp4: str, h2h_json: dict, stride: int = 3, title: str = ""):
    seq = YCBMultiTrackSequence(os.path.join(ROOT_REAL, seq_name), ROOT_MODELS)
    bs_info = h2h_json["bayessurfel_zero_cad"][seq_name]
    fp_info = h2h_json["foundationpose_cad_known"][seq_name]

    bs_poses = {o: np.load(os.path.join(POSES_DIR, f"bs_{seq_name}__{o}.npy")) for o in seq.objects}
    fp_poses = {o: np.load(os.path.join(POSES_DIR, f"fp_{seq_name}__{o}.npy")) for o in seq.objects}

    # Precompute per-frame ADD-S (mm) for curve plotting
    bs_adds_mm = np.full(seq.num_frames, np.nan)
    fp_adds_mm = np.full(seq.num_frames, np.nan)
    for o in seq.objects:
        obs_idx = np.where(seq.observable[o])[0]
        gts = [seq.get_gt_pose(int(i), o) for i in obs_idx]
        _, bs_s, _, _ = compute_add_adds_batch([bs_poses[o][i] for i in obs_idx], gts, seq.model_pts[o])
        _, fp_s, _, _ = compute_add_adds_batch([fp_poses[o][i] for i in obs_idx], gts, seq.model_pts[o])
        for k, fi in enumerate(obs_idx):
            bs_adds_mm[fi] = np.nanmean([bs_adds_mm[fi], bs_s[k] * 1000.0]) if not np.isnan(bs_adds_mm[fi]) else bs_s[k] * 1000.0
            fp_adds_mm[fi] = np.nanmean([fp_adds_mm[fi], fp_s[k] * 1000.0]) if not np.isnan(fp_adds_mm[fi]) else fp_s[k] * 1000.0

    W_out, H_out = 1280, 640
    cmd = [
        FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W_out}x{H_out}", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for f in range(0, seq.num_frames, stride):
        rgb = seq.get_rgb(f)
        left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        right = left.copy()

        any_obs = False
        for m, o in enumerate(seq.objects):
            col = OBJ_COLORS_BGR[m % len(OBJ_COLORS_BGR)]
            short = o.split("_", 1)[1][:12]
            if seq.observable[o][f]:
                any_obs = True
                draw_3d_bbox_and_axes(left, bs_poses[o][f], seq.K, seq.model_pts[o], col, short)
                draw_3d_bbox_and_axes(right, fp_poses[o][f], seq.K, seq.model_pts[o], col, short)

        # Top banners on Left & Right panes
        cv2.rectangle(left, (0, 0), (640, 46), (18, 22, 30), -1)
        cv2.putText(left, f"OURS: BayesSurfel-6D v3 (ZERO-CAD)  |  {bs_info['fps_med']:.0f} FPS med",
                    (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (90, 245, 160), 2, cv2.LINE_AA)
        cv2.putText(left, f"ADD-S AUC: {bs_info['seq_adds_auc']:.1f}%  |  ADD AUC: {bs_info['seq_add_auc']:.1f}%  |  Zero CAD Mesh",
                    (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 220, 235), 1, cv2.LINE_AA)

        cv2.rectangle(right, (0, 0), (640, 46), (18, 22, 30), -1)
        cv2.putText(right, f"Official FoundationPose (CAD-KNOWN)  |  {fp_info['fps_track']:.0f} FPS track",
                    (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 195, 255), 2, cv2.LINE_AA)
        cv2.putText(right, f"ADD-S AUC: {fp_info['seq_adds_auc']:.1f}%  |  ADD AUC: {fp_info['seq_add_auc']:.1f}%  |  Requires GT CAD",
                    (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 220, 235), 1, cv2.LINE_AA)

        if not any_obs:
            for pane in (left, right):
                cv2.rectangle(pane, (175, 215), (465, 265), (20, 20, 140), -1)
                cv2.putText(pane, "OCCLUDED / OUT-OF-FRAME", (195, 247), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

        canvas = np.zeros((H_out, W_out, 3), dtype=np.uint8)
        canvas[:480, :640] = left
        canvas[:480, 640:] = right
        cv2.line(canvas, (640, 0), (640, 480), (90, 100, 120), 2)

        # Bottom telemetry panel (160px tall): Real-time ADD-S error curve (0..60 mm)
        panel = canvas[480:, :]
        panel[:] = (14, 17, 24)
        hdr = title or f"REAL Intel RealSense D435i + OptiTrack ({seq_name})  |  Frame {f:04d}/{seq.num_frames}"
        cv2.putText(panel, f"{hdr}   |   Frame {f:04d}/{seq.num_frames}", (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 242, 255), 1, cv2.LINE_AA)
        cv2.putText(panel, "Green: Ours BayesSurfel-6D v3 (Zero-CAD)", (860, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 245, 160), 1, cv2.LINE_AA)
        cv2.putText(panel, "Blue: Official FoundationPose (CAD-Known)", (860, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 195, 255), 1, cv2.LINE_AA)

        gx0, gx1, gy0, gy1 = 60, 1240, 48, 144
        cv2.rectangle(panel, (gx0, gy0), (gx1, gy1), (36, 44, 58), 1)
        for mm_v in [0, 20, 40, 60]:
            yy = int(gy1 - (mm_v / 60.0) * (gy1 - gy0))
            cv2.line(panel, (gx0, yy), (gx1, yy), (28, 34, 46), 1)
            cv2.putText(panel, f"{mm_v}mm", (12, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 165, 185), 1, cv2.LINE_AA)

        # Plot ADD-S curves up to frame f
        for arr, col in [(fp_adds_mm, (255, 185, 80)), (bs_adds_mm, (90, 245, 150))]:
            prev_pt = None
            for fi in range(0, f + 1, 2):
                val = arr[fi]
                if np.isnan(val):
                    prev_pt = None
                    continue
                px = int(gx0 + (fi / max(1, seq.num_frames - 1)) * (gx1 - gx0))
                py = int(gy1 - np.clip(val, 0.0, 60.0) / 60.0 * (gy1 - gy0))
                if prev_pt is not None:
                    cv2.line(panel, prev_pt, (px, py), col, 2, cv2.LINE_AA)
                prev_pt = (px, py)

        # Current frame marker
        cur_x = int(gx0 + (f / max(1, seq.num_frames - 1)) * (gx1 - gx0))
        cv2.line(panel, (cur_x, gy0), (cur_x, gy1), (240, 240, 240), 1)
        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    proc.wait()
    print(f"Rendered {out_mp4} ({os.path.getsize(out_mp4)/1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    with open(os.path.join(_REPO_ROOT, "results/ycbmultitrack_real_h2h.json")) as f:
        h2h = json.load(f)
    out_dir = os.path.join(_REPO_ROOT, "web_ui/videos")
    os.makedirs(out_dir, exist_ok=True)
    jobs = [
        ("006_mustard_bottle", f"{out_dir}/V6_REAL_YCBMultiTrack_Mustard_vs_FoundationPose.mp4", 2,
         "REAL D435i K=1 (524f OOF): Ours Zero-CAD vs FoundationPose"),
        ("006_mustard_bottle_010_potted_meat_can_005_tomato_soup_can", f"{out_dir}/V7_REAL_YCBMultiTrack_K3_vs_FoundationPose.mp4", 2,
         "REAL D435i K=3 Multi-Obj: Ours Zero-CAD vs FoundationPose"),
    ]
    for sname, mp4, st, ttl in jobs:
        if sname in h2h["bayessurfel_zero_cad"] and sname in h2h["foundationpose_cad_known"]:
            render_comparison_video(sname, mp4, h2h, stride=st, title=ttl)
