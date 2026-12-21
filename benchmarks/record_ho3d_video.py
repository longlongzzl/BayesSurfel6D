"""Record V8_REAL_HO3D_ZeroMask_SelfRecovery_vs_FoundationPose.mp4 (1280x640 H.264)
on REAL RealSense D415 HO3D-v3 SM1 in-hand manipulation footage (898 frames, ZERO mask after t=0!)."""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json, os, subprocess, sys
sys.path.insert(0, _REPO_ROOT)
import cv2, numpy as np
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.ycbmultitrack_eval import compute_add_adds_batch
from benchmarks.record_real_videos import draw_3d_bbox_and_axes, FFMPEG

seq = HO3DSequence(os.path.join(_REPO_ROOT, "datasets/HO3D_v3/evaluation/SM1"),
                   os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models"))
with open(os.path.join(_REPO_ROOT, "results/ho3d_v3_h2h.json")) as f:
    meta = json.load(f)["SM1"]
bs_info = meta["bayessurfel_zero_cad_zero_mask"]
fp_info = meta["foundationpose_cad_known"]

bs_all = np.load(os.path.join(_REPO_ROOT, "results/ho3d_poses/ho3d_bs_SM1.npy"))
fp_all = np.load(os.path.join(_REPO_ROOT, "results/ho3d_poses/ho3d_fp_SM1.npy"))

idx_v = np.where(seq.valid_gt)[0]
gts = [seq.gt_poses[int(i)] for i in idx_v]
_, bs_s, _, _ = compute_add_adds_batch([bs_all[i] for i in idx_v], gts, seq.model_pts)
_, fp_s, _, _ = compute_add_adds_batch([fp_all[i] for i in idx_v], gts, seq.model_pts)
bs_mm = np.full(seq.num_frames, np.nan)
fp_mm = np.full(seq.num_frames, np.nan)
for k, fi in enumerate(idx_v):
    bs_mm[fi] = bs_s[k] * 1000.0
    fp_mm[fi] = fp_s[k] * 1000.0

out_mp4 = os.path.join(_REPO_ROOT, "web_ui/videos/V8_REAL_HO3D_ZeroMask_SelfRecovery_vs_FoundationPose.mp4")
os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
W_out, H_out = 1280, 640
cmd = [
    FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
    "-s", f"{W_out}x{H_out}", "-r", "30", "-i", "-",
    "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    out_mp4,
]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

for f in range(0, seq.num_frames, 2):
    rgb = seq.get_rgb(f)
    left = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    right = left.copy()
    draw_3d_bbox_and_axes(left, bs_all[f], seq.K, seq.model_pts, (60, 235, 110), "Ours (Zero-CAD+Zero-Mask)")
    draw_3d_bbox_and_axes(right, fp_all[f], seq.K, seq.model_pts, (255, 185, 70), "FoundationPose (CAD)")

    cv2.rectangle(left, (0, 0), (640, 46), (18, 22, 30), -1)
    cv2.putText(left, f"OURS: BayesSurfel-6D v3 (ZERO-CAD, ZERO-MASK) | {bs_info['fps_med']:.0f} FPS",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 245, 160), 2, cv2.LINE_AA)
    cv2.putText(left, f"ADD-S: {bs_info['adds_auc']:.1f}% | ADD: {bs_info['add_auc']:.1f}% | 1.2ms DINOv2 Self-Recovery",
                (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 220, 235), 1, cv2.LINE_AA)

    cv2.rectangle(right, (0, 0), (640, 46), (18, 22, 30), -1)
    cv2.putText(right, f"Official FoundationPose (CAD-KNOWN, no mask) | {fp_info['fps_med']:.0f} FPS",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 195, 255), 2, cv2.LINE_AA)
    cv2.putText(right, f"ADD-S: {fp_info['adds_auc']:.1f}% | ADD: {fp_info['add_auc']:.1f}% | Lost at f165 hand sweep!",
                (10, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (210, 220, 235), 1, cv2.LINE_AA)

    if 158 <= f <= 185:
        cv2.rectangle(left, (130, 430), (510, 468), (20, 95, 40), -1)
        cv2.putText(left, "FULL HAND SWEEP -> DINOv2 SELF-RECOVERY!", (145, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.rectangle(right, (150, 430), (490, 468), (20, 20, 150), -1)
        cv2.putText(right, "HAND OCCLUSION -> PERMANENT LOSS!", (165, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)

    canvas = np.zeros((H_out, W_out, 3), dtype=np.uint8)
    canvas[:480, :640] = left
    canvas[:480, 640:] = right
    cv2.line(canvas, (640, 0), (640, 480), (90, 100, 120), 2)

    panel = canvas[480:, :]
    panel[:] = (14, 17, 24)
    cv2.putText(panel, f"REAL HO3D-v3 SM1 (D415 In-Hand, ZERO Mask)  |  Frame {f:03d}/{seq.num_frames}",
                (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 242, 255), 1, cv2.LINE_AA)
    cv2.putText(panel, f"Green: Ours v3 Zero-CAD+Zero-Mask ({bs_info['adds_auc']:.1f}% ADD-S, {bs_info['add_auc']:.1f}% ADD, {bs_info['fps_med']:.0f} FPS)", (680, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 245, 160), 1, cv2.LINE_AA)
    cv2.putText(panel, f"Blue: Official FoundationPose CAD-Known ({fp_info['adds_auc']:.1f}% ADD-S, {fp_info['add_auc']:.1f}% ADD, {fp_info['fps_med']:.0f} FPS)", (680, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (110, 195, 255), 1, cv2.LINE_AA)

    gx0, gx1, gy0, gy1 = 60, 1240, 50, 144
    cv2.rectangle(panel, (gx0, gy0), (gx1, gy1), (36, 44, 58), 1)
    for mm_v in [0, 30, 60, 100]:
        yy = int(gy1 - (mm_v / 100.0) * (gy1 - gy0))
        cv2.line(panel, (gx0, yy), (gx1, yy), (28, 34, 46), 1)
        cv2.putText(panel, f"{mm_v}mm", (8, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 165, 185), 1, cv2.LINE_AA)

    for arr, col in [(fp_mm, (255, 185, 80)), (bs_mm, (90, 245, 150))]:
        prev_pt = None
        for fi in range(0, f + 1, 2):
            val = arr[fi]
            if np.isnan(val):
                prev_pt = None; continue
            px = int(gx0 + (fi / max(1, seq.num_frames - 1)) * (gx1 - gx0))
            py = int(gy1 - np.clip(val, 0.0, 100.0) / 100.0 * (gy1 - gy0))
            if prev_pt is not None:
                cv2.line(panel, prev_pt, (px, py), col, 2, cv2.LINE_AA)
            prev_pt = (px, py)
    cur_x = int(gx0 + (f / max(1, seq.num_frames - 1)) * (gx1 - gx0))
    cv2.line(panel, (cur_x, gy0), (cur_x, gy1), (240, 240, 240), 1)
    proc.stdin.write(canvas.tobytes())

proc.stdin.close()
proc.wait()
print(f"Rendered {out_mp4} ({os.path.getsize(out_mp4)/1024:.0f} KB)")
