"""BayesSurfel-PGO v9.0 Honest Fair-Causal-SAM2 + True 30Hz Wall-Clock 4-Method Video Recorder.

Renders crisp H.264 showcase videos + 4-frame QA contact sheets directly from frozen v9.0 poses
(ZERO dataset gt_mask after Frame t0; ZERO CAD-rendered HO3D Frame-0 mask; true wall-clock E2E ms):
  - V6:  YCBMultiTrack-Real K=2 (006_mustard_bottle + 010_potted_meat_can, Shared-Encoder SAM2 s=3)
  - V7:  YCBMultiTrack-Real K=3 (021_bleach + 005_soup + 008_pudding, Shared-Encoder SAM2 s=3)
  - V8b: HO3D-v3 / AP12 (Zero-CAD 2D BBox Frame-0 + Causal SAM2.1-Tiny s=3 mask overlay)
  - V9b: YCBInEOAT / cracker_box_reorient (Frame-0 init_mask only + Causal SAM2.1-Tiny s=3)
"""
from __future__ import annotations
import os
_REPO_ROOT = os.environ.get("BAYESSURFEL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import shutil
import json
import os
import subprocess
import sys

sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from bayessurfel.baselines_5090 import BundleTrackBaseline, KinectFusionICPBaseline
from bayessurfel.foundationpose_5090 import FoundationPose5090
from bayessurfel.ho3d_eval import HO3DSequence
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.ycbineoat_eval import YCBInEOATSequence
from bayessurfel.ycbmultitrack_eval import YCBMultiTrackSequence
from benchmarks.record_real_videos import OBJ_COLORS_BGR, draw_3d_bbox_and_axes

ROOT_REAL = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Real")
ROOT_MODELS = os.path.join(_REPO_ROOT, "datasets/YCBMultiTrack/YCBMultiTrack-Models")
ROOT_HO3D = os.path.join(_REPO_ROOT, "datasets/HO3D_v3/evaluation")
ROOT_EOAT = os.path.join(_REPO_ROOT, "datasets/YCBInEOAT")
YCB_POSES = os.path.join(_REPO_ROOT, "results/ycb_poses")
HO3D_POSES = os.path.join(_REPO_ROOT, "results/ho3d_poses")
V90_POSES = os.path.join(_REPO_ROOT, "results/v90_poses")
FFMPEG = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg") or "ffmpeg"


def _open_ffmpeg(out_mp4: str, W_out: int, H_out: int):
    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W_out}x{H_out}", "-r", "30", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _save_qa(qa_imgs, qa_jpg: str):
    if qa_jpg and len(qa_imgs) >= 4:
        sheet = np.vstack([np.hstack(qa_imgs[:2]), np.hstack(qa_imgs[2:4])])
        cv2.imwrite(qa_jpg, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def render_ycb_v90_video(seq_name: str, out_mp4: str, qa_jpg: str, v90: dict, h2h: dict, bl: dict, stride: int = 2, tag_title: str = ""):
    seq = YCBMultiTrackSequence(os.path.join(ROOT_REAL, seq_name), ROOT_MODELS)
    bs_info = v90["ycbmultitrack_real"]["per_seq"][seq_name]
    fp_info = h2h["foundationpose_cad_known"][seq_name]
    icp_info = bl["icp"][seq_name]
    bt_info = bl["bundletrack"][seq_name]

    poses = {
        "icp": {o: np.load(os.path.join(YCB_POSES, f"icp_{seq_name}__{o}.npy")) for o in seq.objects},
        "bundletrack": {o: np.load(os.path.join(YCB_POSES, f"bundletrack_{seq_name}__{o}.npy")) for o in seq.objects},
        "fp": {o: np.load(os.path.join(YCB_POSES, f"fp_{seq_name}__{o}.npy")) for o in seq.objects},
        "bs_v90": {o: np.load(os.path.join(V90_POSES, f"ymt_v90_{seq_name}__{o}.npy")) for o in seq.objects},
    }

    pw, ph = 560, 420
    W_out, H_out = pw * 2, ph * 2 + 48
    proc = _open_ffmpeg(out_mp4, W_out, H_out)

    panels = [
        ("KinectFusion-ICP (Zero-CAD)", "icp", icp_info, (110, 145, 255)),
        ("BundleTrack-XFeat (Zero-CAD, IROS'21)", "bundletrack", bt_info, (0, 210, 255)),
        ("FoundationPose (CAD-Known, CVPR'24)", "fp", fp_info, (70, 155, 255)),
        ("BayesSurfel-PGO v9.0 (Fair Causal SAM2 s=3)", "bs_v90", bs_info, (80, 255, 120)),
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
            f"REAL D435i: {tag_title} (K={len(seq.objects)}) | f{fi:04d}/{seq.num_frames-1} | Zero GT Mask After t0 (30Hz Wall-Clock)",
            (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 246, 250), 2, cv2.LINE_AA,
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
            cv2.putText(im, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2, cv2.LINE_AA)
            if pref == "bs_v90":
                e2e = inf["e2e"]
                sub = f"ADD={inf['seq_add_auc']:.1f}% | ADD-S={inf['seq_adds_auc']:.1f}% | E2E={e2e['mean_ms']:.1f}ms (1/m={e2e['eff_rate_hz']:.0f}Hz)"
            else:
                fps_m = inf.get("fps_mean", inf.get("fps_med", inf.get("fps_track", 30.0)))
                sub = f"ADD={inf['seq_add_auc']:.1f}% | ADD-S={inf['seq_adds_auc']:.1f}% | {fps_m:.0f} FPS"
            cv2.putText(im, sub, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (226, 232, 240), 1, cv2.LINE_AA)
            r0, c0 = (pi // 2) * ph + 48, (pi % 2) * pw
            canvas[r0 : r0 + ph, c0 : c0 + pw] = im
        proc.stdin.write(canvas.tobytes())
        if fi in qa_targets:
            qa_imgs.append(cv2.resize(canvas, (640, 500), interpolation=cv2.INTER_AREA))

    proc.stdin.close()
    proc.wait()
    _save_qa(qa_imgs, qa_jpg)
    print(f"Rendered {out_mp4} + {qa_jpg}", flush=True)


def render_ho3d_v90_video(seq_name: str, out_mp4: str, qa_jpg: str, ho3d_zm: dict, v90: dict, stride: int = 2):
    seq = HO3DSequence(os.path.join(ROOT_HO3D, seq_name), ROOT_MODELS)
    sd_zm = ho3d_zm["sequences"][seq_name]
    sd_v90 = v90["ho3d_v3"]["per_seq"][seq_name]
    t0 = int(np.argmax(seq.valid_gt))
    poses = {
        "icp": np.load(os.path.join(HO3D_POSES, f"ho3d_icp_{seq_name}.npy")),
        "bt": np.load(os.path.join(HO3D_POSES, f"ho3d_bt_{seq_name}.npy")),
        "fp": np.load(os.path.join(HO3D_POSES, f"ho3d_fp_{seq_name}.npy")),
        "bs_v90": np.load(os.path.join(V90_POSES, f"ho3d_v90_{seq_name}.npy")),
    }
    mask_npz = os.path.join(V90_POSES, f"ho3d_v90_{seq_name}_masks.npz")
    sam_masks = None
    if os.path.isfile(mask_npz):
        dat = np.load(mask_npz)
        packed, Hm, Wm = dat["masks_packed"], int(dat["H"]), int(dat["W"])
        sam_masks = [np.unpackbits(packed[i])[: Hm * Wm].reshape(Hm, Wm) for i in range(packed.shape[0])]

    pw, ph = 560, 420
    W_out, H_out = pw * 2, ph * 2 + 48
    proc = _open_ffmpeg(out_mp4, W_out, H_out)

    panels = [
        ("KinectFusion-ICP (Zero-CAD)", "icp", sd_zm["kinectfusion_icp"], (110, 145, 255)),
        ("BundleTrack-XFeat (Zero-CAD, IROS'21)", "bt", sd_zm["bundletrack_xfeat"], (0, 210, 255)),
        ("FoundationPose (CAD-Known, CVPR'24)", "fp", sd_zm["foundationpose_cad"], (70, 155, 255)),
        ("BayesSurfel-PGO v9.0 (2D BBox + SAM2 s=3)", "bs_v90", sd_v90, (80, 255, 120)),
    ]

    n_rel = min(len(poses["bs_v90"]), seq.num_frames - t0)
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
            f"REAL IN-HAND HO3D-v3/{seq_name} ({seq.obj_name}) | f{fi:04d}/{seq.num_frames-1} | Zero-CAD 2D BBox + Causal SAM2 s=3 @ 30Hz",
            (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (242, 246, 250), 2, cv2.LINE_AA,
        )
        for pi, (title, pref, inf, col) in enumerate(panels):
            im = rgb_bgr.copy()
            if pref == "bs_v90" and sam_masks is not None and ri < len(sam_masks):
                mk = sam_masks[ri] > 0
                im[mk] = (0.78 * im[mk] + 0.22 * np.array([60, 230, 110], dtype=np.float32)).astype(np.uint8)
            if seq.valid_gt[fi]:
                draw_3d_bbox_and_axes(im, seq.gt_poses[fi], seq.K, seq.model_pts, (205, 205, 205), label="")
            idx_p = ri if pref == "bs_v90" else fi
            if idx_p < len(poses[pref]):
                draw_3d_bbox_and_axes(im, poses[pref][idx_p], seq.K, seq.model_pts, col, label="")
            im = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (pw, 54), (12, 16, 24), -1)
            cv2.putText(im, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.49, col, 2, cv2.LINE_AA)
            if pref == "bs_v90":
                e2e = inf["e2e"]
                sub = f"ADD={inf['add_auc']:.1f}% | ADD-S={inf['adds_auc']:.1f}% | rot={inf['med_rot_deg']:.1f}d | E2E={e2e['mean_ms']:.1f}ms ({e2e['eff_rate_hz']:.0f}Hz)"
            else:
                sub = f"ADD={inf['add_auc']:.1f}% | ADD-S={inf['adds_auc']:.1f}% | rot={inf['med_rot_deg']:.1f}d | {inf['fps_med']:.0f} FPS"
            cv2.putText(im, sub, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (226, 232, 240), 1, cv2.LINE_AA)
            r0, c0 = (pi // 2) * ph + 48, (pi % 2) * pw
            canvas[r0 : r0 + ph, c0 : c0 + pw] = im
        proc.stdin.write(canvas.tobytes())
        if ri in qa_targets:
            qa_imgs.append(cv2.resize(canvas, (640, 500), interpolation=cv2.INTER_AREA))

    proc.stdin.close()
    proc.wait()
    _save_qa(qa_imgs, qa_jpg)
    print(f"Rendered {out_mp4} + {qa_jpg}", flush=True)


def render_eoat_v90_video(seq_name: str, out_mp4: str, qa_jpg: str, eoat_v81: dict, v90: dict):
    seq = YCBInEOATSequence(os.path.join(ROOT_EOAT, seq_name), ROOT_MODELS)
    rgbs = [seq.get_rgb(i) for i in range(seq.num_frames)]
    deps = [seq.get_depth(i) for i in range(seq.num_frames)]
    m0 = seq.get_mask(0)
    bs_v90_poses = np.load(os.path.join(V90_POSES, f"eoat_v90_{seq_name}.npy"))
    bs_info = v90["ycbineoat"]["per_seq"][seq_name]
    sd_ref = eoat_v81["sequences"][seq_name]

    # Run fast baselines on this short 377-frame sequence for exact 4-panel rendering
    xfeat = GPUXFeatAnchor.get()
    icp = KinectFusionICPBaseline(seq.K, H=480, W=640, K_obj=1)
    Tp0 = icp.initialize_object(0, rgbs[0], deps[0], m0)
    Toff = np.linalg.inv(Tp0) @ seq.gt_poses[0]
    icp_poses = [seq.gt_poses[0]]
    for i in range(1, seq.num_frames):
        mi = seq.get_mask(i)
        p, _ = icp.step(rgbs[i], deps[i], [mi] if mi is not None else None)
        icp_poses.append(p[0] @ Toff)

    bt = BundleTrackBaseline(seq.K, H=480, W=640, K_obj=1, xfeat_anchor=xfeat)
    Tp0 = bt.initialize_object(0, rgbs[0], deps[0], m0)
    Toff = np.linalg.inv(Tp0) @ seq.gt_poses[0]
    bt_poses = [seq.gt_poses[0]]
    for i in range(1, seq.num_frames):
        mi = seq.get_mask(i)
        p, _ = bt.step(rgbs[i], deps[i], [mi] if mi is not None else None)
        bt_poses.append(p[0] @ Toff)

    fp = FoundationPose5090(load_scorer=True)
    fp_obj = fp.prepare_object(seq.mesh_path)
    T_fp0 = fp.register(fp_obj, rgbs[0], deps[0], m0, seq.K, iteration=5)
    has_mesh_offset = np.linalg.norm(T_fp0[:3, 3] - seq.gt_poses[0][:3, 3]) > 0.025
    T_off_fp = np.linalg.inv(T_fp0) @ seq.gt_poses[0] if has_mesh_offset else np.eye(4, dtype=np.float32)
    T_mesh_to_gt = np.linalg.inv(T_off_fp)
    draw_pts = (seq.model_pts @ T_mesh_to_gt[:3, :3].T + T_mesh_to_gt[:3, 3]).astype(np.float32)
    T_fp = T_fp0.copy()
    fp_poses = [T_fp @ T_off_fp]
    for i in range(1, seq.num_frames):
        T_fp = fp.track_one(fp_obj, T_fp, rgbs[i], deps[i], seq.K, iteration=2)
        fp_poses.append(T_fp @ T_off_fp)

    poses = {"icp": icp_poses, "bt": bt_poses, "fp": fp_poses, "bs_v90": bs_v90_poses}
    panels = [
        ("KinectFusion-ICP (Zero-CAD)", "icp", sd_ref["kinectfusion_icp"], (110, 145, 255)),
        ("BundleTrack-XFeat (Zero-CAD, IROS'21)", "bt", sd_ref["bundletrack_xfeat"], (0, 210, 255)),
        ("FoundationPose (CAD-Known, CVPR'24)", "fp", sd_ref["foundationpose_cad"], (70, 155, 255)),
        ("BayesSurfel-PGO v9.0 (Fair Causal SAM2 s=3)", "bs_v90", bs_info, (80, 255, 120)),
    ]

    pw, ph = 560, 420
    W_out, H_out = pw * 2, ph * 2 + 48
    proc = _open_ffmpeg(out_mp4, W_out, H_out)
    qa_targets = {int(0.08 * seq.num_frames), int(0.38 * seq.num_frames), int(0.68 * seq.num_frames), int(0.94 * seq.num_frames)}
    qa_imgs = []

    for fi in range(seq.num_frames):
        canvas = np.full((H_out, W_out, 3), 16, dtype=np.uint8)
        rgb_bgr = cv2.cvtColor(rgbs[fi], cv2.COLOR_RGB2BGR)
        cv2.putText(
            canvas,
            f"REAL ROBOT YCBInEOAT/{seq_name} | f{fi:04d}/{seq.num_frames-1} | Frame-0 Mask Only + Causal SAM2 s=3 @ 30Hz",
            (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (242, 246, 250), 2, cv2.LINE_AA,
        )
        for pi, (title, pref, inf, col) in enumerate(panels):
            im = rgb_bgr.copy()
            draw_3d_bbox_and_axes(im, seq.gt_poses[fi], seq.K, draw_pts, (205, 205, 205), label="")
            draw_3d_bbox_and_axes(im, poses[pref][fi], seq.K, draw_pts, col, label="")
            im = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (pw, 54), (12, 16, 24), -1)
            cv2.putText(im, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.49, col, 2, cv2.LINE_AA)
            if pref == "bs_v90":
                e2e = inf["e2e"]
                sub = f"ADD={inf['add_auc']:.1f}% | ADD-S={inf['adds_auc']:.1f}% | rot={inf['med_rot_deg']:.1f}d | E2E={e2e['mean_ms']:.1f}ms ({e2e['eff_rate_hz']:.0f}Hz)"
            else:
                sub = f"ADD={inf['add_auc']:.1f}% | ADD-S={inf['adds_auc']:.1f}% | rot={inf['med_rot_deg']:.1f}d | {inf['fps_mean']:.0f} FPS"
            cv2.putText(im, sub, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (226, 232, 240), 1, cv2.LINE_AA)
            r0, c0 = (pi // 2) * ph + 48, (pi % 2) * pw
            canvas[r0 : r0 + ph, c0 : c0 + pw] = im
        proc.stdin.write(canvas.tobytes())
        if fi in qa_targets:
            qa_imgs.append(cv2.resize(canvas, (640, 500), interpolation=cv2.INTER_AREA))

    proc.stdin.close()
    proc.wait()
    _save_qa(qa_imgs, qa_jpg)
    print(f"Rendered {out_mp4} + {qa_jpg}", flush=True)


def main():
    v90 = json.load(open(os.path.join(_REPO_ROOT, "results/v90_all33_fair_wallclock.json")))
    h2h = json.load(open(os.path.join(_REPO_ROOT, "results/ycbmultitrack_real_h2h.json")))
    bl = json.load(open(os.path.join(_REPO_ROOT, "results/ycbmultitrack_real_baselines.json")))
    hj_zm = json.load(open(os.path.join(_REPO_ROOT, "results/ho3d_v3_all13_sota.json")))
    eoat_v81 = json.load(open(os.path.join(_REPO_ROOT, "results/ycbineoat_sota.json")))

    render_ycb_v90_video(
        "006_mustard_bottle_010_potted_meat_can_easy",
        os.path.join(_REPO_ROOT, "web_ui/videos/V6_REAL_YCBMultiTrack_Mustard_vs_FoundationPose.mp4"),
        os.path.join(_REPO_ROOT, "results/v6_real_4method_qa.jpg"),
        v90, h2h, bl, stride=2, tag_title="YCBMultiTrack K=2 Mustard+Meat",
    )
    render_ycb_v90_video(
        "021_bleach_cleanser_005_tomato_soup_can_008_pudding_box",
        os.path.join(_REPO_ROOT, "web_ui/videos/V7_REAL_YCBMultiTrack_K3_vs_FoundationPose.mp4"),
        os.path.join(_REPO_ROOT, "results/v7_real_4method_qa.jpg"),
        v90, h2h, bl, stride=2, tag_title="YCBMultiTrack K=3 Bleach+Soup+Pudding",
    )
    render_ho3d_v90_video(
        "AP12",
        os.path.join(_REPO_ROOT, "web_ui/videos/V8b_REAL_HO3D_OnlineSAM2_4Method_SOTA.mp4"),
        os.path.join(_REPO_ROOT, "results/v8b_ho3d_sam2_qa.jpg"),
        hj_zm, v90, stride=2,
    )
    render_eoat_v90_video(
        "cracker_box_reorient",
        os.path.join(_REPO_ROOT, "web_ui/videos/V9b_REAL_YCBInEOAT_CrackerBox_GT_4Method.mp4"),
        os.path.join(_REPO_ROOT, "results/v9b_ycbineoat_gt_qa.jpg"),
        eoat_v81, v90,
    )


if __name__ == "__main__":
    main()
