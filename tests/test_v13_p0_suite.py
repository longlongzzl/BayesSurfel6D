"""Comprehensive Adversarial Unit-Test Suite for BayesSurfel-PGO v13.0.

Directly reproduces & verifies fixes for ALL 7 P0 bugs + P1 counterexamples
identified in the gpt-6.2-astra (ultra) audit on RTX 5090.
"""
from __future__ import annotations

import math
import os
import sys
import types

import cv2
import numpy as np
import torch

from pathlib import Path as _Path; sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from bayessurfel.real_cuda_map import RealMAPCUDA
from bayessurfel.roma_pgo import OnlineSE3PoseGraph, _so3_exp_batch, _so3_log_batch, gpu_kabsch_ransac_3d
from bayessurfel.surfel_pool import rgb_to_lab_approx
from bayessurfel.xfeat_anchor import GPUXFeatAnchor
from bayessurfel.sam2_online import OnlineMultiObjSAM2Tracker
from bayessurfel.real_tracker import RealWorldBayesSurfelTracker, _rgb_to_chroma
from bayessurfel.pgo_tracker import BayesSurfelPGOConfig, BayesSurfelPGOTracker, _mask_bbox


def _lab_to_bins(lab: torch.Tensor):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    Lf = (L.clamp(0.0, 99.9) * 0.08).int().clamp(0, 7)
    af = ((a.clamp(-100.0, 99.9) + 100.0) * 0.08).int().clamp(0, 15)
    bf = ((b.clamp(-100.0, 99.9) + 100.0) * 0.08).int().clamp(0, 15)
    fine = Lf * 256 + af * 16 + bf
    bg = (Lf >> 1) * 64 + (af >> 1) * 8 + (bf >> 1)
    return fine, bg


def test_p0_1_cielab_contract():
    rc = RealMAPCUDA.get()
    H, W = 16, 16
    colors = torch.tensor([
        [0.0, 0.0, 0.0],    # black
        [1.0, 1.0, 1.0],    # white
        [1.0, 0.0, 0.0],    # red
        [0.0, 1.0, 0.0],    # green
        [0.0, 0.0, 1.0],    # blue
        [0.8, 0.6, 0.5],    # skin
    ], device="cuda", dtype=torch.float32)
    rgb = torch.zeros((H, W, 3), device="cuda", dtype=torch.float32)
    for i in range(colors.shape[0]):
        rgb[0, i] = colors[i]
    depth = torch.full((H, W), 0.7, device="cuda", dtype=torch.float32)
    lab_out = torch.zeros((H, W, 3), device="cuda", dtype=torch.float32)
    chroma_out = torch.zeros((H, W, 2), device="cuda", dtype=torch.float32)
    pts_out = torch.zeros((H, W, 3), device="cuda", dtype=torch.float32)
    norm_out = torch.zeros((H, W, 3), device="cuda", dtype=torch.float32)
    good_n = torch.zeros((H, W), device="cuda", dtype=torch.uint8)
    rc.launch(
        rc.k_prep_real, (1, 1, 1), (16, 16, 1),
        [rgb, depth, lab_out, chroma_out, pts_out, norm_out, good_n, H, W, 600.0, 600.0, 8.0, 8.0, 0.015],
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.current_stream().synchronize()

    lab_cuda = lab_out[0, :6]
    lab_ref = rgb_to_lab_approx(colors)
    max_diff = float((lab_cuda - lab_ref).abs().max().item())
    assert max_diff < 1e-2, f"CIELAB mismatch: max_diff={max_diff}"
    fb_c, bg_c = _lab_to_bins(lab_cuda)
    fb_r, bg_r = _lab_to_bins(lab_ref)
    assert torch.equal(fb_c, fb_r), f"Fine bin mismatch: cuda={fb_c.tolist()} ref={fb_r.tolist()}"
    assert torch.equal(bg_c, bg_r), f"BG bin mismatch: cuda={bg_c.tolist()} ref={bg_r.tolist()}"
    assert int(fb_c[1].item()) == 1928, f"Expected white fine bin 1928, got {fb_c[1].item()}"
    assert len(set(fb_c.tolist())) == 6, f"Colors collapsed to duplicate bins: {fb_c.tolist()}"
    print(f"[PASS] P0-1 CIELAB contract: max_diff={max_diff:.5f}, bins={fb_c.tolist()}")


def test_p0_6_so3_near_pi_and_cuda_guard():
    axes = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
        [-0.3, 0.7, -0.64807407],
    ]
    angles_deg = [0.0, 45.0, 179.0, 179.99, 180.0]
    ws = []
    for ax in axes:
        a = torch.tensor(ax, device="cuda", dtype=torch.float32)
        a = a / torch.linalg.norm(a)
        for deg in angles_deg:
            ws.append(a * math.radians(deg))
    w_gt = torch.stack(ws, dim=0)
    R_gt = _so3_exp_batch(w_gt)
    w_rec = _so3_log_batch(R_gt)
    R_rec = _so3_exp_batch(w_rec)
    ang_gt = torch.rad2deg(torch.linalg.norm(w_gt, dim=-1))
    ang_rec = torch.rad2deg(torch.linalg.norm(w_rec, dim=-1))
    max_ang_err = float((ang_gt - ang_rec).abs().max().item())
    max_R_err = float(torch.linalg.norm(R_rec - R_gt, dim=(-1, -2)).max().item())
    assert max_ang_err < 0.05, f"_so3_log_batch angle err too high: {max_ang_err}"
    assert max_R_err < 1e-3, f"exp(log(R)) mismatch: {max_R_err}"

    # 2-node 180-deg PGO convergence test (Astra's exact counterexample!)
    for ax in ([0.0, 0.0, 1.0], [1.0 / math.sqrt(3.0)] * 3):
        pgo = OnlineSE3PoseGraph(device="cuda")
        R0 = torch.eye(3, device="cuda", dtype=torch.float32)
        t0 = torch.tensor([0.0, 0.0, 0.7], device="cuda", dtype=torch.float32)
        w180 = torch.tensor(ax, device="cuda", dtype=torch.float32) * math.pi
        R1 = _so3_exp_batch(w180.unsqueeze(0))[0]
        pgo.add_node(R0, t0)
        pgo.add_node(R1, t0)
        pgo.add_edge(0, 1, R0, torch.zeros(3, device="cuda"), weight=2.0)
        pgo.optimize(n_iters=14, damping=1e-3)
        tr = float(torch.trace(pgo.nodes_R[1].T @ R0).item())
        err_deg = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
        assert err_deg < 0.1, f"2-node 180-deg PGO failed to converge: err_deg={err_deg}"

    # CUDA k_solve_prox 180-deg anchor pull + degenerate Gram-Schmidt abort
    rc = RealMAPCUDA.get()
    gH = torch.zeros((1, 28), device="cuda", dtype=torch.float32)
    c_obj = torch.zeros((1, 3), device="cuda", dtype=torch.float32)
    R_prev = torch.eye(3, device="cuda", dtype=torch.float32).reshape(1, 9)
    t_prev = torch.tensor([[0.0, 0.0, 0.7]], device="cuda", dtype=torch.float32)
    R_cur = R_prev.clone()
    t_cur = t_prev.clone()
    R_180 = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device="cuda")).reshape(1, 9)
    w_anc = torch.tensor([[8000.0, 20000.0]], device="cuda", dtype=torch.float32)
    rc.launch(
        rc.k_solve_prox, (1, 1, 1), (32, 1, 1),
        [gH, c_obj, R_prev, t_prev, R_180, t_prev, w_anc, R_cur, t_cur,
         1, 0.015, 280.0, 3000.0, 2000.0, 18000.0],
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.current_stream().synchronize()
    tr_c = float(torch.trace(R_cur[0].view(3, 3)).item())
    moved_deg = math.degrees(math.acos(max(-1.0, min(1.0, (tr_c - 1.0) * 0.5))))
    assert moved_deg > 5.0, f"CUDA compute_se3_diff vanished at 180 deg! moved_deg={moved_deg}"

    # Degenerate rank-1 R_cur must NOT overwrite t_cur or write singular R
    R_deg = torch.zeros((1, 9), device="cuda", dtype=torch.float32)
    R_deg[0, 0] = 1.0  # col 1 is all zero -> degenerate!
    t_deg = torch.tensor([[0.1, 0.2, 0.7]], device="cuda", dtype=torch.float32)
    t_deg_orig = t_deg.clone()
    R_deg_orig = R_deg.clone()
    gH_grad = torch.zeros((1, 28), device="cuda", dtype=torch.float32)
    gH_grad[0, 3] = -1000.0  # would translate x if not aborted!
    rc.launch(
        rc.k_solve_prox, (1, 1, 1), (32, 1, 1),
        [gH_grad, c_obj, R_prev, t_prev, None, None, None, R_deg, t_deg,
         1, 0.015, 280.0, 3000.0, 2000.0, 18000.0],
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.current_stream().synchronize()
    assert torch.equal(t_deg, t_deg_orig) and torch.equal(R_deg, R_deg_orig), "Degenerate CUDA Gram-Schmidt wrote partial state!"
    print(f"[PASS] P0-6 SO(3) near-pi & CUDA guard: max_ang_err={max_ang_err:.4f} deg, CUDA_180_step={moved_deg:.2f} deg")


def test_p1_collinear_rejection_and_determinism():
    # 1. RoMa gpu_kabsch_ransac_3d: reject 128/128 collinear correspondences
    xs = torch.linspace(-0.08, 0.08, 128, device="cuda")
    Pa_col = torch.stack([xs, torch.zeros_like(xs), torch.full_like(xs, 0.6)], dim=-1)
    Pb_col = Pa_col.clone()
    R_c, t_c, n_c, _ = gpu_kabsch_ransac_3d(Pa_col, Pb_col, rng_seed=42)
    assert R_c is None and n_c == 0, f"RoMa accepted collinear line: n={n_c}"

    # 2. RoMa non-collinear planar patch MUST succeed & be deterministic
    gx, gy = torch.meshgrid(
        torch.linspace(-0.05, 0.05, 8, device="cuda"),
        torch.linspace(-0.05, 0.05, 8, device="cuda"),
        indexing="ij",
    )
    Pa_pl = torch.stack([gx.reshape(-1), gy.reshape(-1), torch.zeros(64, device="cuda")], dim=-1)
    w_true = torch.tensor([[0.25, -0.35, 0.5]], device="cuda")
    R_true = _so3_exp_batch(w_true)[0]
    t_true = torch.tensor([0.04, -0.02, 0.65], device="cuda")
    Pb_pl = Pa_pl @ R_true.T + t_true[None, :]
    R1, t1, n1, _ = gpu_kabsch_ransac_3d(Pa_pl, Pb_pl, rng_seed=12345)
    R2, t2, n2, _ = gpu_kabsch_ransac_3d(Pa_pl, Pb_pl, rng_seed=12345)
    assert R1 is not None and n1 == 64
    assert torch.allclose(R1, R2) and torch.allclose(t1, t2), "RoMa RANSAC not deterministic with rng_seed!"
    err_deg = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(R1.T @ R_true).item()) - 1.0) * 0.5))))
    assert err_deg < 0.2 and float(torch.linalg.norm(t1 - t_true).item()) < 1e-3

    # 3. XFeat match_and_solve_gpu: reject collinear & return pure 3D support (never max(n3d, n2d))
    xf = GPUXFeatAnchor.get(device="cuda")
    H, W = 480, 640
    K_params = (600.0, 600.0, 320.0, 240.0)
    K_f64 = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_t = torch.full((H, W), 0.65, device="cuda", dtype=torch.float32)
    # 3a. Collinear 3D points with orthogonal descriptors
    M = 32
    des = torch.nn.functional.normalize(torch.randn((M, 64), device="cuda", generator=torch.Generator(device="cuda").manual_seed(7)), dim=-1)
    # Make descriptors pairwise distinct via orthogonal QR
    Q, _ = torch.linalg.qr(torch.randn((64, M), device="cuda", generator=torch.Generator(device="cuda").manual_seed(7)))
    des = Q.T.contiguous()
    u_col = torch.linspace(220.0, 420.0, M, device="cuda")
    v_col = torch.full((M,), 240.0, device="cuda")
    kps_col = torch.stack([u_col, v_col], dim=-1)
    p3_col = torch.stack([(u_col - 320.0) * 0.65 / 600.0, torch.zeros(M, device="cuda"), torch.zeros(M, device="cuda")], dim=-1)
    Rx_c, tx_c, nx_c, _ = xf.match_and_solve_gpu(kps_col, des, d_t, p3_col, des.half(), K_params, K_f64, allow_pnp_fallback=True, rng_seed=99)
    assert Rx_c is None and nx_c == 0, f"XFeat accepted collinear correspondences: nx={nx_c}"

    # 3b. Planar 20 canonical points (z=0 in object frame -> t=[0,0,0.65]) where 10 have valid depth & 10 have invalid depth
    gx2, gy2 = torch.meshgrid(torch.linspace(240.0, 400.0, 5, device="cuda"), torch.linspace(180.0, 300.0, 4, device="cuda"), indexing="ij")
    kps_pl = torch.stack([gx2.reshape(-1), gy2.reshape(-1)], dim=-1)  # 20 pts
    p3_pl = torch.stack([(kps_pl[:, 0] - 320.0) * 0.65 / 600.0, (kps_pl[:, 1] - 240.0) * 0.65 / 600.0, torch.zeros(20, device="cuda")], dim=-1)
    d_half = d_t.clone()
    # Zero depth around last 10 keypoints so only first 10 have 3D depth support while all 20 reproject in 2D!
    for idx_k in range(10, 20):
        uk, vk = int(kps_pl[idx_k, 0].item()), int(kps_pl[idx_k, 1].item())
        d_half[vk - 2 : vk + 3, uk - 2 : uk + 3] = 0.0
    Rx_p, tx_p, nx_p, _ = xf.match_and_solve_gpu(kps_pl, des[:20], d_half, p3_pl, des[:20].half(), K_params, K_f64, allow_pnp_fallback=False, rng_seed=99)
    assert Rx_p is not None, "XFeat rejected valid planar points!"
    assert nx_p == 10 and xf.last_support_3d == 10 and xf.last_support_2d == 20, (
        f"XFeat inflated 3D support with 2D count! nx={nx_p}, s3d={xf.last_support_3d}, s2d={xf.last_support_2d}"
    )
    print(f"[PASS] P1 Collinear rejection & determinism: RoMa err={err_deg:.3f} deg, XFeat 3D={xf.last_support_3d} / 2D={xf.last_support_2d}")


def test_p0_5_sam2_entry_and_joint_promotions():
    H, W = 100, 100
    captured_mask_inputs = []
    encoded_high_res = []

    class MockSAM2:
        image_size = 100
        def forward_image(self, x):
            return {"backbone_fpn": [torch.zeros((1, 256, 8, 8), device=x.device)]}
        def _prepare_backbone_features(self, bb):
            return None, [torch.zeros((64, 1, 256), device="cuda")], [torch.zeros((64, 1, 256), device="cuda")], [(8, 8)]
        def track_step(self, frame_idx, is_init_cond_frame, current_vision_feats, current_vision_pos_embeds,
                       feat_sizes, point_inputs, mask_inputs, output_dict, num_frames, track_in_reverse, run_mem_encoder):
            if mask_inputs is not None:
                captured_mask_inputs.append(mask_inputs.clone())
                return {
                    "maskmem_features": torch.zeros((1, 64, 8, 8), device="cuda"),
                    "maskmem_pos_enc": [torch.zeros((1, 64, 8, 8), device="cuda")],
                    "pred_masks": mask_inputs * 20.0 - 10.0,
                    "pred_masks_high_res": mask_inputs * 20.0 - 10.0,
                    "obj_ptr": torch.zeros((1, 256), device="cuda"),
                    "object_score_logits": torch.tensor([[10.0]], device="cuda"),
                }
            assert run_mem_encoder is False, "track_objects must decode with run_mem_encoder=False before competition!"
            logits = torch.full((1, 1, H, W), -5.0, device="cuda")
            if point_inputs is not None:
                # Probe call! Two objects' probes share a 400-px center region [20:60, 40:50] (400px) and have 900-px raw box!
                px = float(point_inputs["point_coords"][0, 0, 0].item())
                if px < 50.0:
                    # Obj 0 probe: rows 20..60 (40), cols 20..50 (30) = 1200 px, higher logit on left, slightly lower in overlap
                    logits[:, :, 20:60, 20:40] = 6.0
                    logits[:, :, 20:60, 40:50] = 4.0
                else:
                    # Obj 1 probe: rows 20..60 (40), cols 40..70 (30) = 1200 px, higher logit in overlap!
                    logits[:, :, 20:60, 50:70] = 6.0
                    logits[:, :, 20:60, 40:50] = 5.0
                return {
                    "pred_masks": logits,
                    "pred_masks_high_res": logits.clone(),
                    "obj_ptr": torch.zeros((1, 256), device="cuda"),
                    "object_score_logits": torch.tensor([[8.0]], device="cuda"),
                }
            # Ordinary decode: distinguish obj 0 vs obj 1 via cond_frame_outputs[0]["pred_masks"]
            m0_sum = float((output_dict["cond_frame_outputs"][0]["pred_masks"][:, :, :, :50] > 0).sum().item())
            if self.reject_mode and m0_sum > 0:
                # Simulate negative object_score_logits (absent!)
                logits[:, :, 20:40, 20:40] = 5.0
                return {
                    "pred_masks": logits, "pred_masks_high_res": logits.clone(),
                    "obj_ptr": torch.zeros((1, 256), device="cuda"),
                    "object_score_logits": torch.tensor([[-4.0]], device="cuda"),
                }
            if m0_sum > 0:
                # Obj 0 ordinary: 20x20 = 400 px at [20:40, 20:40]
                logits[:, :, 20:40, 20:40] = 5.0
            else:
                # Obj 1 ordinary: 20x20 = 400 px at [20:40, 50:70]
                logits[:, :, 20:40, 50:70] = 5.0
            return {
                "pred_masks": logits, "pred_masks_high_res": logits.clone(),
                "obj_ptr": torch.zeros((1, 256), device="cuda"),
                "object_score_logits": torch.tensor([[6.0]], device="cuda"),
            }
        def _encode_new_memory(self, current_vision_feats, feat_sizes, pred_masks_high_res, object_score_logits, is_mask_from_pts):
            encoded_high_res.append(pred_masks_high_res.clone())
            return torch.zeros((1, 64, 8, 8), device="cuda"), [torch.zeros((1, 64, 8, 8), device="cuda")]

    mock = MockSAM2()
    mock.reject_mode = False
    sam = OnlineMultiObjSAM2Tracker(K_obj=2, device="cuda", model=mock)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    m0 = np.zeros((H, W), dtype=np.uint8); m0[20:40, 20:40] = 1
    m1 = np.zeros((H, W), dtype=np.uint8); m1[20:40, 50:70] = 1
    sam.init_object_from_mask(0, rgb, m0, frame_id=0)
    sam.init_object_from_mask(1, rgb, m1, frame_id=0)

    # Check binary 0/1 entry mask contract!
    vals = torch.unique(captured_mask_inputs[0]).cpu().tolist()
    assert set(vals).issubset({0.0, 1.0}), f"Entry mask_inputs not binary 0/1: {vals}"

    # Trigger simultaneous promotion on track_call == 8 with uniform 0.7 m depth
    sam.track_calls = [7, 7]
    depth = np.full((H, W), 0.7, dtype=np.float32)
    encoded_high_res.clear()
    outs = sam.track_objects(rgb, obj_ids=[0, 1], frame_id=10, depth_m=depth)
    overlap = int(((outs[0] > 0) & (outs[1] > 0)).sum())
    assert overlap == 0, f"Simultaneous promotions overlapped by {overlap} pixels!"
    # Check stored memory pred_masks match outputs & have ZERO overlap!
    pm0 = (sam.non_cond_outputs[0][1]["pred_masks"][0, 0] > 0).cpu().numpy()
    pm1 = (sam.non_cond_outputs[1][1]["pred_masks"][0, 0] > 0).cpu().numpy()
    assert int((pm0 & pm1).sum()) == 0, "Stored memory masks overlap!"
    assert np.array_equal(pm0, outs[0] > 0) and np.array_equal(pm1, outs[1] > 0), "Stored pred_masks disagree with outputs!"
    assert len(encoded_high_res) == 2
    assert int(((encoded_high_res[0][0, 0] > 0) & (encoded_high_res[1][0, 0] > 0)).sum().item()) == 0, "Encoded high-res memories overlap!"

    # Test sparse-depth ring rejection (only 50 valid pixels inside >400 px ring -> <60% -> MUST reject!)
    sam.reset(1)
    sam.init_object_from_mask(0, rgb, m0, frame_id=0)
    sam.track_calls = [7]
    bad_depth = np.zeros((H, W), dtype=np.float32)
    bad_depth[20:40, 20:40] = 0.7
    bad_depth[40:45, 20:30] = 0.7  # only 50 valid pixels in the 800-px new ring (6.25%!)
    outs_bad = sam.track_objects(rgb, obj_ids=[0], frame_id=20, depth_m=bad_depth)
    assert int(outs_bad[0].sum()) == 400, f"Sparse-depth ring wrongly promoted! area={outs_bad[0].sum()}"

    # Test rejected ordinary mask (obj_score <= 0) -> empty output, NOT admitted, obs_step advances while mem_step stays contiguous!
    mock.reject_mode = True
    obs_before = sam.obs_step[0]
    mem_step_before = sam.mem_step[0]
    mem_before = len(sam.non_cond_outputs[0])
    outs_rej = sam.track_objects(rgb, obj_ids=[0], frame_id=21, depth_m=depth)
    assert int(outs_rej[0].sum()) == 0 and sam.last_rejected[0] is True, "Rejected mask leaked to tracker!"
    assert len(sam.non_cond_outputs[0]) == mem_before, "Rejected mask entered memory!"
    assert sam.obs_step[0] == obs_before + 1, "obs_step did not advance independently of admission!"
    assert sam.mem_step[0] == mem_step_before, "mem_step broke contiguous SAM2Base memory lookup!"
    print("[PASS] P0-5 SAM2 binary entry, joint non-overlapping promotions, matching memory, sparse-ring block, & rejection clock")


def test_p0_2_3_4_7_tracker_invariants():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    H, W = 480, 640
    cfg = BayesSurfelPGOConfig(async_pgo=True, enable_roma=True, enable_xfeat=True, record_trace=True)
    trk = BayesSurfelPGOTracker(K, H, W, K_obj=2, cfg=cfg, filter_depth=False)
    try:
        # 1. Empty mask bbox guard
        bb_empty = _mask_bbox(torch.zeros((H, W), device="cuda", dtype=torch.bool), H, W)
        assert bb_empty == (0, 0, W, H), f"Empty mask bbox failed: {bb_empty}"

        # 2. Tight-ROI erosion on filled 6x4 rectangle -> MUST retain 8 pixels (NOT 24!)
        rect = np.zeros((40, 40), dtype=np.uint8)
        rect[10:14, 15:21] = 1  # height=4, width=6 -> 24 px
        er = trk.inner._erode_mask_fast(rect)
        assert int(er.sum()) == 8, f"Tight-ROI 6x4 erosion retained {int(er.sum())} px instead of 8!"

        # Synthetic 2-object RGB-D scene
        yy, xx = np.mgrid[0:H, 0:W]
        rgb0 = np.full((H, W, 3), 40, dtype=np.uint8)
        rgb0[160:260, 140:240] = [200, 50, 40]   # Obj 0 red box
        rgb0[160:260, 380:480] = [40, 180, 60]   # Obj 1 green box
        # Add checkerboard texture for XFeat/flow
        rgb0[170:250:8, 150:230:8] = [240, 240, 240]
        rgb0[170:250:8, 390:470:8] = [240, 240, 240]
        dep0 = np.full((H, W), 1.5, dtype=np.float32)
        dep0[160:260, 140:240] = 0.70
        dep0[160:260, 380:480] = 0.75
        m0 = np.zeros((H, W), dtype=np.uint8); m0[160:260, 140:240] = 1
        m1 = np.zeros((H, W), dtype=np.uint8); m1[160:260, 380:480] = 1

        # 3. Late entry isolation (P0-4): init obj 0 on frame 0, step frame 1, then late-init obj 1 on frame 2!
        trk.initialize_object(0, rgb0, dep0, m0)
        rgb1 = np.clip(rgb0.astype(np.int32) + 15, 0, 255).astype(np.uint8)
        trk.step(rgb1, dep0, [m0, None])
        gray_after_f1 = trk.inner.prev_gray.copy()
        assert np.array_equal(gray_after_f1, cv2.cvtColor(rgb1, cv2.COLOR_RGB2GRAY))

        rgb2 = np.clip(rgb0.astype(np.int32) + 35, 0, 255).astype(np.uint8)
        Tp1_init = trk.initialize_object(1, rgb2, dep0, m1)
        # Shared prev_gray MUST STILL be frame 1 (NOT overwritten by obj 1's init on frame 2!)
        assert np.array_equal(trk.inner.prev_gray, gray_after_f1), "Late initialize_object overwrote shared prev_gray!"

        poses2, _ = trk.step(rgb2, dep0, [m0, None], skip_obj_ids=[1])
        assert np.array_equal(poses2[1], Tp1_init), "Entrant obj 1 moved during its own entry frame!"
        assert int(trk.inner.mask_valid_buf[0].item()) == 1 and int(trk.inner.mask_valid_buf[1].item()) == 0, (
            f"Per-object mask_valid broken: {trk.inner.mask_valid_buf.tolist()}"
        )

        # 4. Observed absence preserved across bridged frames (P0-4)
        empty_m = np.zeros((H, W), dtype=np.uint8)
        R0_before_occ = trk.inner.R_all[0].clone()
        t0_before_occ = trk.inner.t_all[0].clone()
        trk.step(rgb2, dep0, [empty_m, m1])
        assert float(trk.inner.gammas[0].item()) == 0.0 and trk.occ_frames[0] >= 1
        trk.step(rgb2, dep0, [None, None])  # Bridged frame!
        assert float(trk.inner.gammas[0].item()) == 0.0, "Bridged frame reset absent object's gamma to 1!"
        assert torch.equal(trk.inner.R_all[0], R0_before_occ) and torch.equal(trk.inner.t_all[0], t0_before_occ), "Absent object moved on bridged frame!"
        assert trk._pose_hist[0][trk.step_count[0]][2] is True, "Absent object recorded held=False on bridged frame!"

        # 5. Anchor refinement isolation (P0-4): obj 0 held while obj 1 receives an anchor!
        # Put obj 0 in absent/held state, inject an anchor update for obj 1, run _run_cuda_4ch_solver(..., active_objs=[1])
        trk.inner.R_anc[1].copy_(trk.inner.R_all[1])
        trk.inner.t_anc[1].copy_(trk.inner.t_all[1] + torch.tensor([0.005, 0.0, 0.0], device="cuda"))
        trk.inner.w_anc[1, 0] = 10000.0
        trk.inner.w_anc[1, 1] = 30000.0
        trk.inner.gammas[0] = 1.0  # Even if gamma=1 (e.g. sliver hold!), active_objs=[1] MUST freeze obj 0!
        trk.inner.gammas[1] = 1.0
        R0_held = trk.inner.R_all[0].clone()
        t0_held = trk.inner.t_all[0].clone()
        trk.inner._run_cuda_4ch_solver(
            trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, n_iters=4, use_flow=False, use_sil=False,
            use_anchor=True, skip_prep=True, active_objs=[1],
        )
        assert torch.equal(trk.inner.R_all[0], R0_held) and torch.equal(trk.inner.t_all[0], t0_held), (
            "Anchor refinement on obj 1 moved held obj 0!"
        )

        # 6. P0-3 Obsolete 100-frame-delayed reloc (0.70m -> 0.50m) & short uncompensated delayed reloc MUST be rejected!
        trk.inner.gammas[0] = 1.0
        trk.inner.obj_state[0] = "VISIBLE"
        trk.step_count[0] = 120
        R_live = trk.inner.R_all[0].view(3, 3).clone()
        t_live = trk.inner.t_all[0].clone()
        z_live_before = float(t_live[2].item())
        # Construct fake source snap at depth 0.50 m
        dep_050 = torch.full((H, W), 0.50, device="cuda", dtype=torch.float32)
        t_050 = t_live.clone(); t_050[2] = 0.50
        m0_t = torch.from_numpy(m0 > 0).to("cuda")
        # 6a. 100-frame delay
        sup_before = trk.jobs_superseded[0]
        res_100 = {
            "kind": "reloc", "m": 0, "frame_k": 20, "pose_epoch": trk.pose_epoch[0],
            "cands": [(3.0, 120, 0.5, 0, R_live.clone(), t_050.clone())],
            "allow_keep_cur": False,
            "rgb_snap": trk.inner._rgb_f_gpu.clone(), "d_snap": dep_050, "m_snap": m0_t,
            "chroma_snap": trk.inner.chroma_img.clone(), "R_snap": R_live.clone(), "t_snap": t_050.clone(),
        }
        st100 = trk._apply_mailbox_result(0, res_100, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, None, 10000)
        assert st100 == "none" and trk.jobs_superseded[0] == sup_before + 1
        assert abs(float(trk.inner.t_all[0, 2].item()) - z_live_before) < 1e-6, "100-frame-delayed reloc overwrote live depth!"

        # 6b. 10-frame delay on bridged frame (m_t=None, snap=None) proposing 0.50 m vs live 0.70 m -> MUST be rejected!
        res_10 = dict(res_100, frame_k=110)
        st10 = trk._apply_mailbox_result(0, res_10, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, None, 10000)
        assert st10 == "none" and abs(float(trk.inner.t_all[0, 2].item()) - z_live_before) < 1e-6, "Uncompensated delayed reloc overwrote live depth!"

        # 6c. Stale mint_direct rejected on epoch mismatch without mutating init_px!
        old_ipx = trk.init_px[0]
        res_md = {
            "kind": "mint_direct", "m": 0, "frame_k": 115, "pose_epoch": trk.pose_epoch[0] - 1,
            "kf_rev": trk.kf_rev[0], "proposed_init_px": 99999, "proposed_textured": False,
            "kf_snapshot_update": [], "new_id": 1,
        }
        trk._apply_mailbox_result(0, res_md, trk.inner._rgb_f_gpu, trk.inner.prev_depth_gpu, m0_t, 10000)
        assert trk.init_px[0] == old_ipx, "Stale mint_direct mutated init_px!"

        # 7. P0-2 Race-Free Two-Pass Lifecycle: exact born count + full appearance init + per-object gating!
        # Give obj 0 a clean fresh mask step and deactivate a corner block of surfels so new surfels CAN be born
        trk.inner.obj_state[0] = "VISIBLE"
        trk.inner.gammas[0] = 1.0
        trk.inner.gammas[1] = 1.0
        # Deactivate right spatial half of obj 0 surfels to open a contiguous uncovered region for guaranteed birth
        act0 = torch.nonzero(trk.inner.active[0] > 0, as_tuple=False).squeeze(-1)
        right_half = act0[trk.inner.mu[0, act0, 0] > 0.005]
        trk.inner.active[0, right_half] = 0
        # Poison recycled slots' chroma/rgb/ghost_strikes with garbage to verify Pass 2 overwrites ALL 11 fields!
        free_before = torch.nonzero(trk.inner.active[0] == 0, as_tuple=False).squeeze(-1)
        trk.inner.surfel_rgb[0, free_before] = -99.0
        trk.inner.surfel_chroma[0, free_before] = 0.99
        trk.inner.surfel_lum[0, free_before] = -5.0
        trk.inner.ghost_strikes[0, free_before] = 77
        trk.inner.is_prior[0, free_before] = 1
        # Snapshot obj 1 completely to verify strict per-object gating
        mu1_snap = trk.inner.mu[1].clone()
        act1_snap = trk.inner.active[1].clone()
        rgb1_snap = trk.inner.surfel_rgb[1].clone()

        trk.inner.tracked_frames[0] = 4  # divisible by grow_every=4
        trk.inner._pending_life_ctx = {
            "rgb_t": trk.inner._rgb_f_gpu,
            "d_t": trk.inner.prev_depth_gpu,
            "mask_ts": [m0_t, torch.from_numpy(m1 > 0).to("cuda")],
            "mask_u8s": [m0, m1],
            "border_clear": [True, True],
            "full_vis": [True, True],
            "reentered": [False, False],
            "inliers_out": [120.0, 120.0],
            "cur_masks_er": [trk.inner._erode_mask_fast(m0), trk.inner._erode_mask_fast(m1)],
        }
        born_before = trk.inner.total_surfels_born[0]
        born_now = trk.inner.run_deferred_lifecycle(eligible_objs=[0])
        assert born_now[0] > 0, f"Expected births on obj 0, got {born_now}"
        assert trk.inner.total_surfels_born[0] == born_before + born_now[0]
        # Verify obj 1 is bit-for-bit untouched!
        assert torch.equal(trk.inner.mu[1], mu1_snap)
        assert torch.equal(trk.inner.active[1], act1_snap)
        assert torch.equal(trk.inner.surfel_rgb[1], rgb1_snap)
        # Verify ALL newly born slots on obj 0 had all fields cleanly initialized (zero -99.0 / ghost_strikes==77 left!)
        newly_active = (trk.inner.active[0] > 0) & torch.isin(
            torch.arange(trk.inner.N, device="cuda"), free_before
        )
        assert int(newly_active.sum().item()) == born_now[0]
        srgb = trk.inner.surfel_rgb[0, newly_active]
        assert float(srgb.min().item()) >= 0.0 and float(srgb.max().item()) <= 1.0
        assert torch.allclose(trk.inner.surfel_chroma[0, newly_active], _rgb_to_chroma(srgb), atol=1e-5)
        assert int(trk.inner.ghost_strikes[0, newly_active].max().item()) == 0
        assert int(trk.inner.is_prior[0, newly_active].max().item()) == 0
        print(f"[PASS] P0-2/3/4 Tracker invariants: born={born_now[0]}, obj1 untouched, 100f-reloc blocked, 6x4 erosion=8")
    finally:
        # 8. P0-7 Clean worker teardown
        trk.close()
        assert trk._worker_thread is None
        print("[PASS] P0-7 Worker teardown joined cleanly")


if __name__ == "__main__":
    test_p0_1_cielab_contract()
    test_p0_6_so3_near_pi_and_cuda_guard()
    test_p1_collinear_rejection_and_determinism()
    test_p0_5_sam2_entry_and_joint_promotions()
    test_p0_2_3_4_7_tracker_invariants()
    print("\nALL V13.0 P0/P1 ADVERSARIAL UNIT TESTS PASSED 100%!")
